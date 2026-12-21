# SPDX-License-Identifier: Apache-2.0
"""Registration limits and error paths (ADR-191): a node's outputs are
counted before the meta kernel builds them; literal operands get the
kernel's runtime checks before V4 computes on them; matrix_exp refuses a
non-finite 1-norm and multinomial an overflowing row sum; a failed commit
changes no handle; donation checks an unread output's overlap; V4 refuses
what the kernels refuse for mode, roll, smooth_l1_loss, fused_sgd,
avg_pool3d and the anti-aliased upsampling; an annotation without a live
block is a structured error."""

import os
import subprocess
import sys

import pytest
import torch
from helpers import INTS, NONE, B, F, I, call, graph, make_session, register, tensor_binding, tin, tnode
from parity import Call, check
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb

F32, C64 = torch.float32, torch.complex64
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
S = cpb.SessionRuntime


def _err(r):
    assert r.WhichOneof("body") == "error", r
    return r.error


# L-38: chunk(x[2, 0], 2**31) built 2**31 metas at register; unbind and split
# of a large input (an input meta: nothing uploaded) likewise.
@pytest.mark.parametrize("node, shape", [
    (("aten.chunk.default", [tin(0), I(2 ** 31), I(1)]), (2, 0)),
    (("aten.unbind.int", [tin(0), I(0)]), (1 << 30,)),
    (("aten.unbind_copy.int", [tin(0), I(0)]), (1 << 30,)),
    (("aten.split.Tensor", [tin(0), I(1), I(0)]), (1 << 30,)),
])
def test_outputs_counted_before_the_meta_kernel(node, shape):
    s = make_session()
    e = _err(register(s, graph(s, [(F32, shape)], [node], [(F32, ())])))
    assert e.code == cpb.ERROR_RESOURCE_LIMIT and "tensors; the limit is 65536" in e.message


@pytest.mark.parametrize("n, chunks, split", [(0, 5, 0), (7, 3, 3), (10, 16, 1), (1, 1, 16)])
def test_output_counts_match_the_kernels(n, chunks, split):
    from reflop_worker.meta import _output_count

    x = torch.empty(2, n, device="meta")
    a = {"self": x, "dim": 1}
    assert _output_count("aten.chunk.default", {**a, "chunks": chunks}) == len(x.chunk(chunks, 1))
    assert _output_count("aten.unbind.int", a) == len(x.unbind(1))
    if split or not n:
        assert _output_count("aten.split.Tensor", {**a, "split_size": split}) == len(x.split(split, 1))


def test_outputs_counted_per_graph():
    # Each node within max_list_length; together over twice max_nodes.
    s = make_session(max_nodes=10)
    nodes = [("aten.unbind.int", [tin(0), I(0)]) for _ in range(3)]
    e = _err(register(s, graph(s, [(F32, (8, 2))], nodes, [(F32, (2,))])))
    assert e.code == cpb.ERROR_RESOURCE_LIMIT and "the limit is 20" in e.message


# L-39: div of the int64 minimum by -1 in trunc mode, both operands literal,
# raised SIGFPE in V4's call (the worker died). In a child: a regression
# kills the process.
_DIV = """
import sys, torch
from helpers import I, graph, make_session, register
from reflop_worker._pb import graph_pb2 as gpb
s = make_session()
g = graph(s, [], [("aten.div.Scalar_mode", [I(-2**63), I(-1), gpb.Arg(enum_code=1)])], [(torch.int64, ())])
r = register(s, g)
print(r.WhichOneof("body"), r.error.message)
"""


def test_literal_operands_get_the_runtime_checks():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    p = subprocess.run([sys.executable, "-c", _DIV], env=env, capture_output=True, text=True, timeout=120,
                       cwd=os.path.dirname(os.path.abspath(__file__)))
    assert p.returncode == 0, p.stderr[-2000:]
    assert p.stdout.startswith("error") and "overflows" in p.stdout


def test_literal_operands_still_validate():
    s = make_session()
    g = graph(s, [], [("aten.div.Scalar_mode", [I(7), I(-2), gpb.Arg(enum_code=1)])], [(torch.int64, ())])
    assert register(s, g).WhichOneof("body") == "graph_registered"


def _execute(s, g, *xs):
    r = register(s, g)
    assert r.WhichOneof("body") == "graph_registered", r
    ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash)
    for x in xs:
        ex.bindings.append(tensor_binding(x))
    ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
    return call(s, cpb.Envelope(request_id=2, execute=ex))[0]


# L-30: on CUDA a matrix whose 1-norm is infinite made matrix_exp loop
# forever; refused on every device.
@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda", marks=cuda)])
@pytest.mark.parametrize("x, ok", [
    ([[1.0, 2.0], [3.0, 4.0]], True),
    ([[3e38, 0.0], [0.0, 0.0]], True),       # large, its 1-norm finite
    ([[3e38, 0.0], [3e38, 0.0]], False),     # a column sum overflows
    ([[float("inf"), 0.0], [0.0, 1.0]], False),
    ([[float("nan"), 0.0], [0.0, 1.0]], False),
])
def test_matrix_exp_refuses_a_non_finite_norm(dev, x, ok):
    s = make_session(dev)
    g = graph(s, [(F32, (2, 2))], [("aten.linalg_matrix_exp.default", [tin(0)])], [(F32, (2, 2))])
    r = _execute(s, g, torch.tensor(x))
    if ok:
        assert r.WhichOneof("body") == "execute_result", r
    else:
        assert _err(r).code == cpb.ERROR_RUNTIME_CHECK and "1-norm" in r.error.message


# L-41: finite probabilities whose row sum overflows tripped the CUDA
# kernel's device assert (the worker's context lost).
@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda", marks=cuda)])
@pytest.mark.parametrize("v, dt", [(4e4, torch.float16), (1e308, torch.float64), (2e38, torch.float32)])
def test_multinomial_refuses_an_overflowing_row_sum(dev, v, dt):
    s = make_session(dev)
    g = graph(s, [(dt, (1, 2))], [("aten.multinomial.default", [tin(0), I(2), B(True), NONE])],
              [(torch.int64, (1, 2))])
    r = _execute(s, g, torch.full((1, 2), v, dtype=dt))
    assert _err(r).code == cpb.ERROR_RUNTIME_CHECK
    g2 = graph(s, [(F32, (2,))], [("aten.neg.default", [tin(0)])], [(F32, (2,))])
    assert _execute(s, g2, torch.ones(2)).WhichOneof("body") == "execute_result"


# L-40: donation ran add_ on an expand of a dead intermediate when the add's
# output was unread, and PyTorch refused the in-place write.
def test_donation_skips_an_overlapping_unread_output():
    s = make_session()
    n = 1 << 17
    nodes = [("aten.mul.Scalar", [tin(0), F(2.0)]),
             ("aten.expand.default", [tnode(0), INTS(2, n), B(False)]),   # stride (0, 1)
             ("aten.add.Scalar", [tnode(1), F(1.0), I(1)]),
             ("aten.sum.default", [tin(0), NONE])]
    g = graph(s, [(F32, (n,))], nodes, [(F32, ())], outputs=[(3, 0)])
    r = _execute(s, g, torch.ones(n))
    assert r.WhichOneof("body") == "execute_result", r


# L-42 and GH#372: calls V4 accepted that the kernels refuse, and one whose
# CPU output shape V4 got wrong.
_T = torch.randn
PARITY = {
    "mode, empty reduced dim": Call("aten.mode.default", [_T(3, 0), 1, True]),
    "mode, 1-D empty": Call("aten.mode.default", [_T(0), 0, False]),
    "roll, empty self": Call("aten.roll.default", [_T(3, 0), [1, 2], [0]]),
    "roll, no dims, two shifts": Call("aten.roll.default", [_T(3, 0), [1, 2], []]),
    "smooth_l1_loss, beta -1": Call("aten.smooth_l1_loss.default", [_T(3), _T(3), 1, -1.0]),
    "smooth_l1_loss, beta -1, float64": Call("aten.smooth_l1_loss.default", [_T(3).double(), _T(3), 1, -1.0]),
    "fused_sgd, momentum, no buffers": Call("reflop.fused_sgd.default",
                                            [[_T(4)], [_T(4)], [], 0.0, 0.9, 0.1, 0.0, False, False, False, None,
                                             None]),
    "log_sigmoid_backward, buffer broadcasts": Call("aten.log_sigmoid_backward.default",
                                                    [_T(3, 4), _T(3, 4), _T(2, 1, 4)]),
    "log_sigmoid_backward, empty buffer": Call("aten.log_sigmoid_backward.default", [_T(3, 4), _T(3, 4), _T(0, 3, 4)]),
}


@pytest.mark.filterwarnings("ignore:An output with one or more elements was resized")
@pytest.mark.parametrize("name", list(PARITY))
def test_v4_decides_as_the_kernel(name):
    assert check(make_session(), PARITY[name], "cpu") is None


@cuda
@pytest.mark.parametrize("call", [
    Call("aten._upsample_bilinear2d_aa.default", [_T(0, 3, 4, 4), [8, 8], False, None, None]),
    Call("aten._upsample_bilinear2d_aa.vec", [_T(0, 3, 4, 4), [8, 8], False, None]),
    Call("aten._upsample_bilinear2d_aa_backward.default", [_T(0, 3, 8, 8), [8, 8], [0, 3, 4, 4], False, None, None]),
])
def test_anti_aliased_upsampling_of_batch_0_on_cuda(call):
    assert check(make_session("cuda"), call, "cuda") is None


@pytest.mark.parametrize("name", ["aten.avg_pool3d.default", "aten.avg_pool3d_backward.default"])
def test_avg_pool3d_divisor_fits_int32(name):
    from reflop_worker import prechecks

    a = {"kernel_size": [2, 2, 2], "stride": [2, 2, 2], "padding": [0, 0, 0], "divisor_override": 1 << 32}
    with pytest.raises(RuntimeError, match="does not fit in int32"):
        prechecks.CHECKS[name](a, True)
    prechecks.CHECKS[name]({**a, "divisor_override": 3}, True)
    prechecks.CHECKS[name]({**a, "divisor_override": -(1 << 31)}, True)  # fits; the kernel decides
    with pytest.raises(RuntimeError, match="does not fit in int32"):
        prechecks.CHECKS[name]({**a, "divisor_override": -(1 << 31) - 1}, True)


# L-40: an OOM in the commit (resolving a conj view's lazy bit) stored H5,
# lost H4 without saying so, and never stored H3. In a child: it limits the
# process's allocator.
_COMMIT = """
import torch
from helpers import F, graph, make_session, register, call, tin
from reflop_worker._pb import compute_pb2 as cpb
F32, C64 = torch.float32, torch.complex64
N, M = 1 << 20, 1 << 25
H1, H2, H3, H4, H5 = (bytes([k]) * 16 for k in range(1, 6))
sess = make_session("cuda")
sess.handles.put_new(H1, torch.ones(N, device="cuda"))
sess.handles.put_new(H2, torch.ones(M, dtype=C64, device="cuda"))
sess.handles.put_new(H4, torch.zeros(N, device="cuda"))
g = graph(sess, [(F32, (N,)), (C64, (M,))],
          [("aten.mul.Scalar", [tin(0), F(2.0)]), ("aten._conj.default", [tin(1)]), ("aten.mul.Scalar", [tin(0), F(3.0)])],
          [(F32, (N,)), (C64, (M,)), (F32, (N,))], outputs=[(0, 0), (1, 0), (2, 0)])
r = register(sess, g)
ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash)
ex.bindings.extend([cpb.Binding(handle=H1), cpb.Binding(handle=H2)])
S = cpb.OutputSpec
ex.outputs.extend([S(kind=S.KIND_STORE, handle=H5), S(kind=S.KIND_STORE, handle=H3), S(kind=S.KIND_REBIND, handle=H4)])
torch.cuda.synchronize(); torch.cuda.empty_cache()
total = torch.cuda.get_device_properties(0).total_memory
cap = torch.cuda.memory_reserved() + (64 << 20)
rt = cpb.SessionRuntime(op=cpb.SessionRuntime.OP_SET_MEMORY_FRACTION, memory_fraction=cap / total)
call(sess, cpb.Envelope(request_id=1, session_runtime=rt))
e = call(sess, cpb.Envelope(request_id=2, execute=ex))[0]
print(e.WhichOneof("body"), cpb.ErrorCode.Name(e.error.code), H5 in sess.handles.t, H3 in sess.handles.t,
      "lost" in e.error.message)
"""

_ANNOTATE = """
import torch
from helpers import call, make_session, meta
from reflop_worker._pb import compute_pb2 as cpb
S = cpb.SessionRuntime
sess = make_session("cuda")
def rt(**kw):
    return call(sess, cpb.Envelope(request_id=1, session_runtime=S(**kw)))[0]
assert rt(op=S.OP_SET_CACHING_ALLOCATOR, caching_enabled=False).WhichOneof("body") == "session_runtime_reply"
u = cpb.UploadTensor(handle=b"\\x0e" * 16, offset=0, data=torch.ones(4).numpy().tobytes(), final=True)
u.meta.CopyFrom(meta(torch.float32, (4,)))
assert call(sess, cpb.Envelope(request_id=2, upload_tensor=u))[0].WhichOneof("body") == "uploaded"
r = rt(op=S.OP_ANNOTATE_MEMORY, annotate_handle=b"\\x0e" * 16, annotate_site=7)
print(r.WhichOneof("body"), cpb.ErrorCode.Name(r.error.code), "0x" in r.error.message)  # no device address
"""


def _child(code):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300,
                       cwd=os.path.dirname(os.path.abspath(__file__)))
    assert p.returncode == 0, p.stderr[-3000:]
    return p.stdout.split()


@cuda
def test_a_failed_commit_changes_no_handle():
    body, code, h5, h3, lost = _child(_COMMIT)
    assert (body, code) == ("error", "ERROR_OUT_OF_MEMORY")
    # Nothing stored; the handle released for the rebind is announced lost.
    assert (h5, h3, lost) == ("False", "False", "True")


@cuda
def test_annotate_without_the_caching_allocator_is_a_structured_error():
    assert _child(_ANNOTATE) == ["error", "ERROR_BINDING", "False"]


def test_fused_sgd_momentum_from_a_scalar_input_is_checked_when_bound():
    # V4 sees a scalar input's placeholder (1.0), not its value: with no
    # momentum buffers the rule waits for E2, which checks the bound value.
    from helpers import meta

    s = make_session()
    g = gpb.Graph(opset_version=1, device=s.gdevice)
    for m in (meta(F32, (4,)), meta(F32, (4,))):
        g.inputs.append(gpb.GraphInput(kind=gpb.GraphInput.KIND_TENSOR, meta=m))
    g.inputs.append(gpb.GraphInput(kind=gpb.GraphInput.KIND_SCALAR, meta=meta(torch.float64, ())))
    lst = [gpb.Arg(tensors=gpb.TensorList(items=[tin(i).tensor])) for i in (0, 1)]
    from helpers import NAME

    g.nodes.append(gpb.Node(op_id=NAME["reflop.fused_sgd.default"], args=[
        *lst, gpb.Arg(tensors=gpb.TensorList()), F(0.0), tin(2), F(0.1), F(0.0), B(False), B(False), B(False),
        NONE, NONE]))
    g.outputs.append(gpb.ValueRef(node_output=gpb.NodeOutput(node=0, output=0)))
    g.output_meta.append(meta(F32, (4,)))
    r = register(s, g)
    assert r.WhichOneof("body") == "graph_registered", r

    def run(momentum):
        ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash)
        ex.bindings.append(tensor_binding(torch.ones(4)))
        ex.bindings.append(tensor_binding(torch.ones(4)))
        ex.bindings.append(cpb.Binding(scalar=cpb.InlineScalar(f=momentum)))
        ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
        return call(s, cpb.Envelope(request_id=2, execute=ex))[0]

    assert run(0.0).WhichOneof("body") == "execute_result"
    e = _err(run(0.9))
    assert e.code == cpb.ERROR_RUNTIME_CHECK and e.stage == cpb.STAGE_E2_RUNTIME and "momentum_buffer" in e.message
