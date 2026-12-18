# SPDX-License-Identifier: Apache-2.0
"""Handles that are not contiguous, bound to a graph input (GH#218, ADR-126).

Regression: the worker validates every graph input as contiguous (the wire
has no strides, ADR-087), but bound a handle's tensor as it is. A handle
stored with strides (1, 2) and then cloned or added to directly gave an
output in the handle's layout, which the output check (ADR-088) refused
with an E3 INTERNAL error. The nightly sequence fuzzer found it
(corpus/seq/noncontiguous-handle-binding.bin), and the real client sends it
for a gapped handle (tests/e2e/test_remote_strides.py). Now an input that a
node reads directly gets a contiguous copy, the layout V4 validated; an
input read only through as_strided, which addresses the handle's own
storage, is bound as it is. A tensor copied for one input and also bound
to an input read only through as_strided is refused (GH#345, ADR-176).
"""

from __future__ import annotations

import pytest
import torch
from helpers import INTS, NONE, B, I, call, graph, make_session, meta, register, tin, tnode
from reflop_worker import validators
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb
from test_corpus import expect, ok_after

F32, I64 = torch.float32, torch.int64
H1, H2 = b"\x01" * 16, b"\x02" * 16
RETURN, STORE = cpb.OutputSpec.KIND_RETURN, cpb.OutputSpec.KIND_STORE


@pytest.fixture(params=["cpu", "cuda"])
def sess(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    return make_session(request.param)


def _execute(sess, g, handles, outputs=(RETURN,)):
    r = register(sess, g)
    assert r.WhichOneof("body") == "graph_registered", r
    ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash)
    for h in handles:
        ex.bindings.append(cpb.Binding(handle=h))
    for i, kind in enumerate(outputs):
        ex.outputs.append(cpb.OutputSpec(kind=kind, handle=bytes([0x20 + i]) * 16 if kind == STORE else b""))
    e = call(sess, cpb.Envelope(request_id=2, execute=ex))[0]
    return e.error if e.WhichOneof("body") == "error" else e.execute_result


def _value(res, k=0):
    from helpers import decode

    return decode(res.returned[k])


def _layouts():
    a = torch.arange(14.0).reshape(7, 2)
    gapped = torch.empty_strided((2, 3), (1, 4))
    gapped.copy_(torch.arange(6.0).reshape(2, 3))
    return {"transposed": a.t(), "gapped": gapped}


@pytest.mark.parametrize("layout", ["transposed", "gapped"])
@pytest.mark.parametrize("op", ["clone", "add", "neg"])
def test_a_directly_read_handle_runs_in_the_validated_layout(sess, layout, op):
    t = _layouts()[layout]
    held = torch.empty_strided(t.shape, t.stride(), device=sess.device).copy_(t)
    sess.handles.put_new(H1, held)
    shape = tuple(t.shape)
    node = {"clone": ("aten.clone.default", [tin(0), NONE]), "add": ("aten.add.Tensor", [tin(0), tin(0), I(1)]),
            "neg": ("aten.neg.default", [tin(0)])}[op]
    want = {"clone": t.clone(), "add": t + t, "neg": -t}[op]
    res = _execute(sess, graph(sess, [(F32, shape)], [node], [(F32, shape)]), [H1], (RETURN,))
    assert isinstance(res, cpb.ExecuteResult), res
    assert torch.equal(_value(res), want)
    # The handle is not changed.
    assert sess.handles.get(H1) is held and held.stride() == t.stride()


def test_a_stored_output_is_contiguous(sess):
    sess.handles.put_new(H1, _layouts()["transposed"].to(sess.device))
    g = graph(sess, [(F32, (2, 7))], [("aten.clone.default", [tin(0), NONE])], [(F32, (2, 7))])
    res = _execute(sess, g, [H1], (STORE,))
    assert isinstance(res, cpb.ExecuteResult), res
    assert sess.handles.get(b"\x20" * 16).is_contiguous()


def test_a_handle_read_only_through_as_strided_is_not_copied(sess, monkeypatch):
    # The client's way to read a strided handle (ADR-087): the view
    # addresses the handle's storage in its own layout.
    t = _layouts()["transposed"]
    sess.handles.put_new(H1, t.to(sess.device))
    nodes = [("aten.as_strided.default", [tin(0), INTS(2, 7), INTS(1, 2), I(0)]),
             ("aten.clone.default", [tnode(0), NONE])]
    copies = []
    orig = type(sess.executor)._contiguous
    monkeypatch.setattr(type(sess.executor), "_contiguous", lambda *a: copies.append(1) or orig(*a))
    res = _execute(sess, graph(sess, [(F32, (2, 7))], nodes, [(F32, (2, 7))]), [H1])
    assert isinstance(res, cpb.ExecuteResult), res
    assert torch.equal(_value(res), t) and not copies


def test_a_handle_read_through_as_strided_and_directly_is_refused(sess):
    sess.handles.put_new(H1, _layouts()["transposed"].to(sess.device))
    nodes = [("aten.as_strided.default", [tin(0), INTS(2, 7), INTS(1, 2), I(0)]),
             ("aten.add.Tensor", [tnode(0), tin(0), I(1)])]
    res = _execute(sess, graph(sess, [(F32, (2, 7))], nodes, [(F32, (2, 7))]), [H1])
    expect(res, cpb.ERROR_BINDING, cpb.STAGE_E1_BINDINGS)
    ok_after(sess)


# GH#345: one tensor bound to an input a node reads directly (a contiguous
# copy) and to an input read only through as_strided (the tensor as bound).
# A node that wrote the copy was not seen by the as_strided read later in
# the same graph: it returned the values from before the write. Refused at
# E1 (ADR-176), like one input read both ways.
A_IN, B_IN = b"\x05" * 16, b"\x06" * 16


def _write_then_view(sess):
    nodes = [("aten.atan2.out", [tin(0), tin(1), tin(2)]),
             ("aten.as_strided.default", [tin(3), INTS(2, 3), INTS(1, 2), I(0)]),
             ("aten.clone.default", [tnode(1), NONE])]
    return graph(sess, [(F32, (2, 3))] * 4, nodes, [(F32, (2, 3))])


def _operands(sess):
    g = torch.Generator().manual_seed(0)
    sess.handles.put_new(A_IN, torch.randn(2, 3, generator=g).to(sess.device))
    sess.handles.put_new(B_IN, torch.randn(2, 3, generator=g).to(sess.device))


@pytest.mark.parametrize("second", ["same handle", "another handle of the tensor"])
def test_a_copied_tensor_also_bound_to_an_as_strided_input_is_refused(sess, second):
    _operands(sess)
    held = torch.zeros(3, 2, device=sess.device).t()
    sess.handles.put_new(H1, held)
    other = H1
    if second != "same handle":
        # A graph output bound to an input is stored as it is, so a second
        # handle can hold the same tensor.
        g = gpb.Graph(opset_version=1, device=sess.gdevice)
        g.inputs.append(gpb.GraphInput(kind=gpb.GraphInput.KIND_TENSOR, meta=meta(F32, (2, 3))))
        g.outputs.append(gpb.ValueRef(graph_input=0))
        g.output_meta.append(g.inputs[0].meta)
        assert isinstance(_execute(sess, g, [H1], (STORE,)), cpb.ExecuteResult)
        other = b"\x20" * 16
        assert sess.handles.get(other) is held
    res = _execute(sess, _write_then_view(sess), [A_IN, B_IN, H1, other])
    expect(res, cpb.ERROR_BINDING, cpb.STAGE_E1_BINDINGS)
    assert sess.handles.get(H1) is held and torch.equal(held.cpu(), torch.zeros(2, 3))
    ok_after(sess)


def test_the_write_and_the_view_run_on_one_input_or_contiguous_handles(sess):
    # Not refused: the as_strided read on a handle another input does not
    # copy. Bound once as a contiguous (2, 3) tensor, as_strided addresses
    # the storage the write went to.
    _operands(sess)
    sess.handles.put_new(H1, torch.zeros(2, 3, device=sess.device))
    res = _execute(sess, _write_then_view(sess), [A_IN, B_IN, H1, H1])
    assert isinstance(res, cpb.ExecuteResult), res
    want = torch.atan2(sess.handles.get(A_IN), sess.handles.get(B_IN))
    assert torch.equal(_value(res), want.cpu().as_strided((2, 3), (1, 2)))
    assert torch.equal(sess.handles.get(H1), want)


def test_a_handle_bound_to_two_inputs_gets_one_copy(sess):
    t = _layouts()["transposed"]
    sess.handles.put_new(H1, t.to(sess.device))
    g = graph(sess, [(F32, (2, 7)), (F32, (2, 7))], [("aten.add.Tensor", [tin(0), tin(1), I(1)])], [(F32, (2, 7))])
    seen = []
    run_plan = sess.executor.run_plan
    sess.executor.run_plan = lambda prog, ex, env, sc: seen.append(env[0] is env[1]) or run_plan(prog, ex, env, sc)
    res = _execute(sess, g, [H1, H1])
    assert isinstance(res, cpb.ExecuteResult), res
    assert torch.equal(_value(res), t + t) and seen == [True]


def test_a_copy_keeps_an_integer_tensors_verified_range(sess):
    # The bounds checks read ranges stored on integer tensors (I4); the
    # copy holds the same values, so it keeps the range.
    idx = torch.tensor([[0, 1], [2, 0], [1, 2]], dtype=I64).t().to(sess.device)
    validators.set_range(idx, (0, 2))
    sess.handles.put_new(H1, idx)
    seen = []
    run_plan = sess.executor.run_plan
    sess.executor.run_plan = lambda prog, ex, env, sc: seen.append(validators.known_range(env[0])) or run_plan(
        prog, ex, env, sc)
    g = graph(sess, [(I64, (2, 3))], [("aten.clone.default", [tin(0), NONE])], [(I64, (2, 3))])
    res = _execute(sess, g, [H1])
    assert isinstance(res, cpb.ExecuteResult), res
    assert torch.equal(_value(res), idx.cpu()) and seen == [(0, 2)]


def test_a_graph_output_bound_to_the_input_is_not_copied(sess):
    t = _layouts()["gapped"].to(sess.device)
    sess.handles.put_new(H1, t)
    g = gpb.Graph(opset_version=1, device=sess.gdevice)
    g.inputs.append(gpb.GraphInput(kind=gpb.GraphInput.KIND_TENSOR, meta=meta(F32, (2, 3))))
    g.outputs.append(gpb.ValueRef(graph_input=0))
    g.output_meta.append(g.inputs[0].meta)
    res = _execute(sess, g, [H1], (STORE,))
    assert isinstance(res, cpb.ExecuteResult), res
    assert sess.handles.get(b"\x20" * 16) is t


# GH#340: a handle that is contiguous but whose size-1 dims have other
# strides than a new tensor's. is_contiguous ignores them and nothing is
# read through them, but a convolution reads a [2, 8, 1, 1] weight with
# strides [8, 1, 8, 8] as channels-last and wrote a channels-last output
# where V4 validated a contiguous one: E3 INTERNAL. The weight of a 1x1
# convolution got such strides after an AdamW step on PyTorch 2.11, whose
# convolution_backward meta kernel gave them (tests/e2e/test_models.py).
SIZE1 = ((2, 8, 1, 1), (8, 1, 8, 8))


def _conv_1x1(sess):
    node = ("aten.convolution.default", [tin(0), tin(1), NONE, INTS(1, 1), INTS(0, 0), INTS(1, 1), B(False),
                                         INTS(0, 0), I(1)])
    return graph(sess, [(F32, (2, 8, 4, 4)), (F32, (2, 8, 1, 1))], [node], [(F32, (2, 2, 4, 4))])


def test_a_handle_with_other_size1_strides_runs_in_the_validated_layout(sess):
    g = torch.Generator().manual_seed(0)
    x, w = torch.randn(2, 8, 4, 4, generator=g), torch.randn(*SIZE1[0], generator=g)
    held = torch.empty_strided(*SIZE1, device=sess.device).copy_(w)
    assert held.is_contiguous()
    sess.handles.put_new(H1, held)
    sess.handles.put_new(H2, x.to(sess.device))
    copies = []
    orig = type(sess.executor)._contiguous
    sess.executor._contiguous = lambda *a: copies.append(1) or orig(sess.executor, *a)
    res = _execute(sess, _conv_1x1(sess), [H2, H1])
    assert isinstance(res, cpb.ExecuteResult), res
    want = torch.nn.functional.conv2d(x.to(sess.device), w.to(sess.device)).cpu()
    torch.testing.assert_close(_value(res), want, rtol=1e-3, atol=1e-3)
    # A view, not a copy, and the handle is not changed.
    assert not copies
    assert sess.handles.get(H1) is held and held.stride() == SIZE1[1]


def test_a_size1_strided_handle_is_one_view_with_its_range(sess):
    idx = torch.empty_strided((3, 1), (1, 7), dtype=I64, device=sess.device)
    idx.copy_(torch.tensor([[0], [2], [1]]))
    validators.set_range(idx, (0, 2))
    sess.handles.put_new(H1, idx)
    seen = []
    run_plan = sess.executor.run_plan

    def spy(prog, ex, env, sc):
        seen.append((env[0] is env[1], env[0] is idx, env[0].stride(), validators.known_range(env[0])))
        return run_plan(prog, ex, env, sc)

    sess.executor.run_plan = spy
    g = graph(sess, [(I64, (3, 1)), (I64, (3, 1))], [("aten.add.Tensor", [tin(0), tin(1), I(1)])], [(I64, (3, 1))])
    res = _execute(sess, g, [H1, H1])
    assert isinstance(res, cpb.ExecuteResult), res
    assert torch.equal(_value(res), (idx + idx).cpu())
    assert seen == [(True, False, (1, 1), (0, 2))]


def test_a_canonical_handle_is_bound_as_it_is(sess):
    held = torch.randn(*SIZE1[0], device=sess.device)
    sess.handles.put_new(H1, held)
    sess.handles.put_new(H2, torch.randn(2, 8, 4, 4, device=sess.device))
    seen = []
    run_plan = sess.executor.run_plan
    sess.executor.run_plan = lambda prog, ex, env, sc: seen.append(env[1] is held) or run_plan(prog, ex, env, sc)
    res = _execute(sess, _conv_1x1(sess), [H2, H1])
    assert isinstance(res, cpb.ExecuteResult), res
    assert seen == [True]
