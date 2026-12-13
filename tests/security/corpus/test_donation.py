# SPDX-License-Identifier: Apache-2.0
"""Buffer donation (ADR-120, PLAN.md §9.3).

Regression (M1 of the 2026-12-10 LLM fine-tuning study): every rebound
tensor was a new one, so an optimizer step held the old and the new copy of
the weights and both AdamW moments until the execute committed. Qwen2.5-0.5B
full fine-tuning peaked at twice the native memory and did not fit a 12 GB
GPU at batch 4. Now a node whose op has an in-place twin writes its result
into its `self` argument's buffer when nothing else can see that buffer.

The security-relevant conditions are tested here too: integer tensors are
never written (their verified value ranges feed the bounds checks, I4), and
neither is any tensor another handle, view, binding, value of the graph or
checkpoint cut still holds.
"""

from __future__ import annotations

import pytest
import torch
from helpers import INTS, NAME, F, I, call, graph, make_session, meta, register, tensor_binding, tin, tnode
from reflop_worker import execute, validators
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb
from reflop_worker.ops_generated import FLAG_IDX, FLAG_RNG, INPLACE, OPS
from test_corpus import expect, ok_after

F32, I64 = torch.float32, torch.int64
H1, H2, H3 = b"\x01" * 16, b"\x02" * 16, b"\x03" * 16
REBIND, STORE, RETURN = cpb.OutputSpec.KIND_REBIND, cpb.OutputSpec.KIND_STORE, cpb.OutputSpec.KIND_RETURN
CONTIG = gpb.Arg(memory_format=gpb.MEMORY_FORMAT_CONTIGUOUS)


@pytest.fixture(autouse=True)
def small_tensors_too(monkeypatch):
    """The tests use small tensors; the worker donates only from 1 MiB."""
    monkeypatch.setattr(execute, "DONATE_MIN_BYTES", 0)


@pytest.fixture(params=["cpu", "cuda"])
def sess(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    return make_session(request.param)


def _store(sess, h, t):
    sess.handles.put_new(h, t.to(sess.device))
    return sess.handles.t[h]


def _execute(sess, g, bindings, outputs):
    """bindings: handles (bytes) or tensors (sent inline); outputs: (kind, handle)."""
    r = register(sess, g)
    assert r.WhichOneof("body") == "graph_registered", r
    ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash)
    for b in bindings:
        ex.bindings.append(cpb.Binding(handle=b) if isinstance(b, bytes) else tensor_binding(b))
    for kind, h in outputs:
        ex.outputs.append(cpb.OutputSpec(kind=kind, handle=h or b""))
    return call(sess, cpb.Envelope(request_id=2, execute=ex))[0]


def _add(sess, shape=(4, 3), dt=F32):
    """out = in0 + in1."""
    return graph(sess, [(dt, shape), (dt, shape)], [("aten.add.Tensor", [tin(0), tin(1), I(1)])], [(dt, shape)])


def _decode(td):
    from reflop_worker.dtypes import PB_TO_TORCH

    return execute.tensor_from_bytes(td.data, PB_TO_TORCH[td.meta.dtype], tuple(td.meta.shape), "cpu")


# ---------------------------------------------------------------- the twins


def _arg(spec, n, shapes, name, dt, dev, g):
    t = spec.type
    if t == "Tensor":
        if name.startswith("aten._foreach_"):
            if name.split(".")[1] in ("_foreach_addcmul", "_foreach_addcdiv"):
                return torch.full((n,), 0.5, dtype=dt)  # the kernels take these on the CPU
            return torch.tensor(0.75, dtype=dt, device=dev)
        return (torch.rand(shapes[0], generator=g) + 0.5).to(dt).to(dev)
    if t == "Tensor[]":
        return [(torch.rand(s, generator=g) + 0.5).to(dt).to(dev) for s in shapes]
    if t == "Scalar":
        return 0.5
    if t == "Scalar[]":
        return [0.5 + 0.25 * k for k in range(n)]
    if spec.has_default:
        if name.startswith("aten.clamp") and spec.name == "min":  # min and max both None is refused
            return 0.7 if t == "Scalar?" else torch.full(shapes[0], 0.7, dtype=dt, device=dev)
        return spec.default
    raise AssertionError(f"{name}: no test value for {spec.name}: {t}")


def _same(a, b):
    a, b = (a if isinstance(a, list) else [a]), (b if isinstance(b, list) else [b])
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.dtype == y.dtype and x.shape == y.shape
        torch.testing.assert_close(x, y, rtol=0, atol=0, equal_nan=True)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("op_id", sorted(INPLACE))
def test_every_in_place_twin_computes_what_its_op_does(op_id, dt, dev):
    """Donation never changes a value: the twin's result is its op's, bit for bit."""
    op, twin = OPS[op_id], INPLACE[op_id]
    assert twin is not None, op.name
    # The twin takes the same arguments and writes `self`.
    fa = [(a.name, str(a.type)) for a in op.fn._schema.arguments]
    ta = [(a.name, str(a.type)) for a in twin._schema.arguments]
    assert fa == ta, op.name
    assert twin._schema.arguments[0].alias_info is not None and twin._schema.arguments[0].alias_info.is_write
    g = torch.Generator().manual_seed(op_id)
    shapes = [(4, 3), (5,), (2, 2)] if op.args[0].type == "Tensor[]" else [(4, 3)]
    pos, kw = [], {}
    for spec in op.args:
        v = _arg(spec, len(shapes), shapes, op.name, dt, dev, g)
        if spec.kwarg_only:
            kw[spec.name] = v
        else:
            pos.append(v)
    try:
        want = op.fn(*pos, **kw)
    except (RuntimeError, NotImplementedError) as e:
        # Not implemented for this dtype or device: the twin must refuse too.
        selfs = [x.clone() for x in pos[0]] if isinstance(pos[0], list) else pos[0].clone()
        with pytest.raises((RuntimeError, NotImplementedError)):
            twin(selfs, *pos[1:], **kw)
        pytest.skip(f"{op.name} on {dt} {dev}: {str(e)[:80]}")
    selfs = [x.clone() for x in pos[0]] if isinstance(pos[0], list) else pos[0].clone()
    want_dtype = want[0].dtype if isinstance(want, (list, tuple)) else want.dtype
    if want_dtype != dt:
        pytest.skip(f"{op.name} returns {want_dtype} for {dt}: never donated (dtype check)")
    got = twin(selfs, *pos[1:], **kw)
    _same(list(want) if isinstance(want, (list, tuple)) else want, selfs)
    if not isinstance(selfs, list):
        assert got is selfs or got.data_ptr() == selfs.data_ptr()


def test_no_twin_draws_random_numbers_or_reads_indices():
    for op_id in INPLACE:
        assert not OPS[op_id].flags & (FLAG_RNG | FLAG_IDX), OPS[op_id].name
        assert OPS[op_id].cost == "elementwise", OPS[op_id].name


# ---------------------------------------------------------------- when it happens


def test_a_rebound_handle_is_written_in_place(sess):
    old = _store(sess, H1, torch.ones(4, 3))
    ptr = old.data_ptr()
    e = _execute(sess, _add(sess), [H1, torch.full((4, 3), 2.0)], [(REBIND, H1)])
    assert e.WhichOneof("body") == "execute_result", e
    new = sess.handles.t[H1]
    assert new is old and new.data_ptr() == ptr
    assert torch.equal(new.cpu(), torch.full((4, 3), 3.0))


def test_a_chain_of_updates_stays_in_one_buffer(sess):
    # AdamW's shape: x -> mul -> add -> rebind; the intermediate is written too.
    old = _store(sess, H1, torch.ones(8))
    ptr = old.data_ptr()
    g = graph(sess, [(F32, (8,)), (F32, (8,))],
              [("aten.mul.Scalar", [tin(0), F(0.5)]), ("aten.add.Tensor", [tnode(0), tin(1), I(1)])], [(F32, (8,))])
    e = _execute(sess, g, [H1, torch.full((8,), 2.0)], [(REBIND, H1)])
    assert e.WhichOneof("body") == "execute_result", e
    assert sess.handles.t[H1].data_ptr() == ptr
    assert torch.equal(sess.handles.t[H1].cpu(), torch.full((8,), 2.5))


def test_foreach_updates_every_tensor_of_the_list(sess):
    a, b = _store(sess, H1, torch.ones(3)), _store(sess, H2, torch.ones(2, 2))
    g = gpb.Graph(opset_version=1, device=sess.gdevice)
    for shape in ((3,), (2, 2)):
        g.inputs.append(gpb.GraphInput(kind=gpb.GraphInput.KIND_TENSOR, meta=meta(F32, shape)))
    g.nodes.append(gpb.Node(op_id=NAME["aten._foreach_mul.Scalar"],
                            args=[gpb.Arg(tensors=gpb.TensorList(items=[tin(0).tensor, tin(1).tensor])), F(3.0)]))
    for k, shape in enumerate(((3,), (2, 2))):
        g.outputs.append(tnode(0, k).tensor)
        g.output_meta.append(meta(F32, shape))
    e = _execute(sess, g, [H1, H2], [(REBIND, H1), (REBIND, H2)])
    assert e.WhichOneof("body") == "execute_result", e
    assert sess.handles.t[H1] is a and sess.handles.t[H2] is b
    assert torch.equal(a.cpu(), torch.full((3,), 3.0)) and torch.equal(b.cpu(), torch.full((2, 2), 3.0))


def test_an_intermediate_view_is_written_in_place(sess, monkeypatch):
    # Regression (G2, 2026-12-10): the executor loop's locals still held the
    # previous node's arguments, so after v = view(y) the base y was a second
    # tensor on v's storage and v + 1 was never written into it (an LLM
    # step refused ~168 such updates).
    done = []
    real = execute._donate

    def spy(don, env, donate, moved):
        r = real(don, env, donate, moved)
        done.append(r)
        return r

    monkeypatch.setattr(execute, "_donate", spy)
    g = graph(sess, [(F32, (4, 3))],
              [("aten.mul.Scalar", [tin(0), F(2.0)]), ("aten.view.default", [tnode(0), INTS(12)]),
               ("aten.add.Scalar", [tnode(1), F(1.0), I(1)])], [(F32, (12,))])
    e = _execute(sess, g, [torch.ones(4, 3)], [(RETURN, None)])
    assert e.WhichOneof("body") == "execute_result", e
    assert torch.equal(_decode(e.execute_result.returned[0]), torch.full((12,), 3.0))
    assert done[-1] is True  # the add, written into the view's buffer


@pytest.mark.parametrize("big", [False, True], ids=["host-path", "device-stream"])
def test_an_uploaded_tensor_is_written_in_place_by_its_first_update(sess, big):
    # Regression (G2, 2026-12-10): an upload left a view whose base kept a
    # second tensor on the storage, so the first update of every uploaded
    # weight made a new copy.
    import hashlib

    from reflop_worker import uploads

    n = (uploads.LARGE // 4 + 256) if big else 1024
    src = torch.arange(n, dtype=F32)
    data = src.numpy().tobytes()
    up = cpb.UploadTensor(handle=H1, meta=meta(F32, (n // 4, 4)), data=data, final=True,
                          sha256=hashlib.sha256(data).digest())
    assert call(sess, cpb.Envelope(request_id=1, upload_tensor=up))[0].WhichOneof("body") == "uploaded"
    old = sess.handles.t[H1]
    ptr = old.data_ptr()
    g = graph(sess, [(F32, (n // 4, 4))], [("aten.add.Scalar", [tin(0), F(1.0), I(1)])], [(F32, (n // 4, 4))])
    e = _execute(sess, g, [H1], [(REBIND, H1)])
    assert e.WhichOneof("body") == "execute_result", e
    assert sess.handles.t[H1] is old and old.data_ptr() == ptr
    assert torch.equal(old.cpu().reshape(-1), src + 1)


# ---------------------------------------------------------------- when it must not


def _not_written(sess, old, value):
    assert torch.equal(old.cpu(), value), "a tensor something else still held was written in place"


def test_a_handle_that_is_not_rebound_is_not_written(sess):
    # The execute rebinds H3, not H1, the handle of the input it reads last.
    old = _store(sess, H1, torch.ones(4, 3))
    _store(sess, H3, torch.zeros(4, 3))
    e = _execute(sess, _add(sess), [H1, torch.ones(4, 3)], [(REBIND, H3)])
    assert e.WhichOneof("body") == "execute_result", e
    assert sess.handles.t[H1] is old
    _not_written(sess, old, torch.ones(4, 3))
    assert torch.equal(sess.handles.t[H3].cpu(), torch.full((4, 3), 2.0))


def test_a_tensor_held_by_two_handles_is_not_written(sess):
    old = _store(sess, H1, torch.ones(4, 3))
    sess.handles.put_new(H2, old)  # what a graph output passed through as itself leaves
    e = _execute(sess, _add(sess), [H1, torch.ones(4, 3)], [(REBIND, H1)])
    assert e.WhichOneof("body") == "execute_result", e
    assert sess.handles.t[H2] is old
    _not_written(sess, old, torch.ones(4, 3))
    assert torch.equal(sess.handles.t[H1].cpu(), torch.full((4, 3), 2.0))


def test_a_view_held_by_another_handle_is_not_written(sess):
    old = _store(sess, H1, torch.ones(4, 3))
    sess.handles.put_new(H2, old[1:])
    e = _execute(sess, _add(sess), [H1, torch.ones(4, 3)], [(REBIND, H1)])
    assert e.WhichOneof("body") == "execute_result", e
    _not_written(sess, sess.handles.t[H2], torch.ones(3, 3))


def test_a_handle_bound_to_two_inputs_is_not_written(sess):
    # in0 + in2 is rebound to H1 before in1 (the same handle) is read again.
    _store(sess, H1, torch.ones(4))
    g = graph(sess, [(F32, (4,))] * 3,
              [("aten.add.Tensor", [tin(0), tin(2), I(1)]), ("aten.mul.Tensor", [tin(1), tin(2)])],
              [(F32, (4,)), (F32, (4,))], outputs=[(0, 0), (1, 0)])
    e = _execute(sess, g, [H1, H1, torch.full((4,), 5.0)], [(REBIND, H1), (RETURN, None)])
    assert e.WhichOneof("body") == "execute_result", e
    assert torch.equal(_decode(e.execute_result.returned[0]), torch.full((4,), 5.0))
    assert torch.equal(sess.handles.t[H1].cpu(), torch.full((4,), 6.0))


def test_a_value_passed_through_as_itself_is_not_written(sess):
    # contiguous() of a contiguous tensor is the tensor itself: the same object
    # in two values of the graph, which no storage count can tell apart.
    old = _store(sess, H1, torch.ones(4))
    g = graph(sess, [(F32, (4,))] * 2,
              [("aten.contiguous.default", [tin(0), CONTIG]), ("aten.add.Tensor", [tin(0), tin(1), I(1)])],
              [(F32, (4,)), (F32, (4,))], outputs=[(0, 0), (1, 0)])
    e = _execute(sess, g, [H1, torch.ones(4)], [(STORE, H2), (REBIND, H1)])
    assert e.WhichOneof("body") == "execute_result", e
    assert sess.handles.t[H2] is old
    _not_written(sess, old, torch.ones(4))


def test_conj_physical_of_a_real_handle_is_not_written(sess):
    # conj_physical returns a real argument itself, though its schema
    # declares no alias (GH#261): mul's twin wrote H1, and H2 became H1.
    old = _store(sess, H1, torch.ones(4))
    g = graph(sess, [(F32, (4,))], [("aten.conj_physical.default", [tin(0)]), ("aten.mul.Scalar", [tnode(0), F(2.0)])],
              [(F32, (4,))])
    e = _execute(sess, g, [H1], [(STORE, H2)])
    assert e.WhichOneof("body") == "execute_result", e
    assert sess.handles.t[H1] is old and sess.handles.t[H2] is not old
    _not_written(sess, old, torch.ones(4))
    assert torch.equal(sess.handles.t[H2].cpu(), torch.full((4,), 2.0))


def test_an_intermediate_passed_through_as_itself_is_not_written(sess):
    # y = x * 2; z = contiguous(y) (y itself); w = y + 1 (y's last use) must
    # not write the buffer z, a graph output, still is.
    g = graph(sess, [(F32, (4,))],
              [("aten.mul.Scalar", [tin(0), F(2.0)]), ("aten.contiguous.default", [tnode(0), CONTIG]),
               ("aten.add.Scalar", [tnode(0), F(1.0), F(1.0)])],
              [(F32, (4,)), (F32, (4,))], outputs=[(1, 0), (2, 0)])
    e = _execute(sess, g, [torch.ones(4)], [(RETURN, None), (RETURN, None)])
    assert e.WhichOneof("body") == "execute_result", e
    assert torch.equal(_decode(e.execute_result.returned[0]), torch.full((4,), 2.0))
    assert torch.equal(_decode(e.execute_result.returned[1]), torch.full((4,), 3.0))


def test_a_graph_output_is_not_written_by_a_later_node(sess):
    g = graph(sess, [(F32, (4,))],
              [("aten.mul.Scalar", [tin(0), F(2.0)]), ("aten.add.Scalar", [tnode(0), F(1.0), F(1.0)])],
              [(F32, (4,)), (F32, (4,))], outputs=[(0, 0), (1, 0)])
    e = _execute(sess, g, [torch.ones(4)], [(RETURN, None), (RETURN, None)])
    assert e.WhichOneof("body") == "execute_result", e
    assert torch.equal(_decode(e.execute_result.returned[0]), torch.full((4,), 2.0))


def test_nothing_is_written_while_a_checkpoint_holds_the_handles(sess):
    old = _store(sess, H1, torch.ones(4, 3))
    sess.executor.cut_active = lambda: True
    e = _execute(sess, _add(sess), [H1, torch.ones(4, 3)], [(REBIND, H1)])
    assert e.WhichOneof("body") == "execute_result", e
    assert sess.handles.t[H1] is not old
    _not_written(sess, old, torch.ones(4, 3))


def test_the_session_wires_the_checkpoint_writer(sess):
    assert sess.executor.cut_active == sess.writer.busy


def test_integer_tensors_are_never_written(sess):
    """An integer tensor keeps a verified value range for the bounds checks
    (validators.set_range): written in place, a later index check would pass
    on its stale range."""
    idx = _store(sess, H1, torch.tensor([0, 1]))
    validators.set_range(idx, (0, 1))
    g = graph(sess, [(I64, (2,)), (I64, (2,))], [("aten.add.Tensor", [tin(0), tin(1), I(1)])], [(I64, (2,))])
    e = _execute(sess, g, [H1, torch.tensor([100, 100])], [(REBIND, H1)])
    assert e.WhichOneof("body") == "execute_result", e
    assert sess.handles.t[H1] is not idx and validators.known_range(idx) == (0, 1)
    # The rebound index is refused against a two-row table.
    g = graph(sess, [(F32, (2, 3)), (I64, (2,))], [("aten.index_select.default", [tin(0), I(0), tin(1)])],
              [(F32, (2, 3))])
    e = _execute(sess, g, [torch.ones(2, 3), H1], [(RETURN, None)])
    expect(e.error, cpb.ERROR_INDEX_OUT_OF_BOUNDS)
    ok_after(sess)


# ---------------------------------------------------------------- failures


def _then_fails(sess):
    """in0 * 2 rebound to H1, then index_select with an out-of-range index."""
    return graph(sess, [(F32, (2, 3)), (I64, (1,))],
                 [("aten.mul.Scalar", [tin(0), F(2.0)]), ("aten.index_select.default", [tnode(0), I(0), tin(1)])],
                 [(F32, (2, 3)), (F32, (1, 3))], outputs=[(0, 0), (1, 0)])


def test_a_failed_execute_loses_the_handles_it_wrote(sess):
    _store(sess, H1, torch.ones(2, 3))
    e = _execute(sess, _then_fails(sess), [H1, torch.tensor([7])], [(REBIND, H1), (RETURN, None)])
    expect(e.error, cpb.ERROR_INDEX_OUT_OF_BOUNDS)
    assert "1 stored tensor(s) it was updating in place are lost" in e.error.message
    assert H1 not in sess.handles.t
    # Its next use says why.
    e = _execute(sess, _add(sess, (2, 3)), [H1, torch.ones(2, 3)], [(RETURN, None)])
    expect(e.error, cpb.ERROR_UNKNOWN_HANDLE)
    assert "lost" in e.error.message
    # Freeing it forgets it.
    call(sess, cpb.Envelope(request_id=4, free=cpb.Free(handles=[H1])))
    assert H1 not in sess.handles.lost
    ok_after(sess)


def test_a_failure_before_any_write_changes_no_handle(sess):
    # The index check fails before the node that would write H1's buffer.
    old = _store(sess, H1, torch.ones(2, 3))
    g = graph(sess, [(F32, (2, 3)), (I64, (1,))],
              [("aten.index_select.default", [tin(0), I(0), tin(1)]), ("aten.mul.Scalar", [tin(0), F(2.0)])],
              [(F32, (1, 3)), (F32, (2, 3))], outputs=[(0, 0), (1, 0)])
    e = _execute(sess, g, [H1, torch.tensor([7])], [(RETURN, None), (REBIND, H1)])
    expect(e.error, cpb.ERROR_INDEX_OUT_OF_BOUNDS)
    assert "lost" not in e.error.message
    assert sess.handles.t[H1] is old
    _not_written(sess, old, torch.ones(2, 3))


def test_small_tensors_are_not_donated(sess, monkeypatch):
    monkeypatch.setattr(execute, "DONATE_MIN_BYTES", 1 << 20)
    old = _store(sess, H1, torch.ones(4, 3))
    e = _execute(sess, _add(sess), [H1, torch.ones(4, 3)], [(REBIND, H1)])
    assert e.WhichOneof("body") == "execute_result", e
    assert sess.handles.t[H1] is not old
    big = _store(sess, H2, torch.ones(1 << 18))  # 1 MiB of float32
    e = _execute(sess, _add(sess, (1 << 18,)), [H2, torch.ones(1 << 18)], [(REBIND, H2)])
    assert e.WhichOneof("body") == "execute_result", e
    assert sess.handles.t[H2] is big


def test_lost_handles_are_bounded():
    s = make_session("cpu", max_handles_per_session=4)
    for k in range(10):
        h = bytes([k + 1]) * 16
        s.handles.put_new(h, torch.ones(1))
        s.handles.lose(h)
        assert len(s.handles.lost) <= 4


# ---------------------------------------------------------------- memory (M1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_an_update_needs_no_second_copy_of_the_state():
    """mul then add, rebound: without donation the step held the old tensor,
    the intermediate and the result (3 x 64 MiB); now one buffer."""
    sess = make_session("cuda")
    n = 16 << 20  # 64 MiB of float32
    _store(sess, H1, torch.ones(n, device="cuda"))
    _store(sess, H2, torch.ones(n, device="cuda"))
    g = graph(sess, [(F32, (n,)), (F32, (n,))],
              [("aten.mul.Scalar", [tin(0), F(0.5)]), ("aten.add.Tensor", [tnode(0), tin(1), I(1)])], [(F32, (n,))])
    r = register(sess, g)
    ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash)
    ex.bindings.extend([cpb.Binding(handle=H1), cpb.Binding(handle=H2)])
    ex.outputs.append(cpb.OutputSpec(kind=REBIND, handle=H1))
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    e = call(sess, cpb.Envelope(request_id=2, execute=ex))[0]
    torch.cuda.synchronize()
    assert e.WhichOneof("body") == "execute_result", e
    assert torch.cuda.max_memory_allocated() - base < n * 4 // 2
    assert torch.equal(sess.handles.t[H1][:4].cpu(), torch.full((4,), 1.5))
