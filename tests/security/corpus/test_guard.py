# SPDX-License-Identifier: Apache-2.0
"""reflop.guard and the session fence (reflop.gcapture, ADR-124).

A guard compares a small device value with the value the client read when it
recorded the program, bit for bit. A failed guard must leave the session as
it was before the execute: nothing before the program's last guard writes a
buffer in place (ADR-120), no handle is let go of early (ADR-123), and no
random op may run before it. After a failed guard the session refuses device
work until the client acknowledges it, since requests the client pipelined
behind the failed execute were built on a wrong guess.
"""

from __future__ import annotations

import os

import pytest
import torch
from helpers import F, I, call, graph, make_session, meta, register, tensor_binding, tin, tnode
from reflop_worker import execute
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb
from reflop_worker._pb import worker_pb2 as wpb
from test_corpus import expect

F32, I64 = torch.float32, torch.int64
H1, H2 = b"\x01" * 16, b"\x02" * 16
REBIND, RETURN, DISCARD = cpb.OutputSpec.KIND_REBIND, cpb.OutputSpec.KIND_RETURN, cpb.OutputSpec.KIND_DISCARD


@pytest.fixture(autouse=True)
def small_tensors_too(monkeypatch):
    """The tests use small tensors; the worker donates and releases only from 1 MiB."""
    monkeypatch.setattr(execute, "DONATE_MIN_BYTES", 0)


@pytest.fixture(params=["cpu", "cuda"])
def sess(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    return make_session(request.param)


def _store(sess, h, t):
    sess.handles.put_new(h, t.to(sess.device))
    return sess.handles.t[h]


def _execute(sess, g, bindings, outputs, rid=2):
    """All frames of the execute. bindings: handles (bytes) or tensors (inline)."""
    r = register(sess, g)
    assert r.WhichOneof("body") == "graph_registered", r
    ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash)
    for b in bindings:
        ex.bindings.append(cpb.Binding(handle=b) if isinstance(b, bytes) else tensor_binding(b))
    for kind, h in outputs:
        ex.outputs.append(cpb.OutputSpec(kind=kind, handle=h or b""))
    return call(sess, cpb.Envelope(request_id=rid, execute=ex))


def _guard(sess, dt=F32, shape=(2,)):
    """guard(in0, in1), returned."""
    return graph(sess, [(dt, shape), (dt, shape)], [("reflop.guard.default", [tin(0), tin(1)])], [(dt, shape)])


def _kinds(frames):
    return [(f.WhichOneof("body"), f.end) for f in frames]


DTYPES = [torch.float32, torch.float16, torch.bfloat16, torch.float64, torch.int64, torch.int32, torch.int8,
          torch.uint8, torch.bool, torch.complex64]


@pytest.mark.parametrize("dt", DTYPES, ids=str)
def test_a_guard_holds_on_equal_bits_and_fails_on_others(sess, dt):
    a = torch.tensor([1, 0]).to(dt)
    b = torch.tensor([1, 1]).to(dt)
    ok = _execute(sess, _guard(sess, dt), [a, a.clone()], [(RETURN, None)])
    assert _kinds(ok) == [("guards_passed", False), ("execute_result", True)]
    bad = _execute(sess, _guard(sess, dt), [a, b], [(RETURN, None)])
    assert len(bad) == 1
    expect(bad[0].error, cpb.ERROR_GUARD_FAILED, cpb.STAGE_E2_RUNTIME)


def test_the_comparison_is_bitwise(sess):
    nan = torch.tensor([float("nan"), 1.0])
    assert _kinds(_execute(sess, _guard(sess), [nan, nan.clone()], [(RETURN, None)]))[-1] == ("execute_result", True)
    sess.fenced = False
    zero, neg = torch.tensor([0.0, 1.0]), torch.tensor([-0.0, 1.0])
    expect(_execute(sess, _guard(sess), [zero, neg], [(RETURN, None)])[0].error, cpb.ERROR_GUARD_FAILED)


def test_static_checks(sess):
    g = graph(sess, [(F32, (2,)), (F32, (3,))], [("reflop.guard.default", [tin(0), tin(1)])], [(F32, (2,))])
    expect(register(sess, g).error, cpb.ERROR_INVALID_GRAPH)
    g = graph(sess, [(F32, (2,)), (I64, (2,))], [("reflop.guard.default", [tin(0), tin(1)])], [(F32, (2,))])
    expect(register(sess, g).error, cpb.ERROR_INVALID_GRAPH)
    expect(register(sess, _guard(sess, F32, (1025,))).error, cpb.ERROR_INVALID_GRAPH)
    assert register(sess, _guard(sess, F32, (1024,))).WhichOneof("body") == "graph_registered"


def test_a_random_op_before_the_last_guard_is_refused(sess):
    # bernoulli advances the session generator: a failed guard after it
    # would leave the session other than it was.
    shape = (2,)
    rng_first = graph(sess, [(F32, shape), (F32, shape)],
                      [("aten.bernoulli.p", [tin(0), F(0.5), gpb.Arg(none=True)]),
                       ("reflop.guard.default", [tin(0), tin(1)])],
                      [(F32, shape), (F32, shape)], outputs=[(0, 0), (1, 0)])
    expect(register(sess, rng_first).error, cpb.ERROR_INVALID_GRAPH, cpb.STAGE_V2_STRUCTURE)
    rng_after = graph(sess, [(F32, shape), (F32, shape)],
                      [("reflop.guard.default", [tin(0), tin(1)]),
                       ("aten.bernoulli.p", [tin(0), F(0.5), gpb.Arg(none=True)])],
                      [(F32, shape), (F32, shape)], outputs=[(0, 0), (1, 0)])
    assert register(sess, rng_after).WhichOneof("body") == "graph_registered"


def _fence(sess):
    expect(_execute(sess, _guard(sess), [torch.zeros(2), torch.ones(2)], [(RETURN, None)])[0].error,
           cpb.ERROR_GUARD_FAILED)
    assert sess.fenced


def test_a_failed_guard_fences_the_session_until_cleared(sess):
    _fence(sess)
    # Device work, saves and seeds are refused, pipelined or not.
    frames = _execute(sess, _guard(sess), [torch.zeros(2), torch.zeros(2)], [(RETURN, None)])
    expect(frames[0].error, cpb.ERROR_GUARD_FENCED)
    _store(sess, H1, torch.ones(3))
    out = call(sess, cpb.Envelope(request_id=3, fetch=cpb.Fetch(handles=[H1])))
    expect(out[-1].error, cpb.ERROR_GUARD_FENCED)
    expect(call(sess, cpb.Envelope(request_id=4, reseed=cpb.Reseed(seed=1)))[0].error, cpb.ERROR_GUARD_FENCED)
    # Uploads, frees, registrations and pings go on.
    assert call(sess, cpb.Envelope(request_id=5, ping=cpb.Ping(nonce=7)))[0].pong.nonce == 7
    assert call(sess, cpb.Envelope(request_id=6, free=cpb.Free(handles=[H1])))[0].WhichOneof("body") == "freed"
    up = cpb.UploadTensor(handle=H2, meta=meta(F32, (2,)), data=torch.ones(2).numpy().tobytes(), final=True)
    assert call(sess, cpb.Envelope(request_id=7, upload_tensor=up))[0].WhichOneof("body") == "uploaded"
    g = graph(sess, [(F32, (2,))], [("aten.mul.Scalar", [tin(0), F(2.0)])], [(F32, (2,))])
    assert register(sess, g).WhichOneof("body") == "graph_registered"
    # The acknowledgement lifts the fence, and is idempotent.
    for rid in (8, 9):
        r = call(sess, cpb.Envelope(request_id=rid, clear_guard_fence=cpb.ClearGuardFence()))
        assert _kinds(r) == [("guard_fence_cleared", True)]
    assert not sess.fenced
    assert _kinds(_execute(sess, _guard(sess), [torch.zeros(2), torch.zeros(2)], [(RETURN, None)]))[-1] == \
        ("execute_result", True)


def test_snapshots_and_restores_are_fenced(sess, tmp_path):
    _store(sess, H1, torch.ones(3))
    _fence(sess)
    fd = os.open(tmp_path / "s", os.O_RDWR | os.O_CREAT, 0o600)
    with pytest.raises(Exception) as e:
        sess.snapshot_write(wpb.SnapshotWrite(request_id=1, handles=[H1], keys=["a"]), fd, None, None)
    assert e.value.code == cpb.ERROR_GUARD_FENCED
    with pytest.raises(OSError):
        os.close(fd)  # the worker closed it
    fd = os.open(tmp_path / "s", os.O_RDONLY)
    with pytest.raises(Exception) as e:
        sess.snapshot_read(wpb.SnapshotRead(request_id=2, keys=["a"], handles=[H2]), fd)
    assert e.value.code == cpb.ERROR_GUARD_FENCED


def _update_then_guard(sess, shape=(4, 3)):
    """in0 * 2 (rebound: may run in place), then guard(in1, in2)."""
    return graph(sess, [(F32, shape), (F32, (2,)), (F32, (2,))],
                 [("aten.mul.Scalar", [tin(0), F(2.0)]), ("reflop.guard.default", [tin(1), tin(2)])],
                 [(F32, shape), (F32, (2,))], outputs=[(0, 0), (1, 0)])


def test_nothing_before_the_last_guard_is_written_in_place(sess):
    old = _store(sess, H1, torch.full((4, 3), 3.0))
    frames = _execute(sess, _update_then_guard(sess), [H1, torch.zeros(2), torch.ones(2)],
                      [(REBIND, H1), (DISCARD, None)])
    expect(frames[0].error, cpb.ERROR_GUARD_FAILED)
    assert sess.handles.t[H1] is old
    assert torch.equal(old.cpu(), torch.full((4, 3), 3.0))


def test_a_node_after_the_last_guard_may_still_be_donated(sess):
    g = graph(sess, [(F32, (4, 3)), (F32, (2,)), (F32, (2,))],
              [("reflop.guard.default", [tin(1), tin(2)]), ("aten.mul.Scalar", [tin(0), F(2.0)])],
              [(F32, (2,)), (F32, (4, 3))], outputs=[(0, 0), (1, 0)])
    old = _store(sess, H1, torch.full((4, 3), 3.0))
    ptr = old.data_ptr()
    del old
    frames = _execute(sess, g, [H1, torch.zeros(2), torch.zeros(2)], [(DISCARD, None), (REBIND, H1)])
    assert _kinds(frames) == [("guards_passed", False), ("execute_result", True)]
    assert sess.handles.t[H1].data_ptr() == ptr
    assert torch.equal(sess.handles.t[H1].cpu(), torch.full((4, 3), 6.0))


def test_a_failed_guard_lets_go_of_no_handle(sess):
    # H2 is rebound and never read: without a guard it would be released
    # before the program runs (ADR-123), and lost if the execute failed.
    g = graph(sess, [(F32, (4, 3)), (F32, (2,)), (F32, (2,))],
              [("aten.mul.Scalar", [tin(0), F(2.0)]), ("reflop.guard.default", [tin(1), tin(2)])],
              [(F32, (4, 3)), (F32, (2,))], outputs=[(0, 0), (1, 0)])
    _store(sess, H2, torch.full((4, 3), 5.0))
    frames = _execute(sess, g, [torch.ones(4, 3), torch.zeros(2), torch.ones(2)], [(REBIND, H2), (DISCARD, None)])
    expect(frames[0].error, cpb.ERROR_GUARD_FAILED)
    assert torch.equal(sess.handles.t[H2].cpu(), torch.full((4, 3), 5.0))
    assert not sess.handles.released
    call(sess, cpb.Envelope(request_id=3, clear_guard_fence=cpb.ClearGuardFence()))
    frames = _execute(sess, g, [torch.ones(4, 3), torch.zeros(2), torch.zeros(2)], [(REBIND, H2), (DISCARD, None)])
    assert _kinds(frames) == [("guards_passed", False), ("execute_result", True)]
    assert torch.equal(sess.handles.t[H2].cpu(), torch.full((4, 3), 2.0))


def test_a_guard_is_a_cuda_graph_cut(sess):
    # ADR-125: a guard reads the device, so it never runs inside a CUDA
    # graph; the nodes around it may (tests/security/corpus/test_cuda_graphs.py).
    from reflop_worker.cudagraphs import GraphCache

    nodes = [("aten.mul.Scalar", [tin(0), F(2.0)])] + [("aten.mul.Scalar", [tnode(k), F(1.0)]) for k in range(40)]
    nodes.append(("reflop.guard.default", [tin(1), tin(2)]))
    g = graph(sess, [(F32, (2,)), (F32, (2,)), (F32, (2,))], nodes, [(F32, (2,)), (F32, (2,))],
              outputs=[(40, 0), (41, 0)])
    r = register(sess, g)
    prog = sess.programs[r.graph_registered.graph_hash]
    sess.executor.compile(prog)
    assert GraphCache.cut_nodes(prog) == {41}
    assert GraphCache.eligible(prog)


def test_a_guard_failure_names_its_node(sess):
    g = graph(sess, [(F32, (2,)), (F32, (2,))],
              [("aten.mul.Scalar", [tin(0), F(1.0)]), ("reflop.guard.default", [tnode(0), tin(1)])],
              [(F32, (2,))])
    err = _execute(sess, g, [torch.zeros(2), torch.ones(2)], [(DISCARD, None)])[0].error
    expect(err, cpb.ERROR_GUARD_FAILED)
    assert err.has_node and err.node_index == 1


def test_an_index_check_before_a_guard_is_not_a_guard_failure(sess):
    g = graph(sess, [(F32, (3,)), (I64, (1,)), (F32, (2,)), (F32, (2,))],
              [("aten.index_select.default", [tin(0), I(0), tin(1)]), ("reflop.guard.default", [tin(2), tin(3)])],
              [(F32, (1,)), (F32, (2,))], outputs=[(0, 0), (1, 0)])
    frames = _execute(sess, g, [torch.ones(3), torch.tensor([7]), torch.zeros(2), torch.zeros(2)],
                      [(RETURN, None), (DISCARD, None)])
    expect(frames[0].error, cpb.ERROR_INDEX_OUT_OF_BOUNDS)
    assert not sess.fenced
