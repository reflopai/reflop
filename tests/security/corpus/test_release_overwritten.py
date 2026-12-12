# SPDX-License-Identifier: Apache-2.0
"""A handle an execute replaces without reading it lets go of its old tensor
before the program runs (ADR-123).

Regression (G2, 2026-12-10): a reflop.capture replay rebinds the step's
gradients, which the step never reads (zero_grad(set_to_none=True)), and the
worker kept the old gradients until the commit: a captured full fine-tuning
step held one gradient set (the size of the weights) above native. The
price, as for buffer donation (ADR-120): if the execute fails, those handles
are lost, and their next use says so. A handle the execute reads, a tensor
another handle or view shares, and anything while a snapshot or checkpoint is
being written keep the old rule (unchanged on failure). A small tensor too,
unless the program's previous execute was long enough to pay for releasing
it (GH#210) and nothing else refers to it.
"""

from __future__ import annotations

import pytest
import torch
from helpers import F, I, call, graph, make_session, register, tensor_binding, tin, tnode
from reflop_worker import execute
from reflop_worker._pb import compute_pb2 as cpb
from test_corpus import expect, ok_after

F32, I64 = torch.float32, torch.int64
H1, H2 = b"\x01" * 16, b"\x02" * 16
REBIND, RETURN = cpb.OutputSpec.KIND_REBIND, cpb.OutputSpec.KIND_RETURN


@pytest.fixture(autouse=True)
def small_tensors_too(monkeypatch):
    """The tests use small tensors; the worker releases only from 1 MiB."""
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
    r = register(sess, g)
    assert r.WhichOneof("body") == "graph_registered", r
    ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash)
    for b in bindings:
        ex.bindings.append(cpb.Binding(handle=b) if isinstance(b, bytes) else tensor_binding(b))
    for kind, h in outputs:
        ex.outputs.append(cpb.OutputSpec(kind=kind, handle=h or b""))
    return call(sess, cpb.Envelope(request_id=2, execute=ex))[0]


def _overwrite(sess):
    """in0 * 2, to be rebound to a handle the graph does not read."""
    return graph(sess, [(F32, (2, 3))], [("aten.mul.Scalar", [tin(0), F(2.0)])], [(F32, (2, 3))])


def _overwrite_then_fail(sess):
    """in0 * 2 (rebound), then an index_select with an out-of-range index."""
    return graph(sess, [(F32, (2, 3)), (I64, (1,))],
                 [("aten.mul.Scalar", [tin(0), F(2.0)]), ("aten.index_select.default", [tnode(0), I(0), tin(1)])],
                 [(F32, (2, 3)), (F32, (1, 3))], outputs=[(0, 0), (1, 0)])


def _fail(sess):
    e = _execute(sess, _overwrite_then_fail(sess), [torch.ones(2, 3), torch.tensor([7])],
                 [(REBIND, H1), (RETURN, None)])
    expect(e.error, cpb.ERROR_INDEX_OUT_OF_BOUNDS)
    return e


def test_an_overwritten_handle_gets_its_new_tensor(sess):
    old = _store(sess, H1, torch.zeros(2, 3))
    e = _execute(sess, _overwrite(sess), [torch.full((2, 3), 3.0)], [(REBIND, H1)])
    assert e.WhichOneof("body") == "execute_result", e
    assert sess.handles.t[H1] is not old
    assert torch.equal(sess.handles.t[H1].cpu(), torch.full((2, 3), 6.0))
    assert not sess.handles.released


def test_a_failed_execute_loses_the_handles_it_was_replacing(sess):
    _store(sess, H1, torch.zeros(2, 3))
    e = _fail(sess)
    assert "1 stored tensor(s) it was replacing are lost" in e.error.message
    assert H1 not in sess.handles.t and H1 in sess.handles.lost and not sess.handles.released
    e = _execute(sess, _overwrite(sess), [torch.ones(2, 3)], [(REBIND, H1)])
    expect(e.error, cpb.ERROR_UNKNOWN_HANDLE)
    assert "lost" in e.error.message
    call(sess, cpb.Envelope(request_id=4, free=cpb.Free(handles=[H1])))
    assert H1 not in sess.handles.lost
    ok_after(sess)


def _kept(sess, old):
    """The execute failed and H1 still holds its old tensor, unchanged."""
    e = _fail(sess)
    assert "lost" not in e.error.message
    assert sess.handles.t[H1] is old and torch.equal(old.cpu(), torch.zeros(2, 3))


def test_a_tensor_another_handle_holds_is_kept(sess):
    old = _store(sess, H1, torch.zeros(2, 3))
    sess.handles.put_new(H2, old)
    _kept(sess, old)


def test_a_tensor_a_view_shares_is_kept(sess):
    old = _store(sess, H1, torch.zeros(2, 3))
    sess.handles.put_new(H2, old[1:])
    _kept(sess, old)


def test_nothing_is_released_while_a_checkpoint_is_written(sess):
    old = _store(sess, H1, torch.zeros(2, 3))
    sess.executor.cut_active = lambda: True
    _kept(sess, old)


def test_small_tensors_are_kept(sess, monkeypatch):
    monkeypatch.setattr(execute, "DONATE_MIN_BYTES", 1 << 20)
    old = _store(sess, H1, torch.zeros(2, 3))
    _kept(sess, old)


def _after_a_run(sess, monkeypatch, per_tensor):
    """Small tensors (under DONATE_MIN_BYTES): run the failing program once
    with a valid index, so it has a last_us and H1 holds its output, as a
    replayed step's gradients do; then set SMALL_RELEASE_US from it."""
    monkeypatch.setattr(execute, "DONATE_MIN_BYTES", 1 << 20)
    g = _overwrite_then_fail(sess)
    _store(sess, H1, torch.zeros(2, 3))
    e = _execute(sess, g, [torch.ones(2, 3), torch.tensor([1])], [(REBIND, H1), (RETURN, None)])
    assert e.WhichOneof("body") == "execute_result", e
    prog = sess.programs[register(sess, g).graph_registered.graph_hash]
    assert prog.last_us == e.execute_result.duration_us
    monkeypatch.setattr(execute, "SMALL_RELEASE_US", per_tensor(prog.last_us))


def _small_kept(sess, old):
    e = _fail(sess)
    assert "lost" not in e.error.message
    assert sess.handles.t[H1] is old and torch.equal(old.cpu(), torch.full((2, 3), 2.0))


def test_small_tensors_are_released_after_a_long_enough_execute(sess, monkeypatch):
    """GH#210: one small tensor costs SMALL_RELEASE_US of the previous
    execute; a captured LoRA step's small gradients stayed next to the new
    ones. Released, so the failed execute loses H1."""
    _after_a_run(sess, monkeypatch, lambda us: us)
    e = _fail(sess)
    assert "1 stored tensor(s) it was replacing are lost" in e.error.message
    assert H1 not in sess.handles.t and H1 in sess.handles.lost


def test_small_tensors_are_kept_after_a_short_execute(sess, monkeypatch):
    _after_a_run(sess, monkeypatch, lambda us: us + 1)
    _small_kept(sess, sess.handles.t[H1])


def test_a_small_tensor_another_handle_holds_is_kept(sess, monkeypatch):
    _after_a_run(sess, monkeypatch, lambda us: 0)
    sess.handles.put_new(H2, sess.handles.t[H1])
    e = _fail(sess)
    assert "lost" not in e.error.message
    assert sess.handles.t[H1] is sess.handles.t[H2]


def test_a_small_tensor_a_view_shares_is_kept(sess, monkeypatch):
    _after_a_run(sess, monkeypatch, lambda us: 0)
    sess.handles.put_new(H2, sess.handles.t[H1][1:])
    e = _fail(sess)
    assert "lost" not in e.error.message and H1 in sess.handles.t


def test_a_small_tensor_referred_to_elsewhere_is_kept(sess, monkeypatch):
    """Any reference outside the handle table (a CUDA graph, here the test)
    keeps a small tensor: nothing scans for it."""
    _after_a_run(sess, monkeypatch, lambda us: 0)
    _small_kept(sess, sess.handles.t[H1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_a_replaced_tensor_is_not_held_next_to_its_replacement():
    sess = make_session("cuda")
    n = 16 << 20  # 64 MiB of float32
    _store(sess, H1, torch.zeros(n, device="cuda"))
    _store(sess, H2, torch.ones(n, device="cuda"))
    g = graph(sess, [(F32, (n,))], [("aten.mul.Scalar", [tin(0), F(2.0)])], [(F32, (n,))])
    r = register(sess, g)
    ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash)
    ex.bindings.append(cpb.Binding(handle=H2))
    ex.outputs.append(cpb.OutputSpec(kind=REBIND, handle=H1))
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    e = call(sess, cpb.Envelope(request_id=2, execute=ex))[0]
    torch.cuda.synchronize()
    assert e.WhichOneof("body") == "execute_result", e
    assert torch.cuda.max_memory_allocated() - base < n * 4 // 2
    assert torch.equal(sess.handles.t[H1][:4].cpu(), torch.full((4,), 2.0))
