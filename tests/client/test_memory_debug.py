# SPDX-License-Identifier: Apache-2.0
"""torch.cuda's allocator history, snapshots and memory pools under reflop
run (reflop/_shim_memory.py, ADR-169), through the torch._C bindings the
shim installs, here on in-process sessions. On CUDA the in-process worker's
allocator is this process's own: each test turns its history off again."""

from __future__ import annotations

import gc
import os
import pickle

import pytest
import reflop
import torch
from reflop import _shim_memory as M
from reflop import session
from reflop._pb import compute_pb2 as cpb
from reflop._shim_graphs import _pool_ids
from reflop.errors import ReflopError

HERE = os.path.abspath(__file__)


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    from reflop import _syncs

    monkeypatch.setattr(_syncs, "oom_observer", M.observe)  # as install() sets it
    M._tls.__dict__.clear()
    yield
    M._tls.__dict__.clear()
    M._observers.clear()
    if torch.cuda.is_available():
        torch.cuda.memory._record_memory_history(None)
        torch._C._cuda_setMemoryMetadata("")


@pytest.fixture(scope="module")
def dev(devname):
    return reflop.device(index=125, local=devname)


@pytest.fixture(scope="module")
def info_dev(devname):
    """A session whose in-process Owner allowed gpu-info."""
    os.environ["REFLOP_LOCAL_ALLOW"] = "gpu-info"
    try:
        return reflop.device(index=126, local=devname)
    finally:
        del os.environ["REFLOP_LOCAL_ALLOW"]


def _bind(sess):
    sess.memdebug = None
    for name in ("record_values", "_upload", "release", "_execute", "_send_frees"):
        sess.__dict__.pop(name, None)  # hooks an earlier test left on the shared session
    return M.bindings(lambda: sess, lambda: sess, lambda d, **k: 0, _pool_ids)


def _cuda(devname):
    if devname != "cuda":
        pytest.skip("needs CUDA")


def _off(B):
    B["_cuda_record_memory_history"](None, None, "python", 1)


def test_arguments_are_checked_as_pytorch_checks_them(dev):
    sess = session.of_device(dev)
    B = _bind(sess)
    rec = B["_cuda_record_memory_history"]
    for args, msg in ((("bogus", "all", "all", 1), "expected state"), (("all", "bogus", "all", 1), "expected context"),
                      (("all", "all", "bogus", 1), "expected stacks")):
        with pytest.raises(RuntimeError, match=msg):
            rec(*args)
    with pytest.raises(RuntimeError, match="Unknown TraceEntry action: nope"):
        rec("all", "all", "all", 1, False, False, False, ["nope"])
    with pytest.raises(TypeError):
        rec("all", "all", "all", -1)
    with pytest.raises(TypeError):
        B["_cuda_setMemoryMetadata"](5)
    # Metadata is the thread's own and needs no session.
    B["_cuda_setMemoryMetadata"]("x")
    assert B["_cuda_getMemoryMetadata"]() == "x"
    assert B["_cuda_getAllocator"]() is M.DEFAULT_ALLOCATOR
    with pytest.raises(ReflopError, match="custom allocator"):
        B["MemPool"](allocator=object())


def test_a_cpu_session_or_an_old_owner_says_so(dev, devname, monkeypatch):
    sess = session.of_device(dev)
    B = _bind(sess)
    if devname == "cpu":
        with pytest.raises(ReflopError, match="needs a CUDA device"):
            B["_cuda_record_memory_history"]("all", "all", "python", 1)
        with pytest.raises(ReflopError, match="needs a CUDA device"):
            B["MemPool"]()
    caps = [c for c in sess.caps.capabilities if c != M.CAPABILITY]
    old = type(sess.caps)()
    old.CopyFrom(sess.caps)
    del old.capabilities[:]
    old.capabilities.extend(caps)
    monkeypatch.setattr(sess, "caps", old)
    for call in (lambda: B["_cuda_memorySnapshot"](None), lambda: B["MemPool"](),
                 lambda: B["_cuda_record_memory_history"]("all", "all", "python", 1)):
        with pytest.raises(ReflopError, match=f"needs reflopd {M.VERSION} or newer"):
            call()
    assert B["_cuda_isHistoryEnabled"]() is False


def _model(x):
    return torch.relu(x @ x)  # the line a snapshot names


def _line(fn, text):
    lines, start = __import__("inspect").getsourcelines(fn)
    return start + next(i for i, ln in enumerate(lines) if text in ln)


def test_frames_are_the_programs_own(dev, devname):
    _cuda(devname)
    sess = session.of_device(dev)
    B = _bind(sess)
    B["_cuda_record_memory_history"]("all", "all", "python", 10**6)
    assert "record_values" in sess.__dict__  # the hooks are on while recording
    x = torch.randn(64, 64).to(dev)
    y = _model(x)
    B["_cuda_setMemoryMetadata"]("step 1")
    z = y * 2
    B["_cuda_setMemoryMetadata"]("")
    snap = B["_cuda_memorySnapshot"](None)
    traces = snap["device_traces"][0]
    model_line = _line(_model, "x @ x")
    allocs = [e for e in traces if e["action"] == "alloc"]
    assert any(e["frames"][0]["name"] == "_model" and e["frames"][0]["line"] == model_line for e in allocs)
    assert all(not f["filename"].startswith(M._HERE) for e in traces for f in e["frames"])
    assert any(e["user_metadata"] == "step 1" for e in allocs)
    assert all(set(e) >= {"action", "size", "stream", "time_us", "compile_context", "user_metadata", "pool_id",
                          "frames"} for e in traces)
    live = [b for s in snap["segments"] for b in s["blocks"] if b["state"] == "active_allocated" and b["frames"]]
    assert any(b["frames"][0]["filename"] == HERE for b in live)
    assert snap["external_annotations"] == [] and snap["host_segments"] == []
    del y, z
    # context=None: no frames in the history, metadata still there.
    B["_cuda_record_memory_history"]("all", None, "python", 10**6, True)
    B["_cuda_setMemoryMetadata"]("m")
    w = x + 1
    traces = B["_cuda_memorySnapshot"](None)["device_traces"][0]
    assert traces and all("frames" not in e for e in traces)
    assert any(e["user_metadata"] == "m" for e in traces)
    _off(B)
    assert "record_values" not in sess.__dict__  # and off again: recording costs nothing
    assert B["_cuda_isHistoryEnabled"]() is False
    del w


def test_a_free_with_context_alloc_shows_its_allocation(dev, devname):
    _cuda(devname)
    sess = session.of_device(dev)
    B = _bind(sess)
    B["_cuda_record_memory_history"]("all", "alloc", "python", 10**6, True)
    a = torch.ones(1 << 16).to(dev) * 3  # the allocation's line
    made = _line(test_a_free_with_context_alloc_shows_its_allocation, "* 3  # the allocation's line")
    a.cpu()
    del a
    gc.collect()
    torch.ones(1).to(dev).cpu()  # sends the free
    traces = B["_cuda_memorySnapshot"](None)["device_traces"][0]
    frees = [e for e in traces if e["action"] == "free_requested" and e["size"] >= 4 << 16]
    assert frees and frees[-1]["frames"] and frees[-1]["frames"][0]["line"] == made
    _off(B)


def test_dump_snapshot_feeds_pytorchs_viewer(dev, devname, tmp_path):
    _cuda(devname)
    sess = session.of_device(dev)
    B = _bind(sess)
    B["_cuda_record_memory_history"]("all", "all", "python", 10**6, True)
    x = torch.randn(128, 128).to(dev)
    y = _model(x)
    snap = B["_cuda_memorySnapshot"](None)
    path = tmp_path / "snap.pickle"
    path.write_bytes(pickle.dumps(snap))
    from torch.cuda import _memory_viz

    assert "<svg" in _memory_viz.segments(snap)
    assert _memory_viz.trace_plot(snap)
    _off(B)
    del y


def test_pools_route_allocations_and_count_uses(dev, devname):
    _cuda(devname)
    sess = session.of_device(dev)
    B = _bind(sess)
    P = B["MemPool"]()
    assert P.id[0] == 0 and P.use_count() == 1
    Q = B["MemPool"](use_on_oom=True)
    worker = sess.conn.worker
    with B["use_mem_pool"](P):
        assert P.use_count() == 2 and M.current_pool() == P.id[1]
        with B["use_mem_pool"](Q):
            a = torch.ones(1 << 18).to(dev) * 2  # the innermost pool takes it
        b = torch.ones(1 << 18).to(dev) * 2
    assert P.use_count() == 1 and Q.use_count() == 1 and M.current_pool() == 0
    c = torch.ones(1 << 18).to(dev) * 2
    assert "record_values" not in sess.__dict__
    segs = B["_cuda_memorySnapshot"]((0, 0, False))["segments"]
    pools = {s["segment_pool_id"] for s in segs}
    assert {P.id, Q.id} <= pools
    assert [s for s in B["_cuda_memorySnapshot"]((*P.id, False))["segments"]]
    assert all(s["segment_pool_id"] == Q.id for s in B["_cuda_memorySnapshot"]((*Q.id, False))["segments"])
    assert B["_cuda_memorySnapshot"]((0, 999, False))["segments"] == []
    del a, b, c
    n = P.id[1]
    del P
    gc.collect()
    torch.ones(1).to(dev).cpu()  # the next flush releases it on the Owner
    assert n not in sess.memdebug.pools and not sess.memdebug.dropped
    if worker is not None and worker.memory is not None:
        assert n not in worker.memory.pools
    del Q


def _recorder(seen):
    return lambda *a: seen.append(a)


def test_oom_observers_get_the_workers_oom(dev, info_dev, devname):
    _cuda(devname)
    for d, allowed in ((dev, False), (info_dev, True)):
        sess = session.of_device(d)
        B = _bind(sess)
        seen: list = []
        B["_cuda_attach_out_of_memory_observer"](_recorder(seen))
        total_memory = torch.cuda.get_device_properties(0).total_memory
        fraction = (16 << 20) / total_memory  # 16 MiB on any GPU, under the 64 MiB below
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(fraction)  # the in-process worker's allocator
        try:
            with pytest.raises(torch.OutOfMemoryError):
                torch.ones(1, device=d).expand(4096, 4096).contiguous().cpu()
        finally:
            torch.cuda.set_per_process_memory_fraction(1.0)
        assert len(seen) == 1
        device, size, total, free = seen[0]
        # With a memory fraction PyTorch passes the fraction's limit as the total.
        assert device == 0 and size > 0 and abs(total - total_memory * fraction) <= 1
        assert (free > 0) == allowed
        M._observers.clear()


def test_tags_follow_the_graphs_nodes():
    """A node's site, pool and green context go to its graph node, after dead nodes are dropped."""
    from reflop._pb import graph_pb2 as gpb
    from reflop.trace import CPU, GraphBuilder, Trace, Value

    t = Trace()
    a = torch.empty(2, device="meta")
    x = Value(CPU, a, payload=torch.ones(2))
    v0 = t.record("aten.neg.default", [("t", x)], [a])[0]
    t.record("aten.neg.default", [("t", x)], [a])  # dead
    v2 = t.record("aten.neg.default", [("t", v0)], [a])[0]
    gb = GraphBuilder(t, gpb.Device(kind=gpb.DEVICE_CPU), [v2])
    n = len(gb.build().graph.nodes)
    tags = M.graph_tags(gb.node_index, {0: (5, 0, None, 0), 1: (6, 3, None, 4), 2: (7, 2, None, 9)}, n)
    assert list(tags.sites) == [5, 7] and list(tags.pools) == [0, 2] and list(tags.contexts) == [0, 9]
    assert M.graph_tags(gb.node_index, {1: (6, 3, None, 4)}, n) is None


def test_an_observer_that_raises_leaves_the_oom(recwarn):
    from reflop.errors import OutOfMemoryError

    err = OutOfMemoryError(cpb.ERROR_OUT_OF_MEMORY, "out of memory")
    err.oom = cpb.OutOfMemory(size=8, device_total=16, device_free=0)
    seen = []
    M._observers.extend([lambda *a: 1 / 0, lambda *a: seen.append(a)])
    M.observe(err)  # no exception: the program gets the OOM
    M.observe(err)  # once per error
    assert seen == [(0, 8, 16, 0)]
    assert any("ZeroDivisionError" in str(w.message) for w in recwarn)


def test_a_capture_gives_the_frees_hook_back(dev, devname):
    _cuda(devname)
    import types

    from reflop._shim_graphs import Capture

    sess = session.of_device(dev)
    B = _bind(sess)
    P = B["MemPool"]()
    hook = sess.__dict__["_send_frees"]
    sess.graph_capture = object()
    held = sess._send_frees = lambda keep=None: []  # as Capture.install sets it
    M.update_hooks(sess)
    assert sess.__dict__["_send_frees"] is held  # the capture's own stays
    Capture.uninstall(types.SimpleNamespace(sess=sess))
    assert "_send_frees" in sess.__dict__ and sess.__dict__["_send_frees"] is not held
    n = P.id[1]
    del P, hook
    gc.collect()
    torch.ones(1).to(dev).cpu()
    assert n not in sess.memdebug.pools  # released through the hook again


def test_annotate_confirms_guards_before_the_lock(dev, devname, monkeypatch):
    _cuda(devname)
    sess = session.of_device(dev)
    B = _bind(sess)
    B["_cuda_record_memory_history"]("all", "all", "python", 1000)
    x = torch.ones(4).to(dev) * 2
    x.cpu()
    from reflop import _session_state as state

    held = []
    real = state._confirm_guards
    monkeypatch.setattr(state, "_confirm_guards", lambda s: (held.append(s.lock._is_owned()), real(s))[1])
    B["_annotate_tensor"](x, "note") if "_annotate_tensor" in B else M.annotate(sess, "a", x, "note")
    assert held and held[0] is False
    _off(B)


def test_ops_recorded_in_a_pool_block_keep_the_pool_after_it(dev, devname):
    _cuda(devname)
    sess = session.of_device(dev)
    B = _bind(sess)
    P = B["MemPool"]()
    x = torch.ones(1 << 18).to(dev)
    x.cpu()
    with B["use_mem_pool"](P):
        y = x * 2  # recorded in the block, sent after it
    assert "record_values" not in sess.__dict__ and "_execute" in sess.__dict__
    y.cpu()
    assert "_execute" not in sess.__dict__  # sent: the hook is gone again
    segs = B["_cuda_memorySnapshot"]((*P.id, False))["segments"]
    assert segs and all(s["segment_pool_id"] == P.id for s in segs)
    del P


def test_a_refused_release_is_tried_again(dev, devname, monkeypatch):
    _cuda(devname)
    from concurrent.futures import Future

    sess = session.of_device(dev)
    B = _bind(sess)
    P = B["MemPool"]()
    n = P.id[1]
    real = sess.conn.request

    def refuse(env, *a, **k):
        if env.WhichOneof("body") == "session_runtime" and env.session_runtime.op == cpb.SessionRuntime.OP_RELEASE_MEM_POOLS:
            f = Future()
            f.set_exception(ReflopError("the paused queue is full"))
            return f
        return real(env, *a, **k)

    monkeypatch.setattr(sess.conn, "request", refuse)
    del P
    gc.collect()
    with pytest.raises(ReflopError):
        torch.ones(1).to(dev).cpu()  # the refused release surfaces at the next read
    assert n in sess.memdebug.pools and n in sess.memdebug.dropped
    monkeypatch.setattr(sess.conn, "request", real)
    torch.ones(1).to(dev).cpu()
    assert n not in sess.memdebug.pools and not sess.memdebug.dropped


def test_entries_keep_the_frames_of_the_context_they_were_recorded_with(dev, devname):
    """As natively: switching history to context=None keeps the frames of
    the entries recorded before, and later entries have none."""
    _cuda(devname)
    sess = session.of_device(dev)
    B = _bind(sess)
    B["_cuda_record_memory_history"]("all", "all", "python", 10**6, True)
    y = torch.ones(1 << 16).to(dev) * 3
    y.cpu()
    B["_cuda_record_memory_history"]("all", None, "python", 10**6)
    z = torch.ones(1 << 17).to(dev) * 3
    z.cpu()
    traces = B["_cuda_memorySnapshot"](None)["device_traces"][0]
    first = [e for e in traces if e["action"] == "alloc" and e["size"] == 4 << 16]
    later = [e for e in traces if e["action"] == "alloc" and e["size"] == 4 << 17]
    assert first and all(e.get("frames") for e in first)
    assert later and all("frames" not in e for e in later)
    _off(B)


def test_annotating_a_view_names_its_storage(dev, devname):
    _cuda(devname)
    sess = session.of_device(dev)
    B = _bind(sess)
    B["_cuda_record_memory_history"]("all", "all", "python", 1000, True)
    x = torch.ones(8).to(dev) * 2
    x.cpu()
    M.annotate(sess, "torch.cuda.memory._annotate_tensor", x.view(2, 4), "note")
    traces = B["_cuda_memorySnapshot"](None)["device_traces"][0]
    assert any(e["action"] == "annotate" and e["user_metadata"] == "note" for e in traces)
    _off(B)


def test_an_observer_error_under_warnings_as_errors_leaves_the_oom():
    import warnings

    from reflop.errors import OutOfMemoryError

    err = OutOfMemoryError(cpb.ERROR_OUT_OF_MEMORY, "out of memory")
    err.oom = cpb.OutOfMemory(size=8, device_total=16, device_free=0)
    seen = []
    M._observers.extend([lambda *a: 1 / 0, lambda *a: seen.append(a)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        M.observe(err)
    assert seen == [(0, 8, 16, 0)]


def test_a_refused_pool_create_is_forgotten_and_releases_are_batched(dev, devname, monkeypatch):
    _cuda(devname)
    from reflop_worker import memdebug

    sess = session.of_device(dev)
    B = _bind(sess)
    sess.conn.worker.memory.release_pools(list(sess.conn.worker.memory.pools))  # earlier tests' pools
    monkeypatch.setattr(memdebug, "POOLS_MAX", 2)
    pools = [B["MemPool"]() for _ in range(3)]  # the worker refuses the third
    with pytest.raises(ReflopError, match="at most 2 memory pools"):
        torch.ones(1).to(dev).cpu()
    assert pools[2].id[1] not in sess.memdebug.pools
    sent = []
    real = sess.conn.request

    def spy(env, *a, **k):
        if env.WhichOneof("body") == "session_runtime" and env.session_runtime.op == cpb.SessionRuntime.OP_RELEASE_MEM_POOLS:
            sent.append(list(env.session_runtime.released_pools))
        return real(env, *a, **k)

    monkeypatch.setattr(sess.conn, "request", spy)
    monkeypatch.setattr(M, "RELEASE_MAX", 1)
    ids = [p.id[1] for p in pools[:2]]
    del pools
    gc.collect()
    torch.ones(1).to(dev).cpu()
    assert sorted(i for batch in sent for i in batch) == sorted(ids) and all(len(b) == 1 for b in sent)
    assert not sess.memdebug.pools


def test_a_release_that_cannot_be_sent_is_kept(dev, devname, monkeypatch):
    _cuda(devname)
    sess = session.of_device(dev)
    B = _bind(sess)
    P = B["MemPool"]()
    n = P.id[1]
    real = sess.conn.request

    def down(env, *a, **k):
        if env.WhichOneof("body") == "session_runtime" and env.session_runtime.op == cpb.SessionRuntime.OP_RELEASE_MEM_POOLS:
            raise ReflopError("the connection is down")
        return real(env, *a, **k)

    monkeypatch.setattr(sess.conn, "request", down)
    del P
    gc.collect()
    with pytest.raises(ReflopError, match="connection is down"):
        torch.ones(1).to(dev).cpu()
    assert n in sess.memdebug.dropped and not sess.memdebug.releasing
    monkeypatch.setattr(sess.conn, "request", real)
    torch.ones(1).to(dev).cpu()
    assert n not in sess.memdebug.pools


def test_sites_from_many_threads_stay_distinct():
    import threading

    m = M.Memory()
    m.enabled, m.context = "all", None
    out: dict = {}

    def work(k):
        for i in range(2000):
            out[(k, i)] = M._intern(m, f"{k}-{i}", ())

    ts = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(set(out.values())) == len(out)
    assert all(m.sites[s][0] == f"{k}-{i}" for (k, i), s in out.items())


def test_a_failed_batch_keeps_the_batches_after_it(dev, devname, monkeypatch):
    _cuda(devname)
    sess = session.of_device(dev)
    B = _bind(sess)
    pools = [B["MemPool"]() for _ in range(3)]
    ids = [p.id[1] for p in pools]
    real = sess.conn.request

    def down(env, *a, **k):
        if env.WhichOneof("body") == "session_runtime" and env.session_runtime.op == cpb.SessionRuntime.OP_RELEASE_MEM_POOLS:
            raise ReflopError("the connection is down")
        return real(env, *a, **k)

    monkeypatch.setattr(M, "RELEASE_MAX", 1)
    monkeypatch.setattr(sess.conn, "request", down)
    del pools
    gc.collect()
    with pytest.raises(ReflopError):
        torch.ones(1).to(dev).cpu()
    assert sorted(sess.memdebug.dropped) == sorted(ids)
    monkeypatch.setattr(sess.conn, "request", real)
    torch.ones(1).to(dev).cpu()
    assert not set(ids) & sess.memdebug.pools
