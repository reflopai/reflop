# SPDX-License-Identifier: Apache-2.0
"""The allocator history, snapshots and memory pools of a session's worker
(ADR-169) are Guest-chosen requests: a snapshot holds no real address, no
worker stack and no whole-GPU free memory unless the Owner allowed gpu-info;
sites and pools are checked before anything runs; pools and history are
bounded; a CPU worker refuses them."""

from __future__ import annotations

import json

import pytest
import torch
from helpers import INTS, NONE, B, F, call, graph, make_session, meta, register, tensor_binding, tin, tnode
from reflop_worker import allocator, memdebug
from reflop_worker._pb import compute_pb2 as cpb

S = cpb.SessionRuntime
H = cpb.MemoryHistory
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(autouse=True)
def history_off():
    yield
    if torch.cuda.is_available():
        torch.cuda.memory._record_memory_history(None)
        torch._C._cuda_setMemoryMetadata("")


def _rt(sess, **kw):
    out = call(sess, cpb.Envelope(request_id=1, session_runtime=S(**kw)))
    assert len(out) == 1
    return out[0]


def _ok(sess, **kw):
    r = _rt(sess, **kw)
    assert r.WhichOneof("body") == "session_runtime_reply", r.error
    return r.session_runtime_reply


def _graph(sess, n=256):
    g = graph(sess, [(torch.float32, (n, n))],
              [("aten.mul.Scalar", [tin(0), F(2.0)]), ("aten.add.Scalar", [tnode(0), F(1.0), F(1.0)])],
              [(torch.float32, (n, n))])
    return register(sess, g).graph_registered.graph_hash


def _execute(sess, h, handle, sites=(), pools=(), n=256, nonce=None):
    ex = cpb.Execute(graph_hash=h)
    ex.bindings.append(tensor_binding(torch.ones(n, n)))
    ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_STORE, handle=handle))
    if sites or pools:
        # The tags ride ahead of the execute (OP_TAG_NEXT_EXECUTE), with its nonce.
        r = _rt(sess, op=S.OP_TAG_NEXT_EXECUTE, tags=cpb.Tags(sites=sites, pools=pools, nonce=77))
        if r.WhichOneof("body") == "error":
            return r
        ex.tag_nonce = 77 if nonce is None else nonce
    return call(sess, cpb.Envelope(request_id=2, execute=ex))[0]


def _record(sess, record=H.RECORD_ALL, **kw):
    _ok(sess, op=S.OP_RECORD_MEMORY_HISTORY, memory_history=H(record=record, max_entries=kw.pop("max_entries", 10**6),
                                                               **kw))


def test_a_cpu_worker_refuses_memory_ops_and_pools():
    sess = make_session("cpu")
    for kw in ({"op": S.OP_RECORD_MEMORY_HISTORY}, {"op": S.OP_MEMORY_SNAPSHOT}, {"op": S.OP_ANNOTATE_MEMORY},
               {"op": S.OP_CREATE_MEM_POOL, "mem_pool": cpb.MemPoolSpec(id=1)}):
        r = _rt(sess, **kw)
        assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_BINDING, kw
    _ok(sess, op=S.OP_RELEASE_MEM_POOLS, released_pools=[1])  # nothing to release
    h = _graph(sess, 4)
    e = _execute(sess, h, b"\x01" * 16, pools=[0, 3], n=4)
    assert e.WhichOneof("body") == "error" and e.error.code == cpb.ERROR_BINDING
    e = _execute(sess, h, b"\x02" * 16, sites=[5, 6], n=4)  # sites mean nothing without an allocator
    assert e.WhichOneof("body") == "execute_result"


@cuda
def test_tags_are_checked_before_anything_runs():
    sess = make_session("cuda")
    h = _graph(sess)
    for sites, pools in (([1], ()), ((), [0, 0, 0]), ((), [0, 9])):
        e = _execute(sess, h, b"\x03" * 16, sites=sites, pools=pools)
        assert e.WhichOneof("body") == "error" and e.error.code == cpb.ERROR_BINDING, (sites, pools)
        assert b"\x03" * 16 not in sess.handles.t
    r = _rt(sess, op=S.OP_FREE_TAGGED, free_handles=[b"\x04" * 16], tags=cpb.Tags(sites=[1, 2]))
    assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_BINDING
    # Tags name their execute by nonce: another execute (reflopd still holds
    # the tagged one, or refused it) runs untagged and leaves them waiting.
    _ok(sess, op=S.OP_CREATE_MEM_POOL, mem_pool=cpb.MemPoolSpec(id=8))
    e = _execute(sess, h, b"\x13" * 16, pools=[8, 8], nonce=0)
    assert e.WhichOneof("body") == "execute_result"
    assert sess.memory.held_free_bytes() == 0  # nothing went to pool 8
    assert list(sess._exec_tags) == [77]
    ex = cpb.Execute(graph_hash=h, tag_nonce=77)
    ex.bindings.append(tensor_binding(torch.ones(256, 256)))
    ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_STORE, handle=b"\x14" * 16))
    assert call(sess, cpb.Envelope(request_id=2, execute=ex))[0].WhichOneof("body") == "execute_result"
    assert not sess._exec_tags and "execute" not in vars(sess)  # used, and the plain path is back
    ptr = sess.handles.t[b"\x14" * 16].untyped_storage().data_ptr()
    p8 = tuple(sess.memory.pools[8].id)
    assert any(s["address"] <= ptr < s["address"] + s["total_size"] for s in memdebug._raw_snapshot(False)["segments"]
               if tuple(s["segment_pool_id"]) == p8)


@cuda
def test_a_snapshot_shows_no_real_address_stack_or_stream_pointer():
    sess = make_session("cuda")
    _record(sess)
    h = _graph(sess)
    assert _execute(sess, h, b"\x05" * 16, sites=[11, 12]).WhichOneof("body") == "execute_result"
    real = torch._C._cuda_memorySnapshot(None)
    addresses = {s["address"] for s in real["segments"]} | {b["address"] for s in real["segments"]
                                                             for b in s["blocks"]}
    addresses |= {e["addr"] for t in real["device_traces"] for e in t if "addr" in e}
    streams = {s["stream"] for s in real["segments"]} - {0}
    snap = _ok(sess, op=S.OP_MEMORY_SNAPSHOT, snapshot_traces=True).memory_snapshot
    shown = {s.address for s in snap.segments} | {b.address for s in snap.segments for b in s.blocks}
    shown |= {t.addr for t in snap.traces if t.HasField("addr")}
    assert shown and not shown & addresses
    assert not {s.stream for s in snap.segments} & streams
    # The only text fields: no path or file name in any of them.
    texts = [t.internal_metadata for t in snap.traces] + list(json.loads(snap.allocator_settings).keys())
    assert not any("/" in x or ".py" in x for x in texts)
    assert set(json.loads(snap.allocator_settings)) <= set(memdebug._SETTINGS)
    # The handle's block carries the site of the node that made it; the
    # trace entries carry the sites the execute named.
    t = sess.handles.t[b"\x05" * 16]
    block = [b for s in snap.segments for b in s.blocks
             if b.address == (t.untyped_storage().data_ptr() - sess.memory.offset) % (1 << 64)]
    assert len(block) == 1 and block[0].site == 12
    assert {t.site for t in snap.traces if t.action == cpb.MEMORY_ALLOC} >= {12}
    assert torch._C._cuda_getMemoryMetadata() == ""  # the worker's thread is left untagged


@cuda
def test_device_free_needs_gpu_info():
    for allowed in ((), ("gpu-info",)):
        sess = make_session("cuda", owner_allowed=allowed)
        _record(sess)
        torch.cuda.empty_cache()  # in-process: earlier tests' cached blocks would serve the allocation
        # A 16 MiB budget on any GPU, under the 64 MiB the clone needs.
        _ok(sess, op=S.OP_SET_MEMORY_FRACTION, memory_fraction=(16 << 20) / torch.cuda.get_device_properties(0).total_memory)
        big = graph(sess, [(torch.float32, (1, 1))],
                    [("aten.expand.default", [tin(0), INTS(4096, 4096), B(False)]), ("aten.clone.default", [tnode(0), NONE])],
                    [(torch.float32, (4096, 4096))])
        try:
            e = _execute(sess, register(sess, big).graph_registered.graph_hash, b"\x06" * 16, n=1)
        finally:
            torch.cuda.set_per_process_memory_fraction(1.0)
        assert e.WhichOneof("body") == "error" and e.error.code == cpb.ERROR_OUT_OF_MEMORY, e
        assert e.error.HasField("oom") and e.error.oom.size > 0 and e.error.oom.device_total > 0
        snap = _ok(sess, op=S.OP_MEMORY_SNAPSHOT, snapshot_traces=True).memory_snapshot
        ooms = [t for t in snap.traces if t.action == cpb.MEMORY_OOM]
        assert ooms and all(t.HasField("device_free") and not t.HasField("addr") for t in ooms)
        if allowed:
            assert e.error.oom.device_free > 0 and all(t.device_free > 0 for t in ooms)
        else:
            assert e.error.oom.device_free == 0 and all(t.device_free == 0 for t in ooms)
    # A refusal before anything is allocated carries no allocator OOM.
    sess = make_session("cuda")
    r = _rt(sess, op=S.OP_SET_MEMORY_FRACTION, memory_fraction=2.0)
    assert not r.error.HasField("oom")


@cuda
def test_history_is_bounded_and_never_records_worker_stacks(monkeypatch):
    sess = make_session("cuda")
    monkeypatch.setattr(memdebug, "HISTORY_MAX_ENTRIES", 5)
    _record(sess, max_entries=10**18)
    h = _graph(sess)
    for i in range(4):
        _execute(sess, h, bytes([7 + i]) * 16)
    raw = torch._C._cuda_memorySnapshot(None)
    assert len(raw["device_traces"][0]) <= 5
    assert all(not e.get("frames") for e in raw["device_traces"][0])
    assert all(not b["frames"] for s in raw["segments"] for b in s["blocks"])
    snap = _ok(sess, op=S.OP_MEMORY_SNAPSHOT, snapshot_traces=True).memory_snapshot
    assert len(snap.traces) <= 5
    r = _rt(sess, op=S.OP_RECORD_MEMORY_HISTORY, memory_history=H(record=H.RECORD_ALL, skip_actions=[99]))
    assert r.WhichOneof("body") == "error"


@cuda
def test_a_snapshot_must_fit_one_frame():
    sess = make_session("cuda")
    h = _graph(sess)
    _execute(sess, h, b"\x0b" * 16)
    # Without history and traces the reply is the same each time.
    size = _rt(sess, op=S.OP_MEMORY_SNAPSHOT).ByteSize()
    reserve = 64 << 10
    sess.limits.max_frame_bytes = reserve + size + 64
    assert _rt(sess, op=S.OP_MEMORY_SNAPSHOT).WhichOneof("body") == "session_runtime_reply"
    sess.limits.max_frame_bytes = reserve + size - 64
    r = _rt(sess, op=S.OP_MEMORY_SNAPSHOT)
    assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_RESOURCE_LIMIT


@cuda
def test_pools_are_the_sessions_own_and_bounded(monkeypatch):
    sess = make_session("cuda")
    _ok(sess, op=S.OP_CREATE_MEM_POOL, mem_pool=cpb.MemPoolSpec(id=4))
    for spec in (cpb.MemPoolSpec(id=4), cpb.MemPoolSpec(id=0)):
        r = _rt(sess, op=S.OP_CREATE_MEM_POOL, mem_pool=spec)
        assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_BINDING, spec
    h = _graph(sess)
    assert _execute(sess, h, b"\x0c" * 16, pools=[0, 4]).WhichOneof("body") == "execute_result"
    ptr = sess.handles.t[b"\x0c" * 16].untyped_storage().data_ptr()
    p = sess.memory.pools[4]
    segs = [s for s in memdebug._raw_snapshot(False)["segments"] if tuple(s["segment_pool_id"]) == tuple(p.id)]
    assert any(s["address"] <= ptr < s["address"] + s["total_size"] for s in segs)
    assert torch._C._cuda_getMemoryMetadata() == ""
    snap = _ok(sess, op=S.OP_MEMORY_SNAPSHOT, snapshot_pool=4).memory_snapshot
    assert snap.segments and {s.pool for s in snap.segments} == {4} and not snap.traces
    # The pool's cache counts as held: other allocations cannot use it.
    call(sess, cpb.Envelope(request_id=3, free=cpb.Free(handles=[b"\x0c" * 16])))
    assert sess.memory.held_free_bytes() >= 256 * 256 * 4
    assert allocator.held_by_pools() == sess.memory.held_free_bytes()
    _ok(sess, op=S.OP_RELEASE_MEM_POOLS, released_pools=[4])
    assert not sess.memory.pools and sess.memory.held_free_bytes() == 0
    e = _execute(sess, h, b"\x0d" * 16, pools=[0, 4])
    assert e.WhichOneof("body") == "error" and e.error.code == cpb.ERROR_BINDING
    monkeypatch.setattr(memdebug, "POOLS_MAX", 2)
    for i in (1, 2):
        _ok(sess, op=S.OP_CREATE_MEM_POOL, mem_pool=cpb.MemPoolSpec(id=i))
    r = _rt(sess, op=S.OP_CREATE_MEM_POOL, mem_pool=cpb.MemPoolSpec(id=3))
    assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_RESOURCE_LIMIT


@cuda
def test_an_upload_takes_its_site_and_pool():
    sess = make_session("cuda")
    _record(sess)
    _ok(sess, op=S.OP_CREATE_MEM_POOL, mem_pool=cpb.MemPoolSpec(id=2))
    data = torch.ones(1 << 18).numpy().tobytes()
    m = meta(torch.float32, (1 << 18,))
    u = cpb.UploadTensor(handle=b"\x0e" * 16, offset=0, data=data, final=True)
    u.meta.CopyFrom(m)
    _ok(sess, op=S.OP_TAG_NEXT_UPLOAD, tags=cpb.Tags(sites=[33], pools=[2], handle=b"\x0e" * 16))
    r = call(sess, cpb.Envelope(request_id=4, upload_tensor=u))[0]
    assert r.WhichOneof("body") == "uploaded", r
    assert sess.memory.handle_sites[b"\x0e" * 16][0] == 33
    snap = _ok(sess, op=S.OP_MEMORY_SNAPSHOT, snapshot_traces=True).memory_snapshot
    assert any(t.site == 33 and t.pool == 2 for t in snap.traces if t.action == cpb.MEMORY_ALLOC)
    assert "upload" not in vars(sess)  # the next upload is untagged again
    r = _rt(sess, op=S.OP_TAG_NEXT_UPLOAD, tags=cpb.Tags(pools=[9]))
    assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_BINDING
    # A free with sites names the dropping call.
    _ok(sess, op=S.OP_FREE_TAGGED, free_handles=[b"\x0e" * 16], tags=cpb.Tags(sites=[55]))
    assert b"\x0e" * 16 not in sess.handles.t
    snap = _ok(sess, op=S.OP_MEMORY_SNAPSHOT, snapshot_traces=True).memory_snapshot
    assert any(t.site == 55 for t in snap.traces if t.action == cpb.MEMORY_FREE_REQUESTED)
    u2 = cpb.UploadTensor(handle=b"\x10" * 16, offset=0, data=data, final=True)
    u2.meta.CopyFrom(m)
    assert call(sess, cpb.Envelope(request_id=6, upload_tensor=u2))[0].WhichOneof("body") == "uploaded"
    # An annotation names the handle's allocation.
    _ok(sess, op=S.OP_ANNOTATE_MEMORY, annotate_handle=b"\x10" * 16, annotate_site=44)
    snap = _ok(sess, op=S.OP_MEMORY_SNAPSHOT, snapshot_traces=True).memory_snapshot
    assert any(t.action == cpb.MEMORY_ANNOTATE and t.site == 44 for t in snap.traces)
    r = _rt(sess, op=S.OP_ANNOTATE_MEMORY, annotate_handle=b"\x10" * 16, annotate_site=0)
    assert r.WhichOneof("body") == "error"


@cuda
def test_a_rebound_handle_drops_its_old_site():
    sess = make_session("cuda")
    _record(sess)
    h = _graph(sess)
    _execute(sess, h, b"\x15" * 16, sites=[21, 22])
    ex = cpb.Execute(graph_hash=h)
    ex.bindings.append(tensor_binding(torch.ones(256, 256)))
    ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_REBIND, handle=b"\x15" * 16))
    keep = sess.handles.t[b"\x15" * 16]  # the old storage stays allocated elsewhere
    assert call(sess, cpb.Envelope(request_id=2, execute=ex))[0].WhichOneof("body") == "execute_result"
    snap = _ok(sess, op=S.OP_MEMORY_SNAPSHOT).memory_snapshot
    now = (sess.handles.t[b"\x15" * 16].untyped_storage().data_ptr() - sess.memory.offset) % (1 << 64)
    assert [b.site for s in snap.segments for b in s.blocks if b.address == now] == [0]
    del keep


@cuda
def test_an_oom_record_goes_only_with_its_own_error():
    sess = make_session("cuda")
    memdebug._last_oom[0] = (1, 2, 3)  # left by an OOM some other path caught
    big = graph(sess, [(torch.float32, (1, 1))],
                [("aten.expand.default", [tin(0), INTS(1 << 20, 1 << 20), B(False)]),
                 ("aten.clone.default", [tnode(0), NONE])], [(torch.float32, (1 << 20, 1 << 20))])
    r = register(sess, big)  # refused by V5 before anything is allocated
    assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_OUT_OF_MEMORY
    assert not r.error.HasField("oom")
    memdebug._last_oom[0] = None


@cuda
def test_an_aborted_upload_keeps_another_uploads_tag():
    sess = make_session("cuda")
    _ok(sess, op=S.OP_CREATE_MEM_POOL, mem_pool=cpb.MemPoolSpec(id=3))
    _ok(sess, op=S.OP_TAG_NEXT_UPLOAD, tags=cpb.Tags(pools=[3], handle=b"\x16" * 16))
    data = torch.ones(1 << 18).numpy().tobytes()
    u = cpb.UploadTensor(handle=b"\x16" * 16, offset=0, data=data[: len(data) // 2], final=False)
    u.meta.CopyFrom(meta(torch.float32, (1 << 18,)))
    assert not call(sess, cpb.Envelope(request_id=40, upload_tensor=u))
    sess.abort_uploads([39])  # a stale abort of another request
    rest = cpb.UploadTensor(handle=b"\x16" * 16, offset=len(data) // 2, data=data[len(data) // 2:], final=True)
    assert call(sess, cpb.Envelope(request_id=40, upload_tensor=rest))[0].WhichOneof("body") == "uploaded"
    p = sess.memory.pools[3]
    ptr = sess.handles.t[b"\x16" * 16].untyped_storage().data_ptr()
    segs = [s for s in torch.cuda.memory_snapshot() if tuple(s["segment_pool_id"]) == tuple(p.id)]
    assert any(s["address"] <= ptr < s["address"] + s["total_size"] for s in segs)
    assert "upload" not in vars(sess)


@cuda
def test_snapshots_pass_the_allocator_only_immortal_ints(monkeypatch):
    """PyTorch 2.14's snapshot binding drops a reference to each item of its
    tuple; the cu126 runtime pins 2.14.1, so the worker never passes a pool id."""
    sess = make_session("cuda")
    for i in range(1, 4):
        _ok(sess, op=S.OP_CREATE_MEM_POOL, mem_pool=cpb.MemPoolSpec(id=i))
    seen = []
    real = torch._C._cuda_memorySnapshot
    monkeypatch.setattr(torch._C, "_cuda_memorySnapshot", lambda arg: (seen.append(arg), real(arg))[1])
    _ok(sess, op=S.OP_MEMORY_SNAPSHOT, snapshot_pool=2)
    _ok(sess, op=S.OP_MEMORY_SNAPSHOT, snapshot_traces=True)
    sess.memory.held_free_bytes()
    assert seen and all(a in ((0, 0, False), (0, 0, True)) for a in seen)


@cuda
def test_a_reused_segment_address_takes_the_new_segments_site(monkeypatch):
    """A segment freed and allocated again at the same address shows the
    second allocation's site (0 when untagged), not the first's."""
    sess = make_session("cuda")
    seg = {"address": 1 << 46, "total_size": 2 << 20, "allocated_size": 0, "active_size": 0, "requested_size": 0,
           "stream": 0, "segment_type": "large", "segment_pool_id": (0, 0), "is_expandable": False, "frames": [],
           "blocks": [{"address": 1 << 46, "size": 2 << 20, "requested_size": 0, "state": "inactive", "frames": []}]}
    trace = [{"action": "segment_alloc", "addr": 1 << 46, "size": 2 << 20, "stream": 0, "time_us": 1,
              "user_metadata": "7", "pool_id": (0, 0)},
             {"action": "segment_free", "addr": 1 << 46, "size": 2 << 20, "stream": 0, "time_us": 2,
              "user_metadata": "", "pool_id": (0, 0)},
             {"action": "segment_alloc", "addr": 1 << 46, "size": 2 << 20, "stream": 0, "time_us": 3,
              "user_metadata": "", "pool_id": (0, 0)}]
    monkeypatch.setattr(memdebug, "_raw_snapshot", lambda traces: {"segments": [seg], "device_traces": [trace]})
    snap = _ok(sess, op=S.OP_MEMORY_SNAPSHOT, snapshot_traces=True).memory_snapshot
    assert [s.site for s in snap.segments] == [0]
    assert [t.site for t in snap.traces] == [7, 0, 0]


@cuda
def test_upload_tags_wait_for_their_handle(monkeypatch):
    from reflop_worker import core

    sess = make_session("cuda")
    _ok(sess, op=S.OP_CREATE_MEM_POOL, mem_pool=cpb.MemPoolSpec(id=5))
    _ok(sess, op=S.OP_TAG_NEXT_UPLOAD, tags=cpb.Tags(pools=[5], handle=b"\x17" * 16))  # its upload comes later
    u = cpb.UploadTensor(handle=b"\x18" * 16, offset=0, data=torch.ones(1 << 18).numpy().tobytes(), final=True)
    u.meta.CopyFrom(meta(torch.float32, (1 << 18,)))
    assert call(sess, cpb.Envelope(request_id=7, upload_tensor=u))[0].WhichOneof("body") == "uploaded"
    assert not [s for s in memdebug._raw_snapshot(False)["segments"]
                if tuple(s["segment_pool_id"]) == tuple(sess.memory.pools[5].id)]  # another handle: untagged
    assert list(sess._upload_tags) == [b"\x17" * 16]
    monkeypatch.setattr(core, "TAGS_PENDING", 2)
    for i in range(3):
        _ok(sess, op=S.OP_TAG_NEXT_UPLOAD, tags=cpb.Tags(pools=[5], handle=bytes([0x20 + i]) * 16))
    assert len(sess._upload_tags) == 2 and b"\x17" * 16 not in sess._upload_tags  # bounded, oldest out
    r = _rt(sess, op=S.OP_TAG_NEXT_EXECUTE, tags=cpb.Tags(pools=[5]))
    assert r.WhichOneof("body") == "error"  # execute tags need their nonce


@cuda
def test_pool_tags_stop_buffer_reuse_across_pools():
    """With pools, no node reuses another's buffer: an in-place reuse would
    leave the output in the other pool's memory."""
    from reflop_worker import execute

    assert memdebug._FULL == execute.FULL
    sess = make_session("cuda")
    for i in (1, 2):
        _ok(sess, op=S.OP_CREATE_MEM_POOL, mem_pool=cpb.MemPoolSpec(id=i))
    h = _graph(sess)  # mul (pool 1) -> add (pool 2): add could reuse mul's buffer
    assert _execute(sess, h, b"\x19" * 16, pools=[1, 2]).WhichOneof("body") == "execute_result"
    ptr = sess.handles.t[b"\x19" * 16].untyped_storage().data_ptr()
    p2 = tuple(sess.memory.pools[2].id)
    segs = [s for s in memdebug._raw_snapshot(False)["segments"] if tuple(s["segment_pool_id"]) == p2]
    assert any(s["address"] <= ptr < s["address"] + s["total_size"] for s in segs)


@cuda
def test_a_lazy_output_resolves_in_its_pool():
    sess = make_session("cuda")
    _ok(sess, op=S.OP_CREATE_MEM_POOL, mem_pool=cpb.MemPoolSpec(id=6))
    g = graph(sess, [(torch.complex64, (64, 64))], [("aten._conj.default", [tin(0)])], [(torch.complex64, (64, 64))])
    h = register(sess, g).graph_registered.graph_hash
    ex = cpb.Execute(graph_hash=h, tag_nonce=9)
    ex.bindings.append(tensor_binding(torch.ones(64, 64, dtype=torch.complex64)))
    ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_STORE, handle=b"\x1a" * 16))
    _ok(sess, op=S.OP_TAG_NEXT_EXECUTE, tags=cpb.Tags(pools=[6], nonce=9))
    assert call(sess, cpb.Envelope(request_id=2, execute=ex))[0].WhichOneof("body") == "execute_result"
    t = sess.handles.t[b"\x1a" * 16]
    assert not t.is_conj()
    p = tuple(sess.memory.pools[6].id)
    segs = [s for s in memdebug._raw_snapshot(False)["segments"] if tuple(s["segment_pool_id"]) == p]
    ptr = t.untyped_storage().data_ptr()
    assert any(s["address"] <= ptr < s["address"] + s["total_size"] for s in segs)


@cuda
def test_a_use_on_oom_pools_cache_is_not_held():
    sess = make_session("cuda")
    _ok(sess, op=S.OP_CREATE_MEM_POOL, mem_pool=cpb.MemPoolSpec(id=1, use_on_oom=True))
    h = _graph(sess)
    _execute(sess, h, b"\x1b" * 16, pools=[1, 1])
    call(sess, cpb.Envelope(request_id=3, free=cpb.Free(handles=[b"\x1b" * 16])))
    assert sess.memory.held_free_bytes() == 0


@cuda
def test_waiting_execute_tags_are_bounded_by_entries(monkeypatch):
    from reflop_worker import core

    sess = make_session("cuda")
    monkeypatch.setattr(core, "TAG_ENTRIES_PENDING", 10)
    for n in range(1, 5):
        _ok(sess, op=S.OP_TAG_NEXT_EXECUTE, tags=cpb.Tags(sites=[1, 2, 3, 4], nonce=n))
    assert list(sess._exec_tags) == [3, 4] and sess._tag_entries == 8  # the oldest went first
