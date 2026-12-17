# SPDX-License-Identifier: Apache-2.0
"""SessionRuntime (ADR-158) is a Guest-chosen request: an RNG state from the
Guest is checked on a scratch generator before the session's generator
takes it, an oversized one is refused before any tensor is made, and the
allocator ops need the session's own CUDA device."""

from __future__ import annotations

import pytest
import torch
from helpers import call, make_session
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker.core import RNG_STATE_MAX

S = cpb.SessionRuntime


def _rt(sess, op, rng_state=b""):
    out = call(sess, cpb.Envelope(request_id=1, session_runtime=S(op=op, rng_state=rng_state)))
    assert len(out) == 1
    return out[0]


def _devices():
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@pytest.mark.parametrize("device", _devices())
def test_a_bad_rng_state_leaves_the_generator_alone(device):
    sess = make_session(device)
    before = _rt(sess, S.OP_GET_RNG_STATE).session_runtime_reply.rng_state
    assert before
    bad = bytearray(before)
    if device == "cuda":
        bad[8:16] = (5).to_bytes(8, "little")  # a Philox offset not a multiple of 4
    else:
        bad[-1:] = b""  # one byte short
    for state in (bytes(bad), b"", b"\x00" * (RNG_STATE_MAX + 1)):
        r = _rt(sess, S.OP_SET_RNG_STATE, state)
        assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_BINDING
        assert _rt(sess, S.OP_GET_RNG_STATE).session_runtime_reply.rng_state == before
    good = _rt(sess, S.OP_SET_RNG_STATE, before)
    assert good.WhichOneof("body") == "session_runtime_reply"


def test_allocator_ops_need_a_cuda_device():
    sess = make_session("cpu")
    for op in (S.OP_RESET_PEAK_MEMORY, S.OP_RESET_ACCUMULATED_MEMORY, S.OP_RESET_PEAK_HOST_MEMORY,
               S.OP_RESET_ACCUMULATED_HOST_MEMORY, S.OP_EMPTY_CACHE):
        r = _rt(sess, op)
        assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_BINDING


def _segment_holding(ptr):
    for s in torch.cuda.memory_snapshot():
        if s["address"] <= ptr < s["address"] + s["total_size"]:
            return s
    return None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_allocator_ops_act_on_the_worker_allocator():
    if torch.cuda.get_allocator_backend() != "native":
        pytest.skip("memory_snapshot needs the native caching allocator")
    sess = make_session("cuda")
    # Follow one cached block, not the process-wide cache: earlier tests leave
    # small tensors in partly used segments that empty_cache cannot release.
    # A block larger than every free hole in such a segment gets a segment
    # with nothing else in it.
    holes = [b["size"] for s in torch.cuda.memory_snapshot() if s["active_size"]
             for b in s["blocks"] if b["state"] == "inactive"]
    nbytes = max([16 << 20, *holes]) + (2 << 20)
    t = torch.empty(nbytes, device="cuda", dtype=torch.uint8)
    ptr = t.data_ptr()
    seg = _segment_holding(ptr)
    live = [b for b in seg["blocks"] if b["state"] != "inactive"]
    assert len(live) == 1 and live[0]["address"] == ptr, "precondition: no other live block in t's segment"
    del t
    assert _segment_holding(ptr) is not None
    for op in (S.OP_RESET_PEAK_MEMORY, S.OP_RESET_ACCUMULATED_MEMORY, S.OP_RESET_PEAK_HOST_MEMORY,
               S.OP_RESET_ACCUMULATED_HOST_MEMORY, S.OP_EMPTY_CACHE):
        r = _rt(sess, op)
        assert r.WhichOneof("body") == "session_runtime_reply" and not r.session_runtime_reply.rng_state
    assert torch.cuda.memory_stats()["allocated_bytes.all.freed"] == 0
    assert _segment_holding(ptr) is None


def test_an_unknown_op_is_a_protocol_error():
    from reflop_worker.wire import ProtocolError, check_frame

    env = cpb.Envelope(request_id=1, session_runtime=S(op=99))
    with pytest.raises(ProtocolError, match="unknown enum value"):
        check_frame(env)


def _ev(sess, op, **fields):
    out = call(sess, cpb.Envelope(request_id=1, session_runtime=S(op=op, **fields)))
    assert len(out) == 1
    return out[0]


@pytest.mark.parametrize("device", _devices())
def test_timing_events_are_bounded_and_scoped_to_the_session(device, monkeypatch):
    """Timing events (ADR-160) are Guest-numbered entries in a table the
    worker caps; an unknown or freed id is refused, never looked up elsewhere."""
    import reflop_worker.core as core

    monkeypatch.setattr(core, "EVENTS_MAX", 3)
    sess = make_session(device)
    assert "session_events" in sess.caps
    for wid in (1, 2, 3):
        assert _ev(sess, S.OP_RECORD_EVENT, event=wid).WhichOneof("body") == "session_runtime_reply"
    full = _ev(sess, S.OP_RECORD_EVENT, event=4)
    assert full.WhichOneof("body") == "error" and full.error.code == cpb.ERROR_RESOURCE_LIMIT
    # Re-recording a held event needs no new entry.
    assert _ev(sess, S.OP_RECORD_EVENT, event=3).WhichOneof("body") == "session_runtime_reply"
    r = _ev(sess, S.OP_EVENT_ELAPSED, event=1, end_event=3)
    assert r.WhichOneof("body") == "session_runtime_reply" and r.session_runtime_reply.elapsed_ms >= 0
    # Frees ride on the next request and come first.
    assert _ev(sess, S.OP_RECORD_EVENT, event=4, free_events=[2]).WhichOneof("body") == "session_runtime_reply"
    for bad in (dict(event=2, end_event=3), dict(event=1, end_event=9)):
        r = _ev(sess, S.OP_EVENT_ELAPSED, **bad)
        assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_BINDING
    r = _ev(sess, S.OP_RECORD_EVENT, event=0)
    assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_BINDING
    for ids in ([1, 3], [4, 77]):  # an unknown id is ignored
        assert _ev(sess, S.OP_FREE_EVENTS, free_events=ids).WhichOneof("body") == "session_runtime_reply"
    assert not sess.events
    r = _ev(sess, S.OP_FREE_EVENTS, free_events=list(range(5)))
    assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_RESOURCE_LIMIT


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_timing_events_time_the_worker_stream():
    sess = make_session("cuda")
    x = torch.randn(1024, 1024, device="cuda")
    _ev(sess, S.OP_RECORD_EVENT, event=1)
    for _ in range(50):
        x = x @ x
    _ev(sess, S.OP_RECORD_EVENT, event=2)
    r = _ev(sess, S.OP_EVENT_ELAPSED, event=1, end_event=2)
    assert r.session_runtime_reply.elapsed_ms > 0


# ADR-167: mem_get_info and sleep need the Owner's allowance, which reflopd
# passes to the worker; the memory fraction is checked before use. These
# change the process's own CUDA allocator, so each test restores it.

def _rt_fields(sess, op, **fields):
    out = call(sess, cpb.Envelope(request_id=1, session_runtime=S(op=op, **fields)))
    assert len(out) == 1
    return out[0]


@pytest.fixture
def cuda_allocator():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    yield
    torch.cuda.set_per_process_memory_fraction(1.0)
    torch.cuda.memory.caching_allocator_enable(True)


def test_owner_allowances_are_checked_by_the_worker(cuda_allocator):
    sess = make_session("cuda")
    for op in (S.OP_MEM_GET_INFO, S.OP_SLEEP):
        r = _rt_fields(sess, op, sleep_cycles=1)
        assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_PERMISSION_DENIED
    allowed = make_session("cuda", owner_allowed=["gpu-info", "sleep"])
    r = _rt_fields(allowed, S.OP_MEM_GET_INFO).session_runtime_reply
    free, total = torch.cuda.mem_get_info()
    assert r.total_bytes == total and 0 < r.free_bytes <= total
    assert _rt_fields(allowed, S.OP_SLEEP, sleep_cycles=1000).WhichOneof("body") == "session_runtime_reply"
    torch.cuda.synchronize()


def test_allocator_settings_need_a_cuda_device():
    sess = make_session("cpu", owner_allowed=["gpu-info", "sleep"])
    for op in (S.OP_MEM_GET_INFO, S.OP_SET_MEMORY_FRACTION, S.OP_SET_CACHING_ALLOCATOR, S.OP_SLEEP):
        r = _rt_fields(sess, op)
        assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_BINDING


@pytest.mark.parametrize("fraction", [float("nan"), -0.1, 1.5, float("inf")])
def test_a_bad_memory_fraction_is_refused(cuda_allocator, fraction):
    sess = make_session("cuda")
    r = _rt_fields(sess, S.OP_SET_MEMORY_FRACTION, memory_fraction=fraction)
    assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_BINDING
    assert torch.cuda.get_per_process_memory_fraction() == 1.0


def test_memory_fraction_and_caching_reach_the_allocator(cuda_allocator):
    from reflop_worker import allocator

    sess = make_session("cuda")
    r = _rt_fields(sess, S.OP_SET_MEMORY_FRACTION, memory_fraction=0.25)
    assert r.WhichOneof("body") == "session_runtime_reply"
    assert torch.cuda.get_per_process_memory_fraction() == 0.25
    # The worker's own memory decisions (graphs, checkpoints) see the limit.
    _free, total = torch.cuda.mem_get_info()
    assert allocator.free_bytes(torch.device("cuda")) <= int(total * 0.25)
    with pytest.raises(torch.OutOfMemoryError) as oom:
        torch.empty(int(total * 0.3), dtype=torch.uint8, device="cuda")
    from reflop_worker.execute import oom_message

    assert "limited its allocator to 0.25" in oom_message(oom.value)
    assert _rt_fields(sess, S.OP_SET_CACHING_ALLOCATOR, caching_enabled=False).WhichOneof("body") \
        == "session_runtime_reply"
    assert not allocator.caching_enabled()
    _rt_fields(sess, S.OP_SET_CACHING_ALLOCATOR, caching_enabled=True)
    assert allocator.caching_enabled()


def test_capture_room_counts_the_cache_it_empties(cuda_allocator):
    """A fraction filled by unused cache leaves no room unless the caller
    empties the cache first (the CUDA graph capture does)."""
    from reflop_worker import allocator

    dev = torch.device("cuda")
    _free, total = torch.cuda.mem_get_info()
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(0.25)
    x = torch.empty(int(total * 0.2), dtype=torch.uint8, device="cuda")
    del x  # stays reserved in the cache
    assert torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev) >= int(total * 0.2)
    plain, reclaim = allocator.free_bytes(dev), allocator.free_bytes(dev, reclaim=True)
    assert plain < int(total * 0.06) and reclaim >= int(total * 0.2)
    torch.cuda.empty_cache()
