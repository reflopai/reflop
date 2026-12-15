# SPDX-License-Identifier: Apache-2.0
"""The allocator, RNG state and timing events of a session's worker (ADR-158, ADR-160).

One worker serves one session, so its CUDA caching allocator and its
generator are the session's own. PyTorch's allocator and RNG calls for the
reflop device change or read them here, with SessionRuntime requests that
the worker serves after the session's earlier requests.

Reading or setting the RNG state flushes the queued ops and waits for the
answer, a round trip like `.item()`: random ops the program ran before the
call come before it. Resets and emptying the cache neither flush nor wait.
The Guest cannot read the allocator's statistics (each read would be such a
round trip), so the order of a reset is not observable, and emptying the
cache only releases blocks that nothing uses.

A timing event (torch.cuda.Event(enable_timing=True)) has an id the Guest
picks per session. Recording it sends the queued ops, then asks the worker to
record a CUDA event after them, without waiting. Reading the time between two
is a round trip. Ids of events the program dropped ride along on the next
event request, so the worker frees them.
"""

from __future__ import annotations

import operator
import weakref

import torch

from ._pb import compute_pb2 as cpb
from ._pb import graph_pb2 as gpb
from .errors import ReflopError

S = cpb.SessionRuntime
CAPABILITY = "session_runtime"
EVENTS = "session_events"
RNG_STATE_MAX = 1 << 16
EVENTS_MAX = 1 << 16  # timing events a session may hold at once (the worker's limit)


def check(sess, api: str) -> None:
    """The session's Owner serves SessionRuntime."""
    if CAPABILITY not in sess.caps.capabilities:
        raise ReflopError(f"{api} needs reflopd 0.8.6 or newer on the Owner")


def check_events(sess, api: str) -> None:
    """The session's Owner keeps timing events."""
    if EVENTS not in sess.caps.capabilities:
        raise ReflopError(f"{api} needs reflopd 0.8.8 or newer on the Owner")


def _request(sess, op: int, *, rng_state: bytes = b"", flush: bool = True, wait: bool = True, **events):
    env = cpb.Envelope(session_runtime=S(op=op, rng_state=rng_state, **events))
    # Sending runs the guard hook: confirm first (see _confirm_guards). A
    # caller that holds the lock already confirmed, so this returns at once.
    _confirm_guards(sess)
    with sess.lock:
        if flush:
            sess.flush()
        if not wait:
            sess._track(sess.conn.request(env), S.Op.Name(op))
            return None
        return sess.conn.call(env).session_runtime_reply


def _has_allocator(sess) -> bool:
    return CAPABILITY in sess.caps.capabilities and sess.gdevice.kind == gpb.DEVICE_CUDA


def reset(sess, op: int) -> None:
    """Reset peak or accumulated statistics. The Guest cannot read them, so
    the reset need not wait for queued ops. Without a CUDA allocator there
    is nothing to reset."""
    if _has_allocator(sess):
        _request(sess, op, flush=False, wait=False)


def empty_cache(sess) -> None:
    """Release the worker's unused cached blocks. A CPU device has no cache."""
    if _has_allocator(sess):
        _request(sess, S.OP_EMPTY_CACHE, flush=False, wait=False)


def _confirm_guards(sess) -> None:
    """Before taking the session lock for a request: sending one, or
    flushing, confirms reflop.gcapture guards, and a failed guard runs its
    call again, whose backward takes the lock on PyTorch's autograd thread
    (see Session.flush)."""
    sess.confirm_guards()


def get_rng_state(sess, api: str) -> torch.Tensor:
    """The state of the generator the session's device uses, as PyTorch's
    get_state returns it: a CPU uint8 tensor."""
    check(sess, api)
    _confirm_guards(sess)
    with sess.lock:  # the seed recorded is the one of this state
        r = _request(sess, S.OP_GET_RNG_STATE)
        if not 0 < len(r.rng_state) <= RNG_STATE_MAX:
            raise ReflopError(f"the reFLOP Owner sent an RNG state of {len(r.rng_state)} bytes")
        sess.conn.effective_seed = r.initial_seed  # torch.cuda.initial_seed() reports it
    return torch.frombuffer(bytearray(r.rng_state), dtype=torch.uint8)


def set_rng_state(sess, api: str, state) -> None:
    if not isinstance(state, torch.Tensor) or state.dtype != torch.uint8:
        raise TypeError("RNG state must be a torch.ByteTensor")
    if state.numel() > RNG_STATE_MAX:  # before any copy
        raise RuntimeError("RNG state is wrong size")
    check(sess, api)
    raw = bytes(state.detach().cpu().contiguous().reshape(-1).tolist())
    _confirm_guards(sess)
    with sess.lock:
        sess.conn.effective_seed = _request(sess, S.OP_SET_RNG_STATE, rng_state=raw).initial_seed


def _cuda_state(sess, api: str) -> torch.Tensor:
    if sess.gdevice.kind != gpb.DEVICE_CUDA:
        raise RuntimeError("CPU Generator does not use offset")
    state = get_rng_state(sess, api)
    if state.numel() != 16:
        raise ReflopError("the reFLOP Owner's CUDA generator state has an unexpected size")
    return state


def get_offset(sess, api: str) -> int:
    """The Philox offset: bytes 8 to 16 of a CUDA generator's state."""
    return int.from_bytes(bytes(_cuda_state(sess, api)[8:].tolist()), "little")


def set_offset(sess, api: str, offset: int) -> None:
    """Rewrite the offset and keep the seed, in one critical section: no
    other thread's state change falls between the read and the write."""
    if sess.gdevice.kind != gpb.DEVICE_CUDA:
        raise RuntimeError("CPU Generator does not use offset")
    offset = operator.index(offset)
    if not 0 <= offset < 1 << 64:
        raise TypeError(f"a Philox offset is an unsigned 64-bit integer, got {offset}")
    if offset % 4:
        raise RuntimeError("offset must be a multiple of 4")
    _confirm_guards(sess)
    with sess.lock:
        state = _cuda_state(sess, api)
        raw = bytes(state[:8].tolist()) + offset.to_bytes(8, "little")
        set_rng_state(sess, api, torch.frombuffer(bytearray(raw), dtype=torch.uint8))


class TimingEvents:
    """A session's timing event ids. Dropped events' ids collect in `freed`
    from whichever thread runs the GC, without the lock; the requests below
    take them from the front only, so an append is never lost."""

    def __init__(self) -> None:
        self.next = 1
        self.sent_frees = 0
        self.freed: list[int] = []

    def take_frees(self) -> list[int]:
        n = len(self.freed)
        taken = self.freed[:n]
        del self.freed[:n]
        self.sent_frees += n
        return taken


def _events(sess) -> TimingEvents:
    table = sess.timing_events
    if table is None:
        table = sess.timing_events = TimingEvents()
    return table


def _dropped(table_ref, wid: int) -> None:
    table = table_ref()
    if table is not None:
        table.freed.append(wid)


def new_event(sess, event) -> int:
    """A new timing event id in this session, freed when `event` is dropped."""
    with sess.lock:
        table = _events(sess)
        if table.next - 1 - table.sent_frees - len(table.freed) >= EVENTS_MAX:
            raise ReflopError(f"a reFLOP session holds at most {EVENTS_MAX} timing events at once; "
                              "drop the torch.cuda.Event objects you no longer need")
        wid = table.next
        table.next += 1
    weakref.finalize(event, _dropped, weakref.ref(table), wid)
    return wid


def record_event(sess, wid: int) -> None:
    """Record timing event `wid` after the ops queued so far."""
    _confirm_guards(sess)
    with sess.lock:
        sess.flush()
        # Taken after the flush: a flush that raises an earlier error leaves them queued.
        _request(sess, S.OP_RECORD_EVENT, event=wid, free_events=_events(sess).take_frees(), flush=False,
                 wait=False)


def elapsed(sess, start: int, end: int) -> float:
    """Milliseconds from timing event `start` to `end`, measured by the worker."""
    _confirm_guards(sess)
    with sess.lock:
        r = _request(sess, S.OP_EVENT_ELAPSED, event=start, end_event=end, flush=False,
                     free_events=_events(sess).take_frees())
    return r.elapsed_ms
