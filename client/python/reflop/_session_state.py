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


def _request(sess, op: int, *, rng_state: bytes = b"", flush: bool = True, wait: bool = True,
             timeout: float | None = None, **fields):
    env = cpb.Envelope(session_runtime=S(op=op, rng_state=rng_state, **fields))
    # Sending runs the guard hook: confirm first (see _confirm_guards). A
    # caller that holds the lock already confirmed, so this returns at once.
    _confirm_guards(sess)
    with sess.lock:
        if flush:
            sess.flush()
        if not wait:
            sess._track(sess.conn.request(env), S.Op.Name(op))
            return None
        return sess.conn.call(env, timeout=timeout).session_runtime_reply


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


# ---------------------------------------------------------------- ADR-167
# The worker allocator's memory fraction and caching switch, which only the
# Guest's own worker sees, work for every Guest. Whole-GPU memory and
# telemetry ("gpu-info") and torch.cuda._sleep ("sleep") need the Owner's
# allowance for the identity (`reflopd allow`).

ALLOCATOR = "session_allocator"
OWNER_ALLOW = "owner_allow"
ALLOW = "allow:"
OWNER_ALLOW_VERSION = "0.8.10"  # the first reflopd with `reflopd allow` and these ops
SAMPLE_STALE_S = 3.0  # a pushed telemetry sample older than this: ask again (the Owner sends one a second)


def _need_allocator(sess, api: str) -> None:
    if ALLOCATOR not in sess.caps.capabilities:
        raise ReflopError(f"{api} needs reflopd {OWNER_ALLOW_VERSION} or newer on the Owner")


def _need_cuda(sess, api: str) -> None:
    if sess.gdevice.kind != gpb.DEVICE_CUDA:
        raise ReflopError(f"{api} needs a CUDA device: the reFLOP session's device has none")


def check_allowed(sess, api: str, allowance: str) -> bool:
    """Whether the handshake listed `allowance` for this identity. A reflopd
    too old to have allowances gets a version error instead (W7 policy:
    never mixed up with a refusal). False does not settle it: the Owner
    may have allowed it since, so the caller asks reFLOP (`_refusal`)."""
    caps = sess.caps.capabilities
    if ALLOW + allowance in caps:
        return True
    if OWNER_ALLOW not in caps:
        raise ReflopError(f"{api} needs reflopd {OWNER_ALLOW_VERSION} or newer on the Owner")
    return False


def _refusal(sess, api: str, allowance: str, what: str, e: ReflopError) -> ReflopError:
    """The Guest-facing error for a request reflopd or the worker refused
    for want of `allowance`; other errors pass through."""
    if getattr(e, "code", None) != cpb.ERROR_PERMISSION_DENIED:
        return e
    return _not_allowed(sess, api, allowance, what)


def _not_allowed(sess, api: str, allowance: str, what: str) -> ReflopError:
    name = _guest_name(sess)
    return ReflopError(f"{api} {what}, which the reFLOP Owner has not allowed for you. Ask the Owner to turn on "
                       f"{allowance} for you: `reflopd allow {name} {allowance}`; sessions started after that "
                       "have it")


def _need_cuda_allowed(sess, api: str, allowance: str, what: str, listed: bool) -> None:
    """The CUDA check, after check_allowed. Off a CUDA device nothing can be
    asked, so a missing allowance is the error to give."""
    if sess.gdevice.kind != gpb.DEVICE_CUDA and not listed:
        raise _not_allowed(sess, api, allowance, what)
    _need_cuda(sess, api)


def _guest_name(sess) -> str:
    from .errors import sanitize

    auth = getattr(sess.conn, "auth", None)
    name = sanitize(getattr(auth, "identity_name", "") or "", 64).split("@", 1)[0]
    return name or "<your name>"


def mem_get_info(sess, api: str) -> tuple[int, int]:
    """Free and total memory of the session's whole GPU, as cudaMemGetInfo
    reports them to the worker after the ops queued so far."""
    what = "reports the free memory of the whole GPU"
    _need_cuda_allowed(sess, api, "gpu-info", what, check_allowed(sess, api, "gpu-info"))
    try:
        r = _request(sess, S.OP_MEM_GET_INFO)
    except ReflopError as e:
        raise _refusal(sess, api, "gpu-info", what, e) from None
    return r.free_bytes, r.total_bytes


def set_memory_fraction(sess, api: str, fraction: float) -> None:
    """Limit the worker allocator to fraction of the GPU's memory, for the
    allocations after the ops queued so far. It can only lower what the
    Owner's quotas allow."""
    _need_allocator(sess, api)
    _need_cuda(sess, api)
    # Native PyTorch's check: a value the worker would refuse must not
    # become the setting that recover and resume send again.
    if not 0 <= fraction <= 1:
        raise RuntimeError(f"invalid fraction:{fraction}. Please set within [0, 1].")
    _confirm_guards(sess)
    with sess.lock:
        _request(sess, S.OP_SET_MEMORY_FRACTION, memory_fraction=fraction, wait=False)
        sess.memory_fraction = fraction


def set_caching(sess, api: str, enabled: bool) -> None:
    """Turn the worker's CUDA caching allocator on or off, for the
    allocations after the ops queued so far."""
    _need_allocator(sess, api)
    _need_cuda(sess, api)
    _confirm_guards(sess)
    with sess.lock:
        _request(sess, S.OP_SET_CACHING_ALLOCATOR, caching_enabled=bool(enabled), wait=False)
        sess.caching_enabled = bool(enabled)


def reapply(sess) -> None:
    """After a new worker took over the session (reflop.recover,
    reflop.resume): give it the allocator and tuning settings this process
    set."""
    from . import _generators, _shim_green, _shim_memory, _shim_tuning

    _generators.reapply(sess)  # first: random ops queued after the recover may name them
    _shim_tuning.reapply(sess)
    _shim_memory.reapply(sess)
    if ALLOCATOR in sess.caps.capabilities and sess.gdevice.kind == gpb.DEVICE_CUDA:
        if sess.memory_fraction != 1.0:
            _request(sess, S.OP_SET_MEMORY_FRACTION, memory_fraction=sess.memory_fraction, flush=False, wait=False)
        if not sess.caching_enabled:
            _request(sess, S.OP_SET_CACHING_ALLOCATOR, caching_enabled=False, flush=False, wait=False)
    # Last: it waits for each green context, and a lost session or an
    # interrupt there leaves every setting above applied.
    _shim_green.reapply(sess)


def sleep(sess, api: str, cycles: int) -> None:
    """Queue a kernel that spins for `cycles` GPU clock cycles after the ops
    queued so far, without waiting for it."""
    what = "keeps the Owner's GPU busy"
    listed = check_allowed(sess, api, "sleep")
    _need_cuda_allowed(sess, api, "sleep", what, listed)
    # Not listed at the handshake: wait for the answer, so a refusal is
    # raised here and a grant made since then works.
    try:
        _request(sess, S.OP_SLEEP, sleep_cycles=cycles, wait=not listed)
    except ReflopError as e:
        raise _refusal(sess, api, "sleep", what, e) from None


def gpu_sample(sess, api: str) -> cpb.GpuSample:
    """The latest whole-GPU telemetry sample. The Owner sends one about
    every second once this connection asked; the first call, or one after
    the samples stopped (a reconnect), asks with a round trip."""
    import time

    what = "reports the whole GPU"
    _need_cuda_allowed(sess, api, "gpu-info", what, check_allowed(sess, api, "gpu-info"))
    conn = sess.conn
    sample = conn.gpu_sample
    if sample is None or time.monotonic() - conn.gpu_sample_at > SAMPLE_STALE_S:
        try:
            sample = conn.call(cpb.Envelope(get_gpu_telemetry=cpb.GetGpuTelemetry())).gpu_sample
        except ReflopError as e:
            raise _refusal(sess, api, "gpu-info", what, e) from None
        conn.gpu_sample, conn.gpu_sample_at = sample, time.monotonic()
    return sample
