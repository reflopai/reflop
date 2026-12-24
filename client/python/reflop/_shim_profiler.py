# SPDX-License-Identifier: Apache-2.0
"""torch.profiler with CUDA activity under reflop run (ADR-173).

The Guest's PyTorch profiles its own CPU activity, as it does natively; the
CUDA activity is the session's worker's. While a profile records, the worker
records its own kernels with PyTorch's profiler (OP_PROFILE_START); when it
stops, the worker sends their names, times and streams (OP_PROFILE_STOP),
and they join the profile's events as CUDA events: key_averages() shows
their CUDA time, and export_chrome_trace() writes them on a "reFLOP GPU 0"
track. Their times are placed on the Guest's clock at the worker's start:
the midpoint of the start request, after the time the worker waited for
earlier GPU work, so they are as exact as half a round trip.

A profile with default activities records the worker's kernels when the
session is already open on an Owner that can (it asks for no CUDA by name,
and must not fail where it did not before); naming CUDA asks for them.

torch.cuda.profiler.start(), stop() and profile() control an external CUDA
profiler (Nsight) attached to the process; with none attached they do
nothing, and on the Guest none can see the Owner's GPU: they do nothing.
"""

from __future__ import annotations

import contextlib
import json
import sys
import threading
import time
import warnings
from functools import wraps

import torch

from . import _session_state as state
from ._pb import compute_pb2 as cpb
from .errors import ReflopError, sanitize

S = cpb.SessionRuntime
CAPABILITY = "session_profiler"
VERSION = state.OWNER_ALLOW_VERSION
KERNELS_MAX = 200_000  # kernels one stop returns (the worker's limit; about 2 KB each here)
_ID_BASE = 1 << 48  # FunctionEvent ids of worker kernels, above the Guest's own
_ids = iter(range(_ID_BASE, 1 << 62))
_ids_lock = threading.Lock()
# Guest entries of a Chrome trace, left out when only CUDA was asked for.
_GUEST_CATS = {"cpu_op", "user_annotation", "python_function", "cpu_instant_event", "Trace"}


class _Remote:
    """The worker's side of one profile cycle."""

    def __init__(self, sess, cpu: bool = True) -> None:
        self.sess = sess
        self.trace_ns = 0  # the Guest's trace start (perf_counter_ns)
        self.worker_ns = 0  # the worker's start, on the Guest's clock
        self.kernels: list = []
        self.dropped = 0
        self.on = False
        self.cpu = cpu  # the program asked for CPU activity too (else the Guest's own events are dropped)

    def start(self) -> None:
        self.trace_ns = time.perf_counter_ns()
        sess = self.sess
        state._confirm_guards(sess)
        # The work sent so far runs first, outside the timed request: else the
        # worker would reach the start only after it, and the kernels' times
        # would be placed early by that much.
        sess.synchronize()
        t0 = time.perf_counter_ns()
        try:
            r = state._request(sess, S.OP_PROFILE_START, flush=False, wait=True)
        except BaseException:
            self.abandon()
            raise
        t1 = time.perf_counter_ns()
        # The worker started after waiting for earlier GPU work and starting
        # its profiler: half of the rest of the round trip after t0, plus that.
        self.worker_ns = (t0 + t1 + r.profile_wait_ns) // 2
        self.on = True

    def abandon(self) -> None:
        """A start that failed or was interrupted on the Guest: the worker may
        have started all the same, and would refuse every later start."""
        try:
            state._request(self.sess, S.OP_PROFILE_STOP, flush=False, wait=False)
        except Exception:  # noqa: BLE001, S110 - the start's error is the one to raise
            pass

    def stop(self) -> None:
        if not self.on:
            return
        self.on = False
        try:
            state._confirm_guards(self.sess)  # before the lock, as _request does (ADR-124)
            with self.sess.lock:
                self.sess.flush()  # the queued ops go first, and an earlier error raises here
        except BaseException:
            self.abandon()  # the worker's profiler would otherwise keep recording
            raise
        r = state._request(self.sess, S.OP_PROFILE_STOP, flush=False, wait=True)
        if len(r.kernels) > KERNELS_MAX:
            raise ReflopError(f"the server sent {len(r.kernels)} kernels for one profile cycle, more than a worker "
                              "records")
        self.kernels = [(sanitize(k.name, 1024), k.start_ns, k.duration_ns, k.stream) for k in r.kernels]
        self.dropped = r.kernels_dropped
        if self.dropped:
            warnings.warn(f"reFLOP: the Owner's worker recorded {self.dropped} more kernels than one profile cycle "
                          "returns; their CUDA time is missing. Record fewer steps per cycle (the schedule's "
                          "active steps).", RuntimeWarning, stacklevel=3)

    def offset_us(self) -> float:
        return (self.worker_ns - self.trace_ns) / 1000

    def merge(self, events) -> None:
        """Add the kernels to a cycle's EventList as CUDA events."""
        from torch.autograd import DeviceType
        from torch.autograd.profiler_util import FunctionEvent

        if events is None or getattr(events, "_reflop_merged", False):
            return
        off = self.offset_us()
        if not self.cpu:
            # Only CUDA activity was asked for: the Guest profiled its CPU
            # only because PyTorch needs one activity.
            events[:] = [e for e in events if e.device_type != DeviceType.CPU]
        for e in events:
            e.use_device = "cuda"  # the tables take the device from the first event
        for name, start, dur, stream in self.kernels:
            with _ids_lock:
                eid = next(_ids)
            s = off + start / 1000
            events.append(FunctionEvent(id=eid, name=name, thread=stream, start_us=s, end_us=s + dur / 1000, stack=[],
                                        input_shapes=[], use_device="cuda", device_type=DeviceType.CUDA,
                                        device_index=0, is_legacy=False))
        events._use_device = "cuda"
        events._reflop_merged = True

    def chrome_events(self, base_us: float) -> list:
        off = self.offset_us()
        return [{"ph": "X", "cat": "kernel", "name": name, "pid": "reFLOP GPU 0", "tid": f"stream {stream}",
                 "ts": base_us + off + start / 1000, "dur": dur / 1000} for name, start, dur, stream in self.kernels]


def _refuse_cuda_toggle(cls) -> None:
    """cls.toggle_collection_dynamic refuses CUDA activity while the worker
    records: it records from the start to the stop of a cycle and cannot
    pause, so its kernels would include a paused interval."""
    toggle = getattr(cls, "toggle_collection_dynamic", None)
    if toggle is None:
        return

    @wraps(toggle)
    def toggle_collection(self, enable, activities):
        activities = list(activities)  # an iterator would be used up by the check
        remote = self.__dict__.get("_reflop")
        if remote is not None and remote.on and _has_cuda(activities):
            raise ReflopError("toggle_collection_dynamic for CUDA activity is not supported under reflop run: the "
                              "Owner's worker records the whole cycle. Use a schedule (wait/active steps) instead")
        return toggle(self, enable, activities)

    cls.toggle_collection_dynamic = toggle_collection


def _lost(e: BaseException) -> None:
    """Say that a profile's kernels are lost while the block's own error is
    raised: never raises, also where warnings are errors."""
    msg = f"reFLOP: the Owner's kernels of this profile are lost: {e}"
    try:
        warnings.warn(msg, RuntimeWarning, stacklevel=3)
    except Exception:  # noqa: BLE001 - a warning filter set to "error"
        try:
            sys.stderr.write(msg + "\n")
        except Exception:  # noqa: BLE001, S110 - nowhere to say it: the block's error still wins
            pass


def _has_cuda(activities) -> bool:
    cuda = torch.profiler.ProfilerActivity.CUDA
    def named(a):
        if isinstance(a, dict):  # {CUDA: [...]}: an empty type list records no CUDA activity
            if cuda not in a:
                return False
            types = getattr(a[cuda], "activity_types", a[cuda])  # also a ProfilerActivityConfig
            return not (isinstance(types, (list, tuple)) and not types)
        return cuda in a if isinstance(a, (set, list, tuple)) else a == cuda

    return any(named(a) for a in activities)


def _without_cuda(activities) -> list:
    """The activities but CUDA, also from the dict form ({CUDA: [...]})."""
    cuda = torch.profiler.ProfilerActivity.CUDA
    kept = []
    for a in activities:
        if isinstance(a, dict):
            a = {k: v for k, v in a.items() if k != cuda}
            if a:
                kept.append(a)
        elif a != cuda:
            kept.append(a)
    return kept


def _remote_for(target_session, open_session, explicit: bool):
    """The session whose worker a profile records, or None. Named CUDA
    activity opens the session and needs the capability; default
    activities use an open session that has it, and otherwise profile the
    Guest's CPU as before."""
    if explicit:
        sess = target_session()
        if CAPABILITY not in sess.caps.capabilities:
            raise ReflopError(f"torch.profiler with CUDA activity needs reflopd {VERSION} or newer on the Owner")
        if _in_process_cuda(sess):
            # PyTorch records one profile per process: a second one crashes it (GH#422).
            raise ReflopError("torch.profiler with CUDA activity needs a reflopd Owner: an in-process CUDA session "
                              "shares this process's profiler")
        return sess
    sess = open_session()
    if sess is None or CAPABILITY not in sess.caps.capabilities or _in_process_cuda(sess):
        return None
    return sess


def _in_process_cuda(sess) -> bool:
    return getattr(sess.conn, "_on_cuda", False)  # LocalConnection


def install(target_session, open_session=None) -> None:
    """Replace the profiler entry points that touch CUDA."""
    from torch.profiler import profiler as tp

    if open_session is None:
        open_session = target_session
    Kineto = tp._KinetoProfile

    profile_init = tp.profile.__init__

    @wraps(profile_init)
    def init(self, *args, activities=None, **kwargs):
        requested = torch.profiler.supported_activities() if activities is None else tuple(activities)
        self._reflop_cuda = "explicit" if activities is not None and _has_cuda(requested) else (
            "default" if activities is None else None)
        kept = _without_cuda(requested)
        self._reflop_cpu = bool(kept)
        # PyTorch needs one activity: with CUDA alone, the Guest records its
        # CPU and drops those events (_Remote.merge).
        return profile_init(self, *args, activities=kept or [torch.profiler.ProfilerActivity.CPU], **kwargs)

    tp.profile.__init__ = init

    start_trace, stop_trace = Kineto.start_trace, Kineto.stop_trace

    @wraps(start_trace)
    def start(self):
        want = getattr(self, "_reflop_cuda", None)
        sess = _remote_for(target_session, open_session, want == "explicit") if want else None
        start_trace(self)
        if sess is None:
            return
        remote = _Remote(sess, getattr(self, "_reflop_cpu", True))
        try:
            remote.start()
        except BaseException:
            stop_trace(self)  # the Guest's profiler must not stay on
            raise
        self._reflop = remote

    @wraps(stop_trace)
    def stop(self):
        remote = self.__dict__.pop("_reflop", None)
        try:
            if remote is not None:
                try:
                    remote.stop()
                except Exception as e:
                    if self.__dict__.get("_reflop_block_failed"):
                        _lost(e)  # the block's own error is the one to raise
                    else:
                        raise
        finally:
            if remote is not None and self.profiler is not None:
                self.profiler._reflop = remote  # merged whenever it builds its events (_ensure_function_events)
            stop_trace(self)

    Kineto.start_trace, Kineto.stop_trace = start, stop

    _refuse_cuda_toggle(Kineto)

    profile_exit = tp.profile.__exit__

    @wraps(profile_exit)
    def exit_(self, exc_type, exc_val, exc_tb):
        self._reflop_block_failed = exc_type is not None
        return profile_exit(self, exc_type, exc_val, exc_tb)

    tp.profile.__exit__ = exit_

    # torch.autograd.profiler.profile: the profile behind every cycle, and
    # used directly with use_device="cuda".
    legacy = torch.autograd.profiler.profile
    legacy_init, legacy_start, legacy_exit = legacy.__init__, legacy._start_trace, legacy.__exit__
    legacy_ensure, legacy_export = legacy._ensure_function_events, legacy.export_chrome_trace

    @wraps(legacy_init)
    def linit(self, enabled=True, *args, **kwargs):
        want = enabled and (kwargs.get("use_cuda") or kwargs.get("use_device") == "cuda")
        cpu = kwargs.get("use_cpu", True)
        if want:
            kwargs.pop("use_cuda", None)
            kwargs["use_device"] = None
            # PyTorch needs one activity: without CPU, the Guest records its
            # CPU and drops those events (_Remote.merge), as profile() does.
            kwargs["use_cpu"] = True
        legacy_init(self, enabled, *args, **kwargs)
        self._reflop_cuda = bool(want)
        self._reflop_cpu = bool(cpu)

    @wraps(legacy_start)
    def lstart(self):
        sess = _remote_for(target_session, open_session, True) if getattr(self, "_reflop_cuda", False) else None
        legacy_start(self)
        if sess is None:
            return
        remote = _Remote(sess, getattr(self, "_reflop_cpu", True))
        try:
            remote.start()
        except BaseException:
            legacy_exit(self, None, None, None)
            raise
        self._reflop = remote

    @wraps(legacy_exit)
    def lexit(self, *exc):
        remote = self.__dict__.get("_reflop")
        try:
            if remote is not None:
                try:
                    remote.stop()
                except Exception as e:
                    if exc and exc[0] is not None:
                        _lost(e)  # the block's own error is the one to raise
                    else:
                        raise
        finally:
            r = legacy_exit(self, *exc)
        return r

    @wraps(legacy_ensure)
    def ensure(self):
        legacy_ensure(self)
        remote = self.__dict__.get("_reflop")
        if remote is not None and not remote.on and self._function_events is not None:
            # The events say CUDA (merge); the profile's own collection
            # setting stays, so its exit never synchronizes the device.
            remote.merge(self._function_events)

    @wraps(legacy_export)
    def export_chrome_trace(self, path, *args, **kwargs):
        # The Kineto export writes this file (a .gz is compressed after);
        # without Kineto, the merged events are written already.
        r = legacy_export(self, path, *args, **kwargs)
        remote = self.__dict__.get("_reflop")
        if (remote is not None and (remote.kernels or not remote.cpu)
                and getattr(self, "kineto_results", None) is not None):  # also to drop the Guest's CPU entries
            _append_chrome(path, remote, self._function_events)
        return r

    legacy.__init__, legacy._start_trace, legacy.__exit__ = linit, lstart, lexit
    _refuse_cuda_toggle(legacy)
    legacy._ensure_function_events, legacy.export_chrome_trace = ensure, export_chrome_trace

    # An external CUDA profiler cannot attach to the Owner's GPU from here.
    cp = torch.cuda.profiler

    def start_external():
        return None

    def stop_external():
        return None

    for name, fn in (("start", start_external), ("stop", stop_external)):
        if name in cp.__dict__:
            setattr(cp, name, wraps(cp.__dict__[name])(fn))
    native_profile = cp.__dict__.get("profile")
    if native_profile is not None:
        @contextlib.contextmanager
        def profile():
            yield

        cp.profile = wraps(native_profile)(profile)


def _append_chrome(path: str, remote: _Remote, cpu_events) -> None:
    """Add the worker's kernels to the Chrome trace the Guest wrote, placed at
    the trace's start (its "Trace" span), or against a CPU op found both in
    the trace and in the cycle's events when it has none."""
    from torch.autograd import DeviceType

    with open(path) as f:
        trace = json.load(f)
    evs = trace.get("traceEvents", [])
    ops = sorted((e["ts"], e.get("name")) for e in evs if e.get("ph") == "X" and e.get("cat") == "cpu_op" and "ts" in e)
    starts: dict = {}
    for e in cpu_events or ():
        if e.device_type == DeviceType.CPU:
            starts.setdefault(e.name, []).append(e.time_range.start)
    # The trace's start: Kineto writes it as the "Trace" event. With
    # acc_events the events hold earlier cycles too, so ops are matched only
    # when a trace has no such event.
    base = next((e["ts"] for e in evs if e.get("cat") == "Trace" and "ts" in e), None)
    for ts, name in ops if base is None else ():  # the first op whose name the events know
        if name in starts:
            base = ts - min(starts[name])
            break
    if base is None:
        base = min((e["ts"] for e in evs if "ts" in e), default=0)
    if not remote.cpu:
        evs = [e for e in evs if e.get("cat") not in _GUEST_CATS]
    evs.extend(remote.chrome_events(base))
    trace["traceEvents"] = evs
    with open(path, "w") as f:
        json.dump(trace, f)
