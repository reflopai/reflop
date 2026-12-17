# SPDX-License-Identifier: Apache-2.0
"""Sync tracer: where a program waits for the server (ADR-115).

Requests go to the server without waiting; the client stops only where it
needs an answer: a read (`.item()`, `bool()`, `.cpu()`, `.tolist()`), a
`synchronize()`, a control request. Each stop on the network is a round
trip that the program cannot overlap with anything. This module records
those stops with the Python stack that made them, while tracing is on
(`REFLOP_TRACE_SYNCS=1`, or `reflop.trace_syncs()`).

A stop counts as a round trip when the client sent a request since the
previous stop: stops with nothing sent in between wait on answers already
in flight, which the server sends in order. That count is the same over
the network and with an in-process session (`local=`), where every answer
is ready at once; the time waited is not.

Off, it costs one module attribute check per stop and per request sent.

The same dispatch hook serves torch.cuda.set_sync_debug_mode under reflop
run (ADR-157): while the mode is "warn" or "error", an op that waits for the
server warns or raises before it runs, as native PyTorch does for an op that
synchronizes with the GPU. Off, dispatch is untouched."""

from __future__ import annotations

import os
import re
import sys
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field

on = False  # True while at least one tracer is active

_lock = threading.Lock()
_active: list[SyncTrace] = []
_sends = 0
_sends_at_last_wait = 0
_ops = threading.local()
_orig_dispatch = None
debug_mode = 0  # torch.cuda sync-debug mode under reflop run: 0 default, 1 warn, 2 error
_REFLOP_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep
_TORCH_DIR: str | None = None

# Ops a read goes through, as the user wrote it.
_READS = {
    "aten._local_scalar_dense.default": ".item() / bool() / float() / int()",
    "aten.is_nonzero.default": "bool()",
    "aten._to_copy.default": ".cpu() / .to('cpu')",
    "aten.equal.default": "torch.equal()",
    "aten.allclose.default": "torch.allclose()",
}
_DATA_DEPENDENT = {"aten.nonzero.default", "aten.masked_select.default", "aten.index.Tensor",
                   "aten.unique.default", "aten._unique2.default", "aten.unique_consecutive.default",
                   "aten.repeat_interleave.Tensor"}

_FETCH_ASYNC = ("start the read with reflop.fetch_async(t) and look at it a few steps later, or keep the "
                "value on the device and read it once per logging interval")


def _hint(what: str, callers: list[dict], deferred: bool) -> str | None:
    """The setting or rewrite that removes this round trip, when one is known
    (docs/GUEST_GUIDE.md, "Round trips")."""
    if deferred:
        return ("this reflop.fetch_async value was read before it arrived: read it later, at least "
                "(round trip / step time) steps after starting the read")
    files = " ".join(c["file"] for c in callers)
    code = " ".join(c["code"] for c in callers)
    if "amp/grad_scaler.py" in files:
        return ("GradScaler reads found_inf every step unless the optimizer is fused: use "
                "AdamW(fused=True) or SGD(fused=True), or bfloat16 without a GradScaler")
    if "transformers/masking_utils.py" in files:
        return ("transformers' mask code reads a value every forward to choose a path: run the step under "
                "reflop.gcapture, which checks the value on the server instead (or see the Guest guide, "
                "\"Round trips\", for replacing the packed-sequence check)")
    if "transformers/trainer.py" in files and re.search(r"isnan|isinf", code):
        return "set TrainingArguments(logging_nan_inf_filter=False)"
    if "torch/distributions/" in files:
        return ("torch.distributions validates arguments and samples: pass validate_args=False, call "
                "torch.distributions.Distribution.set_default_validate_args(False), or run python -O")
    if "nn/utils/clip_grad.py" in files and "nonfinite" in code:
        return "clip_grad_norm_(error_if_nonfinite=True) reads the norm every call; the default does not"
    if "optim/lr_scheduler.py" in files:
        return "ReduceLROnPlateau.step(metric) reads the metric: call it once per epoch, not per step"
    if "lightning" in files:
        return "Lightning reads metrics logged with prog_bar=True every step: log them without prog_bar"
    if what in _DATA_DEPENDENT:
        return ("the output size depends on the data, so the server counts it first: a boolean mask "
                "(logits[mask]) can often be torch.where weights or ignore_index")
    if what in _READS or what.startswith("reflop/tensor.py"):
        return _FETCH_ASYNC
    return None


@dataclass
class Source:
    """One place that waits for the server."""

    what: str                  # the aten op or reflop entry point that waited
    where: list[str]           # innermost callers outside reflop: "file:line in func"
    round_trips: int = 0
    waits: int = 0
    seconds: float = 0.0
    hint: str | None = None
    first_step: int = field(default=0, repr=False)


class SyncTrace:
    """What `reflop.trace_syncs()` returns: the round trips seen while it was
    active. `round_trips`, `waits` and `seconds` are totals; `sources` lists
    each place, most round trips first; `report()` formats them."""

    def __init__(self, print_report: bool = True, depth: int = 3, file=None) -> None:
        self.print_report = print_report
        self.depth = depth
        self.file = file
        self.round_trips = 0
        self.waits = 0
        self.seconds = 0.0
        self.requests = 0
        self.elapsed = 0.0
        self._by_key: dict[tuple, Source] = {}
        self._t0 = 0.0
        self._sends0 = 0

    # ------------------------------------------------------------- recording

    def _add(self, key, what, where, callers, deferred, bubble, dt) -> None:
        src = self._by_key.get(key)
        if src is None:
            src = self._by_key[key] = Source(what, where, hint=_hint(what, callers, deferred))
        src.waits += 1
        src.seconds += dt
        src.round_trips += bubble
        self.waits += 1
        self.seconds += dt
        self.round_trips += bubble

    def __enter__(self) -> SyncTrace:
        start(self)
        return self

    def __exit__(self, *exc) -> None:
        stop(self)
        if self.print_report:
            print(self.report(), file=self.file if self.file is not None else sys.stderr)

    # ------------------------------------------------------------- results

    @property
    def sources(self) -> list[Source]:
        return sorted(self._by_key.values(), key=lambda s: (-s.round_trips, -s.seconds, -s.waits))

    def report(self, top: int = 15) -> str:
        lines = [f"reflop: {self.round_trips} round trip(s) to the server in {self.elapsed:.2f} s "
                 f"({self.seconds:.2f} s spent waiting, {self.requests} request(s) sent)"]
        if not self._by_key:
            lines.append("  the program never waited for the server")
            return "\n".join(lines)
        lines.append("  round trips  wait s  where")
        shown = [s for s in self.sources if s.round_trips or s.seconds >= 0.001][:top]
        for s in shown:
            lines.append(f"  {s.round_trips:11d}  {s.seconds:6.2f}  {s.what}")
            for w in s.where:
                lines.append(f"  {'':19}  <- {w}")
            if s.hint:
                lines.append(f"  {'':19}  hint: {s.hint}")
        rest = len(self._by_key) - len(shown)
        if rest > 0:
            lines.append(f"  ... and {rest} more place(s)")
        lines.append("  Each round trip waits the full network delay to the server. "
                     "See \"Round trips\" in the Guest guide.")
        return "\n".join(lines)


# ----------------------------------------------------------------- control

def start(t: SyncTrace) -> None:
    global on, _TORCH_DIR
    with _lock:
        t._t0 = time.perf_counter()
        t._sends0 = _sends
        _active.append(t)
        if not on:
            if _TORCH_DIR is None:
                import torch
                _TORCH_DIR = os.path.dirname(os.path.abspath(torch.__file__)) + os.sep
            on = True
            _update_hook()


def stop(t: SyncTrace) -> None:
    global on
    with _lock:
        if t not in _active:
            return
        _active.remove(t)
        t.elapsed = time.perf_counter() - t._t0
        t.requests = _sends - t._sends0
        if not _active and on:
            on = False
            _update_hook()


def set_debug_mode(mode: int) -> None:
    """torch._C._cuda_set_sync_debug_mode under reflop run (0, 1 or 2)."""
    global debug_mode
    with _lock:
        debug_mode = mode
        _update_hook()


def _update_hook() -> None:
    """Hook dispatch while tracing or a sync-debug mode is on. The op that
    is waiting (.item() is aten._local_scalar_dense) is known only there.
    The caller holds _lock."""
    global _orig_dispatch
    from . import tensor

    if (on or debug_mode) and _orig_dispatch is None:
        _orig_dispatch = tensor._torch_dispatch
        tensor._torch_dispatch = _dispatch_with_op(_orig_dispatch)
    elif not (on or debug_mode) and _orig_dispatch is not None:
        tensor._torch_dispatch = _orig_dispatch
        _orig_dispatch = None


# Ops that wait for the server where native PyTorch synchronizes with the GPU
# and its sync-debug mode reports it. torch.equal does not report there.
_SYNC_OPS = {"aten._local_scalar_dense.default", "aten.is_nonzero.default", "aten.allclose.default",
             "aten.nonzero.default", "aten.masked_select.default", "aten._unique2.default",
             "aten.unique_dim.default", "aten.unique_consecutive.default", "aten._unique.default"}


def _synchronizes(func, args, kwargs) -> bool:
    import torch

    from .tensor import RemoteTensor

    name = str(func)
    if name in _SYNC_OPS:
        return True
    if name == "aten._to_copy.default":
        device = kwargs.get("device")
        return (device is not None and torch.device(device).type == "cpu"
                and not kwargs.get("non_blocking", False))
    if name == "aten.copy_.default":
        non_blocking = args[2] if len(args) > 2 else kwargs.get("non_blocking", False)
        return (not isinstance(args[0], RemoteTensor) and args[0].device.type == "cpu"
                and isinstance(args[1], RemoteTensor) and not non_blocking)
    if name == "aten.index.Tensor":
        return any(isinstance(i, torch.Tensor) and i.dtype in (torch.bool, torch.uint8) for i in args[1])
    if name == "aten.repeat_interleave.Tensor":
        return kwargs.get("output_size") is None
    return False


class SyncDebugError(RuntimeError):
    """torch.cuda.set_sync_debug_mode("error"): an op would wait for the server."""


def _report_sync() -> None:
    if debug_mode == 2:
        raise SyncDebugError("called a synchronizing CUDA operation")
    import warnings

    warnings.warn("called a synchronizing CUDA operation", UserWarning, stacklevel=4)


def _dispatch_with_op(orig: Callable) -> Callable:
    def dispatch(func, args, kwargs):
        if debug_mode and _synchronizes(func, args, kwargs):
            _report_sync()
        stack = getattr(_ops, "stack", None)
        if stack is None:
            stack = _ops.stack = []
        stack.append(func)
        try:
            return orig(func, args, kwargs)
        finally:
            stack.pop()
    return dispatch


# ----------------------------------------------------------------- hooks

def sent(n: int = 1) -> None:
    """A request went to the server. The caller checks `on`."""
    global _sends
    with _lock:
        _sends += n


# _shim_memory.observe while reflop run's shim is installed: runs the OOM
# observers for an error the worker's allocator raised (ADR-169).
oom_observer = None


def wait(fut, timeout: float | None = None, deferred: bool = False):
    """fut.result(timeout), recorded while tracing is on."""
    if not on:
        try:
            return fut.result(timeout)
        except BaseException as e:
            if oom_observer is not None:
                oom_observer(e)
            raise
    t0 = time.perf_counter()
    try:
        return fut.result(timeout)
    except BaseException as e:
        if oom_observer is not None:
            oom_observer(e)
        raise
    finally:
        _record(time.perf_counter() - t0, deferred)


def _record(dt: float, deferred: bool) -> None:
    global _sends_at_last_wait
    frames = traceback.extract_stack()[:-2]  # without wait() and _record()
    stack = getattr(_ops, "stack", None) or []
    what = str(stack[0]) if stack else None
    callers, entry = _callers(frames)
    with _lock:
        if not _active:
            return
        bubble = int(_sends != _sends_at_last_wait and not deferred)
        _sends_at_last_wait = _sends
        what = what or entry or "a request"
        for t in _active:
            where = [f"{c['file']}:{c['line']} in {c['func']}" for c in callers[:t.depth]]
            key = (what, tuple(where), deferred)
            t._add(key, what, where, callers, deferred, bubble, dt)


def _callers(frames) -> tuple[list[dict], str | None]:
    """The frames outside reflop that led to the wait (innermost first), and
    the reflop function they called. Only the innermost run of outside
    frames: code that reflop calls back (a step under reflop.capture, a
    hook) is where the wait comes from, not the reflop call around it."""
    outside, entry = [], None
    inner = True  # still in the reflop frames around the wait
    for fr in reversed(frames):
        fn = os.path.abspath(fr.filename)
        if fn.startswith(_REFLOP_DIR):
            if not inner:
                break
            entry = f"reflop/{os.path.relpath(fn, _REFLOP_DIR)}:{fr.name}"
            continue
        inner = False
        outside.append(fr)
    out = []
    for fr in outside[:8]:
        fn = os.path.abspath(fr.filename)
        if _TORCH_DIR and fn.startswith(_TORCH_DIR):
            short = "torch/" + os.path.relpath(fn, _TORCH_DIR)
        elif "site-packages" + os.sep in fn:
            short = fn.split("site-packages" + os.sep, 1)[1]
        else:
            short = os.path.relpath(fn) if not os.path.relpath(fn).startswith("..") else fn
        out.append({"file": short, "line": fr.lineno, "func": fr.name, "code": (fr.line or "").strip()})
    return out, entry


# ----------------------------------------------------------------- env

_env_trace: SyncTrace | None = None


def start_from_env() -> None:
    """REFLOP_TRACE_SYNCS=1: trace the whole program; report at exit."""
    global _env_trace
    if os.environ.get("REFLOP_TRACE_SYNCS", "").strip() not in ("", "0") and _env_trace is None:
        import atexit

        _env_trace = SyncTrace()
        start(_env_trace)
        atexit.register(_report_at_exit)


def _report_at_exit() -> None:
    if _env_trace is not None:
        stop(_env_trace)
        sys.stderr.write(_env_trace.report() + "\n")
