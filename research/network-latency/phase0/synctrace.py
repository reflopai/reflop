# SPDX-License-Identifier: Apache-2.0
"""A sync tracer for the reFLOP client: every place where the Guest stops and waits for the server.

Research prototype (research/README.md): not imported by client/ or server/, not shipped.

How it works. Every request the client sends gets a concurrent.futures.Future from reflop.connection; the client
blocks only by calling .result() on one of them. The tracer swaps that Future class for a subclass that records
each .result() call made by a non-reader thread, with the Python stack that made it, and counts requests sent.

From those it counts *bubbles*: a wait is a new bubble when the client sent at least one request since its previous
wait. Waits with no request sent in between collapse into one bubble, because the server answers in order: once the
first answer is in, the later ones (already in flight) cost at most a little more. Under the cost model in
../PLAN.md, each bubble is one round trip on the critical path: B = bubbles per step.

The count does not depend on the transport: with reflop's in-process LocalConnection every future is already done
when .result() is called, but the client calls .result() at exactly the same places, so B is the same as over the
network. What the in-process count cannot see is flow control (a send that blocks because too much is in flight);
validate.py checks the count against a real daemon behind a delay proxy.

Waits on reflop.fetch_async handles (AsyncRead.result) are recorded but kept apart: they block only when the value
has not arrived yet, which depends on how long ago the read was started.

    import synctrace
    synctrace.install()
    ...                         # warm-up
    synctrace.begin()
    for step in ...:
        ...
        synctrace.tick()        # one training step done
    report = synctrace.end()
"""

from __future__ import annotations

import collections
import os
import threading
import time
import traceback
from concurrent.futures import Future

_REFLOP_DIR = None  # .../reflop/, set by install()
_TORCH_DIR = None
_HERE = os.path.dirname(os.path.abspath(__file__))


class _State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reset()
        self.ops = threading.local()

    def reset(self) -> None:
        self.active = False
        self.sends = 0
        self.sends_at_last_wait = 0
        self.sends_by_kind: collections.Counter = collections.Counter()
        self.steps = 0
        self.waits = 0
        self.events: list[dict] = []        # one per bubble
        self.deferred: list[dict] = []      # AsyncRead.result calls
        self.t0 = self.t1 = None            # wall clock of the counted window


_st = _State()


def _op_stack() -> list:
    s = getattr(_st.ops, "stack", None)
    if s is None:
        s = _st.ops.stack = []
    return s


def _where(frames) -> dict:
    """Split a stack (outermost first) into: the reflop entry point, the innermost aten op, and the code outside
    reflop that called it (innermost first)."""
    outside, entry = [], None
    for fr in frames:
        fn = os.path.abspath(fr.filename)
        if fn.startswith(_REFLOP_DIR):
            if entry is None:
                entry = f"reflop/{os.path.relpath(fn, _REFLOP_DIR)}:{fr.name}"
            continue
        if fn == os.path.abspath(__file__):
            continue
        if entry is None:
            outside.append(fr)
    outside.reverse()  # innermost first
    callers = []
    for fr in outside[:8]:
        fn = os.path.abspath(fr.filename)
        if fn.startswith(_TORCH_DIR):
            short = "torch/" + os.path.relpath(fn, _TORCH_DIR)
        elif "site-packages" in fn:
            short = fn.split("site-packages" + os.sep, 1)[1]
        elif fn.startswith(_HERE):
            short = os.path.relpath(fn, _HERE)
        else:
            short = os.path.basename(fn)
        callers.append({"file": short, "line": fr.lineno, "func": fr.name, "code": (fr.line or "").strip()})
    return {"entry": entry, "callers": callers}


def _record(kind: str, deferred: bool) -> None:
    frames = traceback.extract_stack()[:-2]
    ops = list(_op_stack())
    ev = {"request": kind, "op": ops[0] if ops else None, "ops": ops, "step": _st.steps, **_where(frames)}
    if deferred:
        _st.deferred.append(ev)
    else:
        _st.events.append(ev)


class TracedFuture(Future):
    def __init__(self) -> None:
        super().__init__()
        self.kind = "?"
        with _st.lock:
            _st.sends += 1

    def result(self, timeout=None):
        if _st.active and not getattr(_st.ops, "reader", False):
            stack = traceback.extract_stack(limit=12)[:-1]
            # A done-callback reading its own (finished) future is not a wait.
            if not any(f.name in ("add_done_callback", "_invoke_callbacks") for f in stack):
                deferred = any(f.name == "result" and f.filename.endswith(os.path.join("reflop", "session.py"))
                               and _ASYNC_LINES[0] <= f.lineno < _ASYNC_LINES[1] for f in stack)
                _st.waits += 1
                if deferred:
                    _record(self.kind, True)
                elif _st.sends != _st.sends_at_last_wait:
                    _record(self.kind, False)
                _st.sends_at_last_wait = _st.sends
        return super().result(timeout)


_ASYNC_LINES = (0, 0)  # AsyncRead's source lines in reflop/session.py


def install() -> None:
    """Patch reflop (call once, after importing it and before opening a device)."""
    global _REFLOP_DIR, _TORCH_DIR, _ASYNC_LINES
    import inspect

    import reflop
    import torch
    from reflop import connection, session, tensor

    _REFLOP_DIR = os.path.dirname(os.path.abspath(reflop.__file__)) + os.sep
    _TORCH_DIR = os.path.dirname(os.path.abspath(torch.__file__)) + os.sep
    src, first = inspect.getsourcelines(session.AsyncRead)
    _ASYNC_LINES = (first, first + len(src))

    connection.Future = TracedFuture

    orig_request = connection.Connection.request

    def request(self, env, stream=False):
        fut = orig_request(self, env, stream)
        if isinstance(fut, TracedFuture):
            fut.kind = env.WhichOneof("body")
            _st.sends_by_kind[fut.kind] += 1
        return fut

    connection.Connection.request = request

    orig_upload = connection.Connection.upload

    def upload(self, handle, meta, data):
        fut = orig_upload(self, handle, meta, data)
        if isinstance(fut, TracedFuture):
            fut.kind = "upload_tensor"
            _st.sends_by_kind["upload_tensor"] += 1
        return fut

    connection.Connection.upload = upload

    orig_dispatch = tensor._torch_dispatch

    def traced_dispatch(func, args, kwargs):
        s = _op_stack()
        s.append(str(func))
        try:
            return orig_dispatch(func, args, kwargs)
        finally:
            s.pop()

    tensor._torch_dispatch = traced_dispatch


def mark_reader_thread() -> None:
    _st.ops.reader = True


def begin() -> None:
    """Start counting (after the warm-up: capture's first steps record and register graphs)."""
    _st.reset()
    _st.active = True
    _st.t0 = time.perf_counter()


def tick(n: int = 1) -> None:
    _st.steps += n


def stop() -> None:
    """Stop counting now (a library's teardown after the last step is not part of the loop); end() reports."""
    _st.active = False
    _st.t1 = time.perf_counter()


def end() -> dict:
    if _st.active:
        stop()
    steps = max(_st.steps, 1)
    return {
        "ms_per_unit": (_st.t1 - _st.t0) * 1000 / steps if _st.t0 is not None else None,
        "steps": _st.steps,
        "bubbles": len(_st.events),
        "B": len(_st.events) / steps,
        "waits": _st.waits,
        "deferred_waits": len(_st.deferred),
        "requests": _st.sends,
        "requests_per_step": _st.sends / steps,
        "requests_by_kind": dict(_st.sends_by_kind),
        "events": _st.events,
        "deferred": _st.deferred,
    }


def sources(report: dict, depth: int = 1) -> collections.Counter:
    """Bubbles grouped by (aten op or reflop entry, the innermost `depth` callers outside reflop)."""
    c: collections.Counter = collections.Counter()
    for ev in report["events"]:
        what = ev["op"] or ev["entry"]
        where = " <- ".join(f"{x['file']}:{x['line']} {x['func']}" for x in ev["callers"][:depth])
        c[(what, where)] += 1
    return c
