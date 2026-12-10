# SPDX-License-Identifier: Apache-2.0
"""Baseline probe for guarded capture: what each step of a program would need for a capture to replay it.

Research code (research/README.md): nothing here is imported by client/ or server/. It hooks the client from
outside, as phase0/synctrace.py does, and changes nothing that is sent.

For every call of a step function it records the step's *key*:

- `sig`: the argument signature reflop.capture keys its plan on (shapes, dtypes, Python values);
- `segments`: one entry per execute the step sent, in order: the graph hash and a digest of the scalar and CPU
  constant inputs bound to it (what reflop.capture compares between two calls);
- `reads`: every host read inside the step, in order: the op, the caller line outside reflop and torch internals,
  and the value the client handed to Python (`bool()`, `.item()`, small `.cpu()`/`.tolist()`), or the output
  shape of a data-dependent op (`nonzero`, boolean indexing).

Two calls with the same key would run the same program with the same guard outcomes. `simulate.py` replays the
keys through capture policies. With mode="capture", the probe wraps the step in reflop.capture and records what
it actually did on each call (replayed, ran eagerly and why, or refused).
"""

from __future__ import annotations

import hashlib
import importlib
import os
import sys
import time
import traceback
from dataclasses import dataclass, field

import reflop
import torch
import torch.utils._pytree
from reflop import session as _session
from reflop import tensor as _tensor
from reflop.trace import CPU, SCALAR

_capture = importlib.import_module("reflop.capture")  # reflop.capture is also the function

_REFLOP_DIR = os.path.dirname(os.path.abspath(reflop.__file__)) + os.sep
_TORCH_DIR = os.path.dirname(os.path.abspath(torch.__file__)) + os.sep
_SELF = os.path.abspath(__file__)

aten = torch.ops.aten
_READS = {aten._local_scalar_dense.default: "item", aten.is_nonzero.default: "bool",
          aten.equal.default: "equal", aten.allclose.default: "allclose"}
_DDS = {aten.nonzero.default, aten.masked_select.default, aten.index.Tensor,
        aten._unique2.default, aten.unique_consecutive.default, aten.repeat_interleave.Tensor}
# Inside torch, these files are where library guards live: report them, not the tensor method that read.
_TORCH_KEEP = ("distributions" + os.sep, "amp" + os.sep, "optim" + os.sep, "nn" + os.sep + "utils" + os.sep)


def _where(depth: int = 2) -> str:
    """The innermost caller outside reflop and torch internals (and this probe)."""
    out = []
    for fr in reversed(traceback.extract_stack()[:-2]):
        f = fr.filename
        if f.startswith(_REFLOP_DIR) or f == _SELF:
            continue
        if f.startswith(_TORCH_DIR) and not any(k in f[len(_TORCH_DIR):] for k in _TORCH_KEEP):
            continue
        short = f
        for marker in ("site-packages" + os.sep, "research" + os.sep, "benchmark" + os.sep):
            if marker in f:
                short = f.split(marker, 1)[1]
                break
        out.append(f"{short}:{fr.lineno} {fr.name}")
        if len(out) >= depth:
            break
    return " <- ".join(out) or "?"


def _digest(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, torch.Tensor):
            t = p.detach().contiguous().cpu()
            h.update(repr((tuple(t.shape), t.dtype)).encode())
            h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
        else:
            h.update(repr(p).encode())
    return h.hexdigest()[:12]


def _value(func, out):
    """What the client handed to Python, as a hashable value."""
    if func in _READS:
        return out if isinstance(out, (bool, int, float)) else repr(out)
    if func is aten._to_copy.default:
        if isinstance(out, torch.Tensor):
            if out.numel() <= 16:
                return ("tensor", tuple(out.shape), tuple(out.reshape(-1).tolist()))
            return ("tensor", tuple(out.shape), _digest(out))
        return repr(out)
    # A data-dependent op: the client learned the output's shape.
    leaves = out if isinstance(out, (tuple, list)) else [out]
    return ("shape", tuple(tuple(t.shape) for t in leaves if isinstance(t, torch.Tensor)))


@dataclass
class Step:
    sig: tuple
    segments: list = field(default_factory=list)
    reads: list = field(default_factory=list)
    flushes: list = field(default_factory=list)  # where each segment was sent from (not part of the key)
    outcome: str = ""         # capture mode: replay | eager:<why> | refused:<why>; eager mode: eager
    ms: float = 0.0

    def key(self, reads=True) -> tuple:
        return (self.sig, tuple(self.segments), tuple((w, v) for _op, w, v in self.reads) if reads else ())


class Probe:
    """Hooks installed while the probe is active; `steps` collects one Step per call."""

    def __init__(self) -> None:
        self.steps: list[Step] = []
        self.cur: Step | None = None
        self._orig_dispatch = None
        self._orig_execute = None

    def __enter__(self):
        probe = self
        self._orig_dispatch = orig = _tensor._torch_dispatch

        def dispatch(func, args, kwargs):
            out = orig(func, args, kwargs)
            st = probe.cur
            if st is not None:
                to_cpu = (func is aten._to_copy.default and kwargs.get("device") is not None
                          and torch.device(kwargs["device"]).type == "cpu")
                dds = func in _DDS and (func is not aten.index.Tensor or any(
                    isinstance(i, torch.Tensor) and i.dtype in (torch.bool, torch.uint8)
                    for i in (args[1] if len(args) > 1 else ())))
                if func in _READS or dds or to_cpu:
                    st.reads.append((str(func), _where(), _value(func, out)))
            return out

        _tensor._torch_dispatch = dispatch

        # An op the server does not have runs on the client: its inputs are fetched (a read whose value is whole
        # tensors, which no guard can check) and its outputs uploaded.
        self._orig_local = orig_local = _tensor._run_locally

        def run_locally(sess, func, args, kwargs, keep_local=False):
            st = probe.cur
            if st is not None:
                ins = [x for x in torch.utils._pytree.tree_leaves((args, kwargs)) if isinstance(x, torch.Tensor)]
                st.reads.append((f"local:{func}", _where(), ("local", len(ins))))
            return orig_local(sess, func, args, kwargs, keep_local)

        _tensor._run_locally = run_locally

        self._orig_execute = orig_ex = _session.Session._execute

        def execute(sess, outputs, specs, owners, ret_pos, results, *, wait, plan):
            st = probe.cur
            r = orig_ex(sess, outputs, specs, owners, ret_pos, results, wait=wait, plan=plan)
            if st is not None:
                # The graph this execute ran is the session's last build; rebuild its key from the trace's
                # inputs as reflop.capture compares them (scalars by value, CPU constants by content).
                built = getattr(sess, "_probe_built", None)
                if built is not None:
                    consts = [(v.kind, v.payload if v.kind == SCALAR else _digest(v.payload))
                              for v in built.input_values if v.kind in (SCALAR, CPU)]
                    st.segments.append((built.graph_hash.hex()[:16], _digest(consts), len(specs)))
                    st.flushes.append(_where(3))
            return r

        _session.Session._execute = execute
        # GraphBuilder.build is called once per _execute: keep its result on the session.
        from reflop import trace as _trace

        self._orig_build = orig_build = _trace.GraphBuilder.build
        self._sessions = []

        def build(gb):
            b = orig_build(gb)
            for s in list(_session._sessions.values()):
                s._probe_built = b
            return b

        _trace.GraphBuilder.build = build
        return self

    def __exit__(self, *exc):
        from reflop import trace as _trace

        _tensor._torch_dispatch = self._orig_dispatch
        _tensor._run_locally = self._orig_local
        _session.Session._execute = self._orig_execute
        _trace.GraphBuilder.build = self._orig_build
        return False

    def call(self, fn, args, outcome: str = "eager"):
        st = Step(sig=_capture._sig(args), outcome=outcome)
        self.cur = st
        t0 = time.perf_counter()
        try:
            out = fn(*args)
            if outcome != "capture":
                # An eager step's tail is sent at the next read or boundary: send it now, so every segment
                # belongs to the step that recorded it (what reflop.capture's own final flush does).
                reflop.step_boundary()
        finally:
            self.cur = None
            st.ms = (time.perf_counter() - t0) * 1000
            self.steps.append(st)
        return out, st


class CapturedRunner:
    """reflop.capture around a step, with each call's outcome. A CaptureError is counted and the step then runs
    eagerly, as a Guest would have to after the error."""

    def __init__(self, fn) -> None:
        self.fn = fn
        self.cap = reflop.capture(fn)
        self.refused: str | None = None

    def __call__(self, probe: Probe, args):
        if self.refused:
            return probe.call(self.fn, args, outcome="refused-before")
        cap = self.cap
        before = cap.replays
        prev, plan_before = cap.prev, cap.plan
        try:
            out, st = probe.call(cap, args, outcome="capture")
        except _capture.CaptureError as e:
            msg = str(e)
            why = "sync" if "reads a tensor's value" in msg else "scalar" if "scalar" in msg else "other"
            self.refused = why
            probe.steps[-1].outcome = f"refused:{why}"
            return None, probe.steps[-1]
        if cap.replays > before:
            st.outcome = "replay"
        else:
            why = _capture.Captured._differs(prev, cap.prev) if plan_before is None and cap.plan is None else None
            st.outcome = "eager:" + (why or ("accepted" if cap.plan is not None else "first"))
        return out, st


def device(kind: str = "cpu"):
    return reflop.device(local=kind)


def log(*a) -> None:
    print(*a, file=sys.stderr, flush=True)
