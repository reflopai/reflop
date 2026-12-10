# SPDX-License-Identifier: Apache-2.0
"""reflop.capture: static step capture and replay.

Eager mode runs your Python every step and records every op, which costs
tens of microseconds per op on the client. For steady-state training steps
whose graph does not change, `reflop.capture` works like CUDA graphs:

    step = reflop.capture(train_step)     # train_step(x, y) -> loss
    for x, y in data:
        loss = step(x, y)                  # after 2 eager calls: one Execute

The first two calls run eagerly. If both produced the same graph with the
same baked-in values, later calls skip Python entirely and send a single
Execute that binds the new arguments. Requirements (checked, not assumed):

- tensor arguments (also inside lists, tuples and dicts) keep their shapes
  and dtypes (else it re-captures);
- a view argument (X[i]) is copied each call, so replays read the view
  passed; a step that writes to it, reads its base, or takes a view that
  requires grad replays only that same view (ADR-085);
- values that change every step must live in tensors, not Python numbers:
  use `capturable=True` (or `fused=True`) optimizers and tensor learning
  rates; a step whose Python scalars drift is refused with an explanation;
- the step reads no tensor value on the host (`.item()`, `.cpu()`,
  `if t:`): its Python would depend on what it reads, and a step that does
  so on two calls in a row is refused (CaptureError);
- the step fits in one graph (the server's max_nodes, 1,000,000 by
  default); a longer step stays eager;
- the returned tensors are the same objects every call (their contents
  change), as with CUDA graphs, except a returned argument or a view of
  one, which is the argument of that call;
- a replay writes the tensor arguments it is passed and their .grad, not
  those of the recording call, and replays only when the same arguments
  repeat (step(p, p) is not replayed as step(p, q)) (ADR-086);
- CPU work inside the step is not replayed: a CPU argument modified in place
  before `.to(dev)` (or another CPU tensor uploaded inside the step that
  changes every call) keeps the step eager. reflop.capture warns once, with
  the reason, when a step still runs eagerly after warm-up.
"""

from __future__ import annotations

import collections
import functools
import os
import statistics
import warnings

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

from . import session as _session
from ._pb import compute_pb2 as cpb
from .trace import CPU, DATASET, HANDLE, SCALAR


class CaptureError(RuntimeError):
    pass


def _layout(t) -> tuple:
    return tuple(t.shape), t.stride(), t.dtype


def _arg_tensors(args):
    # Tensors nested in lists, tuples and dicts (a dataset batch) count too.
    return [a for a in tree_flatten(args)[0] if isinstance(a, torch.Tensor)]


def _state(t):
    return (t._version, tuple(t.shape), t.stride(), t.dtype)


def _same_cpu_tensor(t, state, ts, cpu_args, before):
    """Index of the CPU argument that `t` was, unchanged, when the step
    uploaded it (`state`, against the arguments' states at the call)."""
    for i in cpu_args:
        a = ts[i]
        if (a is t or a.data_ptr() == t.data_ptr()) and before[i] == state:
            return i
    return None


def _aliased_cpu_arg(t, ts, cpu_args):
    """Index of a CPU argument whose memory `t` shares (the argument itself, a
    view of it, or the argument modified in place)."""
    try:
        p = t.untyped_storage().data_ptr()
    except RuntimeError:
        return None
    for i in cpu_args:
        if ts[i].untyped_storage().data_ptr() == p:
            return i
    return None


# Why a step stays eager, for the one-time warning.
_WHY = {
    "nothing": "the step did no work on a reflop device, or worked on several reflop devices",
    "graph": "the step builds a different graph each call (Python control flow that depends on values, or a "
             "different number of operations)",
    "mutated": "the step modifies a CPU argument in place and then uploads it (for example x.sub_(mean) before "
               "x.to(dev)); replaying would skip that CPU work. Do it on the device after .to(dev), or before "
               "calling the step",
    "view": "the step uploads a slice or view of a CPU argument (for example x[:, :8].to(dev)); upload the whole "
            "argument and slice it on the device",
    "pinned": "a view argument changes every call (for example step(X[i])) and its position is part of the "
              "graph: the step writes to the tensor it is a view of (x.add_(1)), reads that tensor itself, or the "
              "view requires grad. Pass the whole tensor and the index as a device tensor (X[idx]) instead",
    "const": "a CPU tensor uploaded inside the step changes every call but is not one of the step's arguments "
             "(for example it is computed from an argument on the CPU); compute it on the device, or pass it in "
             "as an argument",
    "changed": "the step uploads a CPU tensor and then modifies it",
    "handle": "the step's inputs on the server differ between calls",
    "long": "the step records more operations than the server accepts in one graph (its max_nodes limit), so it "
            "runs as several graphs; split it into smaller steps, each with its own reflop.capture",
}

_SYNC = ("reflop.capture: the step reads a tensor's value on the host partway through (.item(), .tolist(), "
         ".cpu(), float(t), print(t), `if t:`, or an op that runs on the client) and its Python depends on what it "
         "reads, so its work is split into several graphs. Replaying would skip that Python and the work before "
         "the read. Return the tensor and read it after the step, use capturable=True optimizers (non-capturable "
         "ASGD, and LBFGS, read values every step), or call the step without reflop.capture.")


def _sig(args):
    leaves, spec = tree_flatten(args)
    return (str(spec), *((tuple(a.shape), a.dtype, type(a).__name__) if isinstance(a, torch.Tensor)
                         else ("py", repr(a)) for a in leaves))


class Captured:
    def __init__(self, fn, sess=None, attention=None) -> None:
        self.fn = fn
        self.sess = sess
        self.attention = _attention_policy(attention)
        self.prev = None
        self.plan = None
        self.sig = None
        self.out = None
        self.replays = 0
        self.warned = False
        self.misses = 0  # consecutive same-signature calls that did not capture
        # Attention trial (ADR-072): None, or the state of timing reflop.sdpa
        # against the decomposition over the next calls; mode is the variant
        # the step is being recorded with.
        self.tune: dict | None = None
        self.mode: str | None = None
        self._last_fut = None
        functools.update_wrapper(self, fn)

    def _candidates(self, args) -> list:
        """Sessions the step may use: the arguments' session if they pin one,
        else every open session (the step's own work decides)."""
        from .tensor import RemoteTensor

        if self.sess is not None:
            return [self.sess]
        ss = {id(a._rf_storage.session): a._rf_storage.session
              for a in _arg_tensors(args) if isinstance(a, RemoteTensor)}
        if len(ss) == 1:
            return list(ss.values())
        return list(_session._sessions.values()) or [_session.current()]

    def _arg_handles(self, args, copies: dict) -> list:
        """Each tensor argument's server handle, or ("cpu", None).

        A view argument (X[i], X[a:b], x.t()) has no handle of its own: its
        value is its base's handle plus view ops whose parameters (the index
        i) would be baked into the graph, and a replay with another view of
        the same shape would read the recorded one. So each call copies it
        into a tensor of its own, whose handle the graph binds like any
        argument. The copy is seeded as the view's value for this trace, so
        the step reads it; `copies` keeps it alive (index -> copy) until the
        Execute that reads it is sent. A write through the view still goes
        to the base (tensor.py's write path) and pins the plan to this view
        (_pins)."""
        from .tensor import RemoteTensor, value_of

        ts = _arg_tensors(args)
        made: dict = {}
        for i, a in enumerate(ts):
            if isinstance(a, RemoteTensor) and a._rf_chain:
                key = (id(a._rf_storage), a._rf_chain)
                if key not in made:
                    with torch.no_grad():
                        made[key] = a.detach().clone()
                copies[i] = made[key]
        hs = []
        for i, a in enumerate(ts):
            if isinstance(a, RemoteTensor):
                sess = a._rf_storage.session
                src = copies.get(i, a)
                with sess.lock:
                    v = value_of(src)
                    if v.kind != HANDLE:
                        sess.flush()
                        v = value_of(src)
                hs.append(("handle", v.handle))
            else:
                hs.append(("cpu", None))
        for i, c in copies.items():
            a = ts[i]
            st = a._rf_storage
            # After the flushes above, so the tag holds for the step's trace.
            st.view_cache[a._rf_chain] = ((st.version, st.session.epoch), c._rf_storage.value, c._rf_meta, "copy")
        return hs

    @staticmethod
    def _pins(ts, copies, built, owners) -> list:
        """View arguments the plan is only valid for, because the view's
        position is baked into the graph: those whose base the step writes,
        or reads other than through the copy (as_strided, or the base passed
        or used directly), and those that require grad (a backward inside
        the step runs the view op's backward, select_backward(..., i)). A
        replay needs the same base and the same view."""
        inputs = built.input_values
        written = {id(st) for st in owners}
        pins = []
        for i in copies:
            st = ts[i]._rf_storage
            base = st.value
            if ts[i].requires_grad or id(st) in written or (base is not None and any(
                    v is base or (v.kind == HANDLE == base.kind and v.handle == base.handle) for v in inputs)):
                pins.append((i, st, ts[i]._rf_chain))
        return pins

    @staticmethod
    def _aliases(ts) -> tuple:
        """For each tensor argument, the first argument that is the same
        tensor. A graph reads one input for arguments that were the same
        tensor when it was recorded (step(x, x)), so a replay needs the same
        pattern."""
        from .tensor import RemoteTensor

        keys = [("r", id(t._rf_storage), t._rf_chain) if isinstance(t, RemoteTensor)
                else ("c", t.data_ptr(), tuple(t.shape), t.stride(), t.dtype) for t in ts]
        return tuple(keys.index(k) for k in keys)

    @staticmethod
    def _ref(ts, ref):
        """The tensor a plan reference names in this call: an argument, or
        its .grad (None if missing, or not a whole remote tensor)."""
        from .tensor import RemoteTensor

        kind, i = ref
        t = ts[i]
        if not isinstance(t, RemoteTensor) or t._rf_chain:
            return None
        if kind == "grad":
            t = t.grad
            if not isinstance(t, RemoteTensor) or t._rf_chain:
                return None
        return t

    def _grad_handle(self, ts, i):
        """The server handle of argument i's .grad, or None."""
        from .tensor import value_of

        g = self._ref(ts, ("grad", i))
        if g is None:
            return None
        sess = g._rf_storage.session
        with sess.lock:
            v = value_of(g)
            if v.kind != HANDLE:
                sess.flush()
                v = value_of(g)
        return v.handle if v.kind == HANDLE else None

    @staticmethod
    def _arg_outputs(ts, owners, out) -> tuple[list, list, dict]:
        """Which stored outputs (specs and owners, by position) are a tensor
        argument or its .grad written in place, and which returned tensors
        are one of those or a view of one. A replay writes and returns the
        tensors of the call it serves, not those of the recording call."""
        refs: dict = {}
        for kind in ("arg", "grad"):
            for i in reversed(range(len(ts))):
                t = Captured._ref(ts, (kind, i))
                if t is not None:
                    refs[id(t._rf_storage)] = (kind, i)
        written = [refs.get(id(st)) for st in owners]
        returned = []
        for pos, leaf in enumerate(tree_flatten(out)[0]):
            ref = refs.get(id(getattr(leaf, "_rf_storage", None)))
            if ref is not None:
                whole = leaf is Captured._ref(ts, ref)
                returned.append((pos, ref, None if whole else (leaf._rf_meta, leaf._rf_chain)))
        metas = {ref: _layout(Captured._ref(ts, ref)) for ref in {*filter(None, written), *(r[1] for r in returned)}}
        return written, returned, metas

    def _binds(self, args) -> bool:
        """Whether this call's arguments fit the plan."""
        ts = _arg_tensors(args)
        plan = self.plan
        if self._aliases(ts) != plan.get("alias", self._aliases(ts)):
            return False
        for ref, meta in plan.get("metas", {}).items():
            t = self._ref(ts, ref)
            # A CPU tensor or a view now, or no .grad yet: record instead.
            if t is None or _layout(t) != meta or t._rf_storage.handle is None:
                return False
        for src in plan["sources"]:
            if src[0] == "grad" and self._ref(ts, src) is None:
                return False
        return all(ts[i]._rf_storage is st and ts[i]._rf_chain == chain for i, st, chain in plan.get("pins", ()))

    def _out(self, ts):
        """The plan's returned tensors, with the arguments of this call."""
        from .tensor import RemoteTensor

        returned = self.plan.get("returned")
        if not returned:
            return self.out
        leaves, spec = tree_flatten(self.out)
        for pos, ref, view in returned:
            t = self._ref(ts, ref)
            leaves[pos] = t if view is None else RemoteTensor(view[0], t._rf_storage, view[1])
        return tree_unflatten(leaves, spec)

    def _record(self, args):
        cands = self._candidates(args)
        for c in cands:
            c.flush()
        copies: dict = {}  # view arguments' copies, alive until the plan is built
        arg_h = self._arg_handles(args, copies)
        ts = _arg_tensors(args)
        cpu_args = [i for i, (k, _) in enumerate(arg_h) if k == "cpu"]
        before = {i: _state(ts[i]) for i in cpu_args}
        grads = {}  # an argument's .grad that the step reads (backward accumulates into it)
        for i in reversed(range(len(ts))):
            if (h := self._grad_handle(ts, i)) is not None:
                grads[h] = i
        logs = {}
        epochs = {}
        seen = {}
        for c in cands:
            c.upload_log = []
            c.capture_split = ""
            c.attention_seen = collections.Counter()
            c.attention_mode = self.mode
            c.attention_force = None if self.attention == "auto" else self.attention
            epochs[id(c)] = c.epoch
        try:
            out = self.fn(*args)
        finally:
            for c in cands:
                logs[id(c)], c.upload_log = c.upload_log, None
                seen[id(c)], c.attention_seen, c.attention_mode = c.attention_seen, None, None
                c.attention_force = None
        split = [c for c in cands if c.epoch != epochs[id(c)]]
        if split:
            # A session flushed inside the step: a host read, or a trace past
            # the server's graph limit. The final flush below would hold only
            # the work after it, and replaying that alone skips the rest.
            why = "long" if all(c.capture_split for c in split) else "sync"
            for c in cands:
                c.capture_split = ""
                c.flush()
            return out, {"split": why}
        used = [c for c in cands if len(c.trace) or c.dirty or logs[id(c)]]
        if len(used) != 1:
            # Nothing recorded, or work in several sessions: stays eager.
            for c in used:
                c.flush()
            return out, None
        sess = used[0]
        uploads = {h: (t, st, dt) for h, t, st, dt in logs[id(sess)]}
        plan: dict = {}
        sess.flush(plan=plan)
        built = plan.get("built")
        if built is None:
            return out, None
        sources = []
        for v in built.input_values:
            src = None
            if v.kind == HANDLE:
                for i, (k, h) in enumerate(arg_h):
                    if k == "handle" and h == v.handle:
                        src = ("arg", i)
                        break
                if src is None and v.handle in grads:
                    src = ("grad", grads[v.handle])
                if src is None and v.handle in uploads:
                    # x.to(dev) inside the step: rebind the argument each replay.
                    t, st, dt = uploads[v.handle]
                    i = _same_cpu_tensor(t, st, ts, cpu_args, before)
                    if i is not None:
                        src = ("upload", i, dt)
                    elif (j := _aliased_cpu_arg(t, ts, cpu_args)) is not None:
                        # An argument changed by CPU work inside the step, or a
                        # view of one: its data is not a constant, and a replay
                        # would skip the CPU work. Never replayed.
                        src = ("changed", "mutated" if ts[j]._version != before[j][0] else "view")
                    elif t._version == st[0]:
                        src = ("const", sess.cpu_value(t.to(dt)))
                    else:
                        src = ("changed", "changed")  # modified after the upload: never replayed
                if src is None:
                    if v.handle in plan["freed"]:
                        raise CaptureError("the step reads a server tensor that it also frees (a temporary made "
                                           "before the step and dropped inside it); run a few eager steps first "
                                           "(e.g. zero_grad(set_to_none=False))")
                    src = ("handle", v.handle)
            elif v.kind == CPU:
                for i in cpu_args:
                    if v.payload.shape == ts[i].shape and torch.equal(v.payload, ts[i].detach().cpu()):
                        src = ("arg", i)
                        break
                if src is None:
                    src = ("const", v)
            elif v.kind == SCALAR:
                src = ("scalar", v.payload)
            elif v.kind == DATASET:
                src = ("dataset", v)
            sources.append(src)
        specs = []
        for sp in plan["specs"]:
            if sp.kind == cpb.OutputSpec.KIND_STORE:
                specs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_REBIND, handle=sp.handle))
            else:
                specs.append(sp)
        owners = [st for st, _ in plan["owners"]]
        written, returned, metas = self._arg_outputs(ts, owners, out)
        return out, {"sess": sess, "hash": built.graph_hash, "graph": built.graph, "sources": sources, "specs": specs,
                     "owners": owners, "attn": dict(seen[id(sess)]), "pins": self._pins(ts, copies, built, owners),
                     "alias": self._aliases(ts), "written": written, "returned": returned, "metas": metas}

    @staticmethod
    def _same(a, b) -> bool:
        return Captured._differs(a, b) is None

    @staticmethod
    def _differs(a, b) -> str | None:
        """None if two recorded calls can be replayed as one plan, else a
        key of _WHY saying why not."""
        for p in (b, a):
            if p is not None and "split" in p:
                return p["split"]
        if a is None or b is None or a["sess"] is not b["sess"]:
            return "nothing"
        pa, pb = a.get("pins", []), b.get("pins", [])
        if len(pa) != len(pb) or any(x[0] != y[0] or x[1] is not y[1] or x[2] != y[2] for x, y in zip(pa, pb)):
            return "pinned"
        if a.get("alias") != b.get("alias") or a.get("written") != b.get("written"):
            return "handle"
        if [r[:2] for r in a.get("returned", ())] != [r[:2] for r in b.get("returned", ())]:
            return "graph"
        if a["hash"] != b["hash"] or len(a["sources"]) != len(b["sources"]):
            return "graph"
        for x, y in zip(a["sources"], b["sources"]):
            if x[0] == "changed":
                return x[1]
            if y[0] == "changed":
                return y[1]
            if x[0] != y[0]:
                return "const" if "const" in (x[0], y[0]) else "handle"
            if x[0] == "scalar" and x[1] != y[1]:
                return "scalar"
            if x[0] == "const" and not torch.equal(x[1].payload, y[1].payload):
                return "const"
            if x[0] in ("arg", "grad", "upload", "handle") and x[1:] != y[1:]:
                return "handle"
        return None

    def __call__(self, *args):
        out = self._call(args)
        for sess in list(_session._sessions.values()):
            sess.maybe_checkpoint()  # a captured call is one step
        return out

    def _call(self, args):
        sig = _sig(args)
        if self.plan is not None and sig == self.sig and self._binds(args):
            if self.tune is not None:
                return self._tune_replay(args)
            return self._replay(self.plan["sess"], args)
        if sig != self.sig:
            # New shapes or dtypes: the plan was built for the old ones (its
            # graph expects their shapes). Capture again from scratch.
            self.plan = self.out = None
            self.tune = self.mode = None
        out, plan = self._record(args)
        if (sig == self.sig and plan is not None and plan.get("split") == "sync"
                and self.prev is not None and self.prev.get("split") == "sync"):
            # Two calls in a row read on the host (not a warm-up's one-off),
            # like the scalar drift below: refused, not run eagerly unnoticed.
            self.prev = None
            raise CaptureError(_SYNC)
        if sig == self.sig and self._same(self.prev, plan):
            self.plan, self.out = plan, out
            self._accepted()
        elif (self.prev is not None and sig == self.sig and plan is not None and "hash" in self.prev
              and "hash" in plan and self.prev["hash"] == plan["hash"]):
            drift = [i for i, (x, y) in enumerate(zip(self.prev["sources"], plan["sources"]))
                     if x[0] == "scalar" and x[1] != y[1]]
            if drift:
                raise CaptureError(
                    f"reflop.capture: {len(drift)} Python scalar(s) changed between steps (for example a "
                    "non-capturable optimizer's bias correction or a Python learning-rate schedule). Replaying "
                    "would freeze them. Use capturable=True or fused=True optimizers and tensor-valued "
                    "hyperparameters, or call the step without reflop.capture.")
        self.misses = self.misses + 1 if self.plan is None and sig == self.sig else 0
        # The first calls may differ (optimizer state created, gradients set to
        # None): warn only when warm-up is clearly over.
        if self.misses >= 3 and not self.warned:
            why = self._differs(self.prev, plan)
            if why in _WHY:
                self.warned = True
                name = getattr(self.fn, "__qualname__", "the step")
                warnings.warn(f"reflop.capture: {name} runs eagerly (no replay): {_WHY[why]}.",
                              RuntimeWarning, stacklevel=3)
        # prev is only compared with the next call's plan (_same, _differs),
        # which never reads its owners: keeping them would keep this call's
        # outputs alive through the next call, gradients that call's
        # zero_grad(set_to_none=True) dropped included (a second copy of
        # them on the server while it runs).
        self.prev = None if plan is None else {k: v for k, v in plan.items() if k != "owners"}
        self.sig = sig
        return out

    def _replay(self, sess, args, timed: bool = False):
        with sess.lock:
            return self._replay_locked(sess, args, timed)

    def _replay_locked(self, sess, args, timed: bool = False):
        if len(sess.trace):
            sess.flush()
        sess.raise_async()
        copies: dict = {}
        arg_h = self._arg_handles(args, copies)
        ts = _arg_tensors(args)
        values = []
        from .trace import Value

        for src in self.plan["sources"]:
            kind = src[0]
            if kind == "arg":
                i = src[1]
                if arg_h[i][0] == "handle":
                    values.append(Value(HANDLE, None, handle=arg_h[i][1]))
                else:
                    values.append(sess.cpu_value(ts[i]))
            elif kind == "grad":
                values.append(Value(HANDLE, None, handle=self._grad_handle(ts, src[1])))
            elif kind == "upload":
                values.append(sess.cpu_value(ts[src[1]].to(src[2])))
            elif kind == "handle":
                values.append(Value(HANDLE, None, handle=src[1]))
            elif kind == "const":
                values.append(src[1])
            elif kind == "scalar":
                values.append(Value(SCALAR, None, payload=src[1]))
            elif kind == "dataset":
                values.append(src[1])
        if self.plan["hash"] not in sess.registered:
            # A new worker (after reflop.recover) has no graphs yet.
            sess.register_graph(self.plan["graph"], self.plan["hash"])
        ex = cpb.Execute(graph_hash=self.plan["hash"], timed=timed)
        temp = sess.bind_inputs(ex, values)
        # Specs and owners come in the same order; the arguments written in
        # place are this call's (_arg_outputs).
        written = list(self.plan.get("written", ()))
        written += [None] * (len(self.plan["specs"]) - len(written))
        ex.outputs.extend(sp if ref is None else
                          cpb.OutputSpec(kind=cpb.OutputSpec.KIND_REBIND, handle=self._ref(ts, ref)._rf_storage.handle)
                          for sp, ref in zip(self.plan["specs"], written))
        sess.send_frees_before(ex)
        fut = sess.conn.request(cpb.Envelope(execute=ex))
        self._last_fut = fut
        sess._track(fut, "execute")
        sess.stats["executes"] += 1
        sess.pending_free.extend(temp)
        sess._send_frees()
        for st, ref in zip(self.plan["owners"], written):
            if ref is not None:
                st = self._ref(ts, ref)._rf_storage
            st.version += 1
            st.view_cache.clear()
        self.replays += 1
        return self._out(ts)


    # ------------------------------------------------------------ attention trial (ADR-072)

    def _accepted(self) -> None:
        """A plan was just accepted. If its step calls attention whose faster
        graph this session has not measured, time it against the other
        variant over the next calls."""
        plan, t = self.plan, self.tune
        if t is not None:
            if t.get("final"):  # the winner, recorded again: replay it plainly
                self.tune = self.mode = None
            else:
                t["futs"] = []
            return
        if self.attention != "auto":  # a fixed variant: nothing to measure or cache
            return
        sess = plan["sess"]
        keys = [k for k in plan.get("attn", {}) if k not in sess.attention_choice]
        if not keys:
            return
        if "timed_execute" not in sess.caps.capabilities:
            for k in keys:  # an older daemon: keep reflop.sdpa, measured faster eagerly (ADR-071)
                sess.attention_choice[k] = "op"
            return
        self.tune = {"keys": keys, "counts": dict(plan["attn"]), "mode": "op", "times": {}, "futs": []}

    def _tune_replay(self, args):
        t = self.tune
        sess = self.plan["sess"]
        out = self._replay(sess, args, timed=True)
        t["futs"].append(self._last_fut)
        if len(t["futs"]) < TUNE_REPLAYS + 1:
            return out
        durations, peak = _timings(t["futs"])
        if durations is None:  # an execute failed: its error surfaces as usual
            self._decide("op")
            return out
        # The first replay after switching graphs runs up to 13 % slower (the
        # 2026-11-30 measurement), so it is not counted.
        t["times"][t["mode"]] = statistics.median(durations[1:])
        if len(t["times"]) == 1:
            if not _decomposition_fits(sess, t["counts"], peak):
                self._decide("op")
                return out
            t["mode"] = self.mode = "decomp"
            self.plan = self.prev = None  # record the step again, decomposed
            return out
        # The decomposition must win clearly: a near tie, or a trial blurred
        # by another Guest on the GPU, keeps reflop.sdpa, which every eager
        # measurement favoured (ADR-071).
        times = t["times"]
        self._decide("decomp" if times["decomp"] < times["op"] * (1 - TUNE_MARGIN) else "op")
        return out

    def _decide(self, winner: str) -> None:
        t = self.tune
        sess = self.plan["sess"]
        for k in t["keys"]:
            sess.attention_choice[k] = winner
        if winner == t["mode"]:
            self.tune = self.mode = None
        else:
            # The trial's steps rebound the model's state, so the loser's plan
            # is not revived: the winner is recorded again from the cache.
            t["final"] = True
            self.mode = None
            self.plan = self.prev = None


TUNE_REPLAYS = 4  # timed replays per variant after the first; 3 picked a 7 % difference 30/30 (ADR-072)
DECOMP_MEMORY_SHARE = 0.8  # the decomposed trial runs only if it should stay this far under the device's memory
TUNE_MARGIN = 0.03  # the decomposition is kept only if it replays at least this much faster
# reflop.capture(attention=...) and REFLOP_CAPTURE_ATTENTION: "auto" runs the
# trial; "op" or "decomp" records that variant for every attention call, with
# no trial and no cached choice (reproducible runs, or ruling the trial out).
ATTENTION_POLICIES = ("auto", "op", "decomp")


def _attention_policy(value) -> str:
    v = value if value is not None else os.environ.get("REFLOP_CAPTURE_ATTENTION", "auto")
    v = (v or "auto").strip().lower()
    if v not in ATTENTION_POLICIES:
        src = "attention=" if value is not None else "REFLOP_CAPTURE_ATTENTION="
        raise ValueError(f"reflop.capture: {src}{v!r} is not one of {', '.join(ATTENTION_POLICIES)}")
    return v


def _timings(futs):
    """(device times in µs, the largest V5 peak) of timed replays, or
    (None, 0) when one failed."""
    durations, peak = [], 0
    for f in futs:
        try:
            r = f.result()
        except Exception:  # noqa: BLE001 - _track already keeps it for the next read
            return None, 0
        if r.WhichOneof("body") != "execute_result":
            return None, 0
        durations.append(r.execute_result.duration_us)
        peak = max(peak, r.execute_result.peak_memory_bytes)
    return durations, peak


def _decomposition_fits(sess, counts: dict, peak: int) -> bool:
    """Whether recording the step decomposed should fit: the decomposition
    keeps each call's (B, H, L, S) scores and probabilities from forward to
    backward (about four float32 copies), on top of the reflop.sdpa plan's
    V5 peak. A trial that ran out of memory would fail the Guest's step."""
    extra = 0
    for (_dt, q, k, _v, _c), n in counts.items():
        b, h, l_ = q[0], q[1], q[2]
        extra += n * b * h * l_ * k[2] * 4 * 4
    limit = 0
    for d in sess.caps.devices:
        if d.device.kind == sess.gdevice.kind and d.device.index == sess.gdevice.index:
            limit = d.total_memory_bytes
    quota = getattr(sess.caps.limits, "quota_device_memory_bytes", 0)
    if quota and (not limit or quota < limit):
        limit = quota
    return bool(limit) and peak + extra <= DECOMP_MEMORY_SHARE * limit


def capture(fn=None, *, attention: str | None = None):
    """Decorator/wrapper: capture a step function for static replay.

    attention: how a captured step records F.scaled_dot_product_attention
    (ADR-072). "auto" (the default, or REFLOP_CAPTURE_ATTENTION) times
    reflop.sdpa against PyTorch's decomposition on the first steps and keeps
    the faster; "op" or "decomp" always records that one, without a trial."""
    policy = _attention_policy(attention)
    if fn is None:
        return lambda f: Captured(f, attention=policy)
    return Captured(fn, attention=policy)
