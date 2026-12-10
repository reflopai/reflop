# SPDX-License-Identifier: Apache-2.0
"""Spike X7: `gcapture`, a prototype of PLAN.md C1 (a plan per signature) and C2 limited to prefix guards.

Research code (research/README.md "Rules for spikes"): nothing in client/ or server/ imports it. It subclasses
`reflop.capture.Captured` and patches two `Session` methods from outside; the patches act only while one of its
steps records.

How it differs from `reflop.capture`:

- **Plans per signature.** An LRU of `max_plans` plans keyed by the call's signature (shapes, dtypes, Python
  values), each with its own two recordings, instead of one plan dropped whenever the signature changes.
- **Reads become guards.** While a step records, a host read (`.item()`, `bool(t)`, a small `.cpu()`) that comes
  before any write of a stored tensor, before any RNG op and before any op run on the client does not flush the
  trace: the read value is computed by a throwaway graph of its ancestors in the trace (nothing stored), handed to
  Python, and logged. The trace stays one graph M, as in a step with no read. A plan needs two recordings, on
  consecutive calls of its signature, that agree on M, on the guard graph P (the guards' ancestors) and on every
  guard's value, bit for bit. A replay in between resets this, so a rare guard flip that recurs later does not
  replace the plan with the rare branch.
- **A replay checks the guards first.** It binds P like M, runs P, and compares what comes back with the recorded
  values. All equal: M is sent as `reflop.capture` sends it. One differs: nothing is sent, and the call runs
  eagerly (recording again), which reads the real value and takes the real branch.

What the product would do differently (PLAN.md C2): the guards would be `reflop.guard` nodes inside M, evaluated by
the worker before the rest of M in the same execute, with no round trip. Here P is a second execute that the
client waits for, so the spike is timed only in-process (LocalConnection: the wait costs no network), and P
recomputes the guards' ancestors a second time: an upper bound on the product's cost.

Caveat (C1): with several plans, tensors that a step creates and keeps outside it (the `.grad` of a closure's
parameters under `zero_grad(set_to_none=True)`) belong to the plan that recorded them. A replay of plan A writes
A's tensors, while `p.grad` names the tensor the last recording (maybe of plan B) created. The parameters are right
(the gradient flows inside M); what `p.grad` shows between steps is not, and every plan keeps its own copy alive.
"""

from __future__ import annotations

import collections
import importlib
import warnings

import torch
from reflop import _opset_generated as opset
from reflop import _syncs
from reflop._pb import compute_pb2 as cpb
from reflop.errors import ReflopRemoteError
from reflop.session import Session, _as_expected, _tensor_from_data
from reflop.trace import CPU, DATASET, HANDLE, NODE, SCALAR, GraphBuilder, Value

_cap = importlib.import_module("reflop.capture")  # reflop.capture is also the function
Captured = _cap.Captured
CaptureError = _cap.CaptureError

GUARD_MAX_BYTES = 4096  # a guard compares a small value; a larger read is data, not a branch
MAX_PLANS = 8

WHY = dict(_cap._WHY)
WHY.update({
    "guard": "a value the step reads on the host changes between calls (a loss, a data-dependent count): it is "
             "data, not a branch, and cannot be guarded",
    "write": "the step reads a value on the host after it writes a stored tensor; only reads before any write "
             "are guarded",
    "rng": "the step reads a value on the host after a random op; only reads before any random op are guarded",
    "large": f"the step reads more than {GUARD_MAX_BYTES} bytes on the host at once; only small reads are guarded",
    "client": "an op inside the step runs on the client (its inputs are read and its outputs uploaded)",
    "sync": "the step reads a value on the host where it cannot be guarded",
})

_GUARD_FAILED = object()


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.detach().reshape(-1).contiguous().view(torch.uint8)


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(_bits(a), _bits(b))


# ------------------------------------------------------------------ recording hooks


class _Rec:
    """One session's state while a gcapture step records."""

    __slots__ = ("guards", "why", "dead", "scanned", "rng", "untracked")

    def __init__(self) -> None:
        self.guards: list[tuple[Value, torch.Tensor]] = []
        self.why = ""        # why a read could not be guarded (the first one)
        self.dead = False    # a read was flushed: the step is split, nothing after it is a guard
        self.scanned = 0     # trace nodes already checked for RNG ops
        self.rng = False
        self.untracked = 0   # uploads with no source tensor: an op run on the client (_run_locally)


_orig_flush = Session.flush
_orig_upload_value = Session.upload_value


def _flush(self, returns=None, plan=None, defer=False):
    rec = getattr(self, "gcap_rec", None)
    if rec is None or not returns or plan is not None or defer or rec.dead:
        return _orig_flush(self, returns, plan, defer)
    with self.lock:
        got = _guarded_read(self, rec, returns)
    if got is not None:
        return got
    rec.dead = True
    return _orig_flush(self, returns, plan, defer)


def _upload_value(self, t, source=None):
    rec = getattr(self, "gcap_rec", None)
    if rec is not None and source is None:
        rec.untracked += 1
    return _orig_upload_value(self, t, source)


Session.flush = _flush
Session.upload_value = _upload_value


def _guarded_read(sess, rec: _Rec, returns: list) -> list | None:
    """The values of `returns`, computed by a graph of their ancestors in the trace that stores nothing, or None
    when the read cannot be a prefix guard (the caller then flushes as usual, which splits the step)."""
    sess.raise_async()
    for st in list(sess.dirty):
        v = st.value
        if st.handle is not None and v is not None and v.kind in (NODE, CPU):
            rec.why = rec.why or "write"
            return None
    nodes = sess.trace.nodes
    for k in range(rec.scanned, len(nodes)):
        if opset.OPS[nodes[k].name][1] & opset.FLAG_RNG:
            rec.rng = True
    rec.scanned = len(nodes)
    if rec.rng:
        rec.why = rec.why or "rng"
        return None
    if rec.untracked:
        rec.why = rec.why or "client"
        return None
    out: list = [None] * len(returns)
    vals, pos, total = [], [], 0
    for i, v in enumerate(returns):
        if v.kind == SCALAR:
            out[i] = torch.tensor(v.payload)  # a Python value the client already has
            continue
        if v.kind == DATASET:
            return None
        if v.kind != NODE:
            # A stored or uploaded tensor read as it is: read it through a node, so the guard graph has an output.
            v = sess.record_simple("aten.clone.default", torch.ops.aten.clone.default, [v, None], v.meta)[0]
        total += v.meta.numel() * v.meta.element_size()
        if total > GUARD_MAX_BYTES:
            rec.why = rec.why or "large"
            return None
        vals.append(v)
        pos.append(i)
    if not vals:
        return out
    built = GraphBuilder(sess.trace, sess.gdevice, vals, as_strided="aten.as_strided.default" in sess.enabled).build()
    if built.graph_hash not in sess.registered:
        sess.register_graph(built.graph, built.graph_hash)
    got = _execute_returning(sess, built.graph_hash, built.input_values, [v.meta for v in vals])
    for k, t in enumerate(got):
        rec.guards.append((vals[k], t))
        out[pos[k]] = t
    return out


def _execute_returning(sess, graph_hash, values, metas) -> list[torch.Tensor]:
    """Run a registered graph whose outputs all come back inline; nothing is stored."""
    ex = cpb.Execute(graph_hash=graph_hash)
    temp = sess.bind_inputs(ex, values)
    ex.outputs.extend(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN) for _ in metas)
    fut = sess.conn.request(cpb.Envelope(execute=ex))
    sess.stats["executes"] += 1
    sess.pending_free.extend(temp)
    try:
        r = _syncs.wait(fut)
    except ReflopRemoteError:
        sess.raise_async()
        raise
    returned = r.execute_result.returned
    if len(returned) != len(metas):
        raise RuntimeError("gcapture: the server returned a different number of guard values")
    return [_as_expected(_tensor_from_data(td, td.meta, td.data), m) for td, m in zip(returned, metas)]


# ------------------------------------------------------------------ gcapture


class GCaptured(Captured):
    def __init__(self, fn, sess=None, attention="op", max_plans: int = MAX_PLANS) -> None:
        super().__init__(fn, sess, attention)
        self.max_plans = max_plans
        self.plans: collections.OrderedDict = collections.OrderedDict()
        self.evicted = 0
        self.churn_warned = False
        self.guard_checks = 0
        self.guard_failures = 0
        self.last = ""  # what the last call did: "replay", "guard_failed" (then ran eagerly), "record:<why>"
        self.counts: collections.Counter = collections.Counter()

    def _accepted(self) -> None:
        return  # the attention trial (ADR-072) is reflop.capture's; the spike records one variant

    def _call(self, args):
        sig = self.sig = _cap._sig(args)
        e = self.plans.get(sig)
        if e is None:
            e = self.plans[sig] = {"plan": None, "out": None, "prev": None, "misses": 0}
            if len(self.plans) > self.max_plans:
                self.plans.popitem(last=False)
                self.evicted += 1
                if self.evicted >= self.max_plans and not self.churn_warned:
                    self.churn_warned = True
                    warnings.warn(
                        f"gcapture: the step's argument shapes change so often that its {self.max_plans} plans keep "
                        "being replaced (for example batches padded to their own longest sequence), and each new "
                        "shape runs eagerly twice. Pad to a few fixed lengths (pad_to_multiple_of in the tokenizer "
                        "or collator, with the padding masked out of the loss) so that shapes repeat.",
                        RuntimeWarning, stacklevel=3)
        else:
            self.plans.move_to_end(sig)
        self.plan, self.out = e["plan"], e["out"]
        try:
            failed = False
            if self.plan is not None and self._binds(args):
                r = self._replay(self.plan["sess"], args)
                if r is not _GUARD_FAILED:
                    # A plan is replaced only by two recordings on consecutive calls: a rare guard flip that
                    # recurs later must not swap the plan to the rare variant.
                    e["prev"] = None
                    self.last = "replay"
                    self.counts["replay"] += 1
                    return r
                failed = True
                self.guard_failures += 1
            out, plan = self._record(args)
            why = self._differs(e["prev"], plan)
            if why is None:
                e["plan"], e["out"] = plan, out
            self.last = "guard_failed" if failed else f"record:{why or 'accepted'}"
            self.counts[self.last] += 1
            e["misses"] = e["misses"] + 1 if e["plan"] is None else 0
            if e["misses"] >= 3 and not self.warned and why in WHY:
                self.warned = True
                name = getattr(self.fn, "__qualname__", "the step")
                warnings.warn(f"gcapture: {name} runs eagerly (no replay): {WHY[why]}.", RuntimeWarning,
                              stacklevel=3)
            e["prev"] = None if plan is None else {k: v for k, v in plan.items() if k != "owners"}
            return out
        finally:
            self.plan = self.out = None

    @staticmethod
    def _same(a, b) -> bool:
        return GCaptured._differs(a, b) is None

    @staticmethod
    def _differs(a, b) -> str | None:
        why = Captured._differs(a, b)
        if why is not None:
            return why
        ga, gb = a.get("guards"), b.get("guards")
        if (ga is None) != (gb is None):
            return "graph"
        if ga is None:
            return None
        why = Captured._differs({"sess": a["sess"], "hash": ga["hash"], "sources": ga["sources"]},
                                {"sess": b["sess"], "hash": gb["hash"], "sources": gb["sources"]})
        if why is not None:
            return why
        if len(ga["values"]) != len(gb["values"]) or not all(
                bits_equal(x, y) for x, y in zip(ga["values"], gb["values"])):
            return "guard"
        return None

    def _binds(self, args) -> bool:
        if not super()._binds(args):
            return False
        g = self.plan.get("guards")
        if g is None:
            return True
        ts = _cap._arg_tensors(args)
        return all(self._ref(ts, s) is not None for s in g["sources"] if s[0] == "grad")

    # ---------------------------------------------------------------- recording (capture.py's, plus guards)

    def _record(self, args):
        cands = self._candidates(args)
        for c in cands:
            c.flush()
        copies: dict = {}
        arg_h = self._arg_handles(args, copies)
        ts = _cap._arg_tensors(args)
        cpu_args = [i for i, (k, _) in enumerate(arg_h) if k == "cpu"]
        before = {i: _cap._state(ts[i]) for i in cpu_args}
        grads = {}
        for i in reversed(range(len(ts))):
            if (h := self._grad_handle(ts, i)) is not None:
                grads[h] = i
        logs, epochs, seen, recs = {}, {}, {}, {}
        for c in cands:
            c.upload_log = []
            c.capture_split = ""
            c.attention_seen = collections.Counter()
            c.attention_mode = self.mode
            c.attention_force = None if self.attention == "auto" else self.attention
            epochs[id(c)] = c.epoch
            recs[id(c)] = c.gcap_rec = _Rec()
        try:
            out = self.fn(*args)
        finally:
            for c in cands:
                logs[id(c)], c.upload_log = c.upload_log, None
                seen[id(c)], c.attention_seen, c.attention_mode = c.attention_seen, None, None
                c.attention_force = None
                c.gcap_rec = None
        split = [c for c in cands if c.epoch != epochs[id(c)]]
        if split:
            why = "long" if all(c.capture_split for c in split) else (
                next((recs[id(c)].why for c in split if recs[id(c)].why), "") or "sync")
            for c in cands:
                c.capture_split = ""
                c.flush()
            return out, {"split": why}
        used = [c for c in cands if len(c.trace) or c.dirty or logs[id(c)]]
        if len(used) != 1:
            for c in used:
                c.flush()
            return out, None
        sess = used[0]
        rec = recs[id(sess)]
        uploads = {h: (t, st, dt) for h, t, st, dt in logs[id(sess)]}
        trace = sess.trace
        plan: dict = {}
        sess.flush(plan=plan)
        built = plan.get("built")
        if built is None:
            return out, None
        if rec.guards and rec.untracked:
            return out, {"split": "client"}

        def classify(values):
            sources = []
            for v in values:
                src = None
                if v.kind == HANDLE:
                    for i, (k, h) in enumerate(arg_h):
                        if k == "handle" and h == v.handle:
                            src = ("arg", i)
                            break
                    if src is None and v.handle in grads:
                        src = ("grad", grads[v.handle])
                    if src is None and v.handle in uploads:
                        t, st, dt = uploads[v.handle]
                        i = _cap._same_cpu_tensor(t, st, ts, cpu_args, before)
                        if i is not None:
                            src = ("upload", i, dt)
                        elif (j := _cap._aliased_cpu_arg(t, ts, cpu_args)) is not None:
                            src = ("changed", "mutated" if ts[j]._version != before[j][0] else "view")
                        elif t._version == st[0]:
                            src = ("const", sess.cpu_value(t.to(dt)))
                        else:
                            src = ("changed", "changed")
                    if src is None:
                        if v.handle in plan["freed"]:
                            raise CaptureError("gcapture: the step reads a server tensor that it also frees")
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
            return sources

        specs = [cpb.OutputSpec(kind=cpb.OutputSpec.KIND_REBIND, handle=sp.handle)
                 if sp.kind == cpb.OutputSpec.KIND_STORE else sp for sp in plan["specs"]]
        owners = [st for st, _ in plan["owners"]]
        written, returned, metas = self._arg_outputs(ts, owners, out)
        p = {"sess": sess, "hash": built.graph_hash, "graph": built.graph, "sources": classify(built.input_values),
             "specs": specs, "owners": owners, "attn": dict(seen[id(sess)]),
             "pins": self._pins(ts, copies, built, owners), "alias": self._aliases(ts), "written": written,
             "returned": returned, "metas": metas}
        if rec.guards:
            vals = [v for v, _ in rec.guards]
            pg = GraphBuilder(trace, sess.gdevice, vals, as_strided="aten.as_strided.default" in sess.enabled).build()
            p["guards"] = {"hash": pg.graph_hash, "graph": pg.graph, "sources": classify(pg.input_values),
                           "metas": [v.meta for v in vals], "values": [t for _, t in rec.guards],
                           "nodes": len(pg.graph.nodes), "of": len(built.graph.nodes)}
        return out, p

    # ---------------------------------------------------------------- replay

    def _values(self, sess, sources, arg_h, ts, cache: dict) -> list:
        values = []
        for src in sources:
            kind = src[0]
            if kind == "arg":
                i = src[1]
                if arg_h[i][0] == "handle":
                    values.append(Value(HANDLE, None, handle=arg_h[i][1]))
                else:
                    k = ("cpu", i)
                    if k not in cache:
                        cache[k] = sess.cpu_value(ts[i])
                    values.append(cache[k])
            elif kind == "grad":
                values.append(Value(HANDLE, None, handle=self._grad_handle(ts, src[1])))
            elif kind == "upload":
                if src not in cache:
                    cache[src] = sess.cpu_value(ts[src[1]].to(src[2]))
                values.append(cache[src])
            elif kind == "handle":
                values.append(Value(HANDLE, None, handle=src[1]))
            elif kind in ("const", "dataset"):
                values.append(src[1])
            elif kind == "scalar":
                values.append(Value(SCALAR, None, payload=src[1]))
        return values

    def _guards_hold(self, sess, g, values) -> bool:
        if g["hash"] not in sess.registered:
            sess.register_graph(g["graph"], g["hash"])
        got = _execute_returning(sess, g["hash"], values, g["metas"])
        self.guard_checks += 1
        return all(bits_equal(a, b) for a, b in zip(got, g["values"]))

    def _replay_locked(self, sess, args, timed: bool = False):
        if len(sess.trace):
            sess.flush()
        sess.raise_async()
        copies: dict = {}
        arg_h = self._arg_handles(args, copies)
        ts = _cap._arg_tensors(args)
        cache: dict = {}
        g = self.plan.get("guards")
        if g is not None and not self._guards_hold(sess, g, self._values(sess, g["sources"], arg_h, ts, cache)):
            return _GUARD_FAILED
        values = self._values(sess, self.plan["sources"], arg_h, ts, cache)
        if self.plan["hash"] not in sess.registered:
            sess.register_graph(self.plan["graph"], self.plan["hash"])
        ex = cpb.Execute(graph_hash=self.plan["hash"], timed=timed)
        temp = sess.bind_inputs(ex, values)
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


def gcapture(fn=None, *, max_plans: int = MAX_PLANS, attention: str = "op"):
    """Wrap a step function: reflop.capture with a plan per signature and prefix guards (spike X7)."""
    if fn is None:
        return lambda f: GCaptured(f, attention=attention, max_plans=max_plans)
    return GCaptured(fn, attention=attention, max_plans=max_plans)
