# SPDX-License-Identifier: Apache-2.0
"""Replay the probe's per-step keys through capture policies, and report what each would have replayed.

    python simulate.py results/<run>            # writes results/<run>/summary.{md,json}

A step's key is (signature, segments, read values) from an eager run (probe.py). Policies:

- P0 `capture`: reflop.capture as it is: one plan; a plan is made when two calls in a row with the same signature
  record the same key and read nothing; a signature change drops it. A read in two calls in a row with the same
  signature raises CaptureError: every later step is eager (the Guest has to stop capturing).
- P1 `guards`: R10's first stage: as P0, but reads become guards. A replay whose reads differ from the plan's is a
  guard failure: the server stops at the guard, the client reruns the step eagerly (that is the step's cost), and
  the plan stays.
- P2 `shapes`: E8: one plan per signature (LRU, at most `--plans`), no guards: steps that read stay eager.
- P3 `gcapture`: both: per signature, every key seen `--confirm` times becomes a variant. The client replays the
  variant that last ran for that signature; a failed guard costs as in P1 (P3) or, when the actual values match
  another known variant, continues on the server without a round trip (P3s: server-side selection, R2's Cond
  derived from traces).

Unguardable reads (an op the server does not have, run on the client; a tensor fetched whole) never match a
recorded value in practice: they are marked so, and a step that has one stays eager in every policy.

Per policy: replayed steps, eager steps, guard failures, and B, the mean blocking round trips per step that the
policy leaves (eager step: its mid-step reads; replay: 0; guard failure: 1 + the eager step's).
"""

from __future__ import annotations

import collections
import json
import os
import sys
from dataclasses import dataclass, field


def load(path):
    rows = [json.loads(line) for line in open(path)]
    for r in rows:
        r["segkey"] = tuple(tuple(s[:2]) for s in r["segments"])
        r["readkey"] = tuple((w, json.dumps(v)) for _op, w, v in r["reads"])
        r["unguardable"] = any(op.startswith("local:") for op, _w, _v in r["reads"])
        r["key"] = (r["sig"], r["segkey"], r["readkey"])
        r["b"] = max(0, len(r["segments"]) - 1)  # mid-step flushes: each waits for the server
    return rows


@dataclass
class Tally:
    replay: int = 0
    eager: int = 0
    fail: int = 0
    switch: int = 0  # P3s: a guard picked another known variant on the server
    wrong: int = 0   # replays whose eager key differs from the plan's with no read to catch it (should be 0)
    refused_at: int | None = None
    b: float = 0.0
    record_ms: list = field(default_factory=list)

    def as_dict(self, n):
        return {"replay": self.replay, "eager": self.eager, "fail": self.fail, "switch": self.switch,
                "wrong": self.wrong, "refused_at": self.refused_at, "replay_pct": round(100 * self.replay / n, 1),
                "B": round(self.b / n, 3)}


def p0(rows):
    t = Tally()
    plan = prev = None
    prev_read = False
    for i, r in enumerate(rows):
        if t.refused_at is not None:
            t.eager += 1
            t.b += r["b"]
            continue
        if plan is not None and r["sig"] == plan["sig"]:
            t.replay += 1
            t.wrong += r["key"] != plan["key"]
            continue
        if plan is not None and r["sig"] != plan["sig"]:
            plan = None
        t.eager += 1
        t.b += r["b"]
        reads = bool(r["reads"]) or r["b"] > 0
        if reads and prev_read and prev is not None and prev["sig"] == r["sig"]:
            t.refused_at = i
        elif not reads and prev is not None and prev["key"] == r["key"]:
            plan = r
        prev, prev_read = r, reads
    return t


def p1(rows):
    t = Tally()
    plan = prev = None
    for r in rows:
        if plan is not None and r["sig"] == plan["sig"]:
            if r["readkey"] == plan["readkey"] and r["segkey"] == plan["segkey"]:
                t.replay += 1
            else:
                t.fail += 1
                t.b += 1 + r["b"]
            prev = r
            continue
        if plan is not None:
            plan = None
        t.eager += 1
        t.b += r["b"]
        if not r["unguardable"] and prev is not None and prev["key"] == r["key"]:
            plan = r
        prev = r
    return t


def p2(rows, plans=8):
    t = Tally()
    cache: collections.OrderedDict = collections.OrderedDict()  # sig -> key
    prev_by_sig: dict = {}
    for r in rows:
        k = cache.get(r["sig"])
        if k is not None:
            cache.move_to_end(r["sig"])
            t.replay += 1
            t.wrong += r["key"] != k
            continue
        t.eager += 1
        t.b += r["b"]
        if not r["reads"] and r["b"] == 0 and prev_by_sig.get(r["sig"]) == r["key"]:
            cache[r["sig"]] = r["key"]
            if len(cache) > plans:
                cache.popitem(last=False)
        prev_by_sig[r["sig"]] = r["key"]
    return t


def p3(rows, plans=8, confirm=2, server_select=False):
    t = Tally()
    seen: collections.Counter = collections.Counter()      # key -> times recorded eagerly
    variants: collections.OrderedDict = collections.OrderedDict()  # sig -> {key: None} (insertion-ordered)
    last: dict = {}                                         # sig -> key that last ran
    for r in rows:
        vs = variants.get(r["sig"])
        if vs:
            variants.move_to_end(r["sig"])
            chosen = last.get(r["sig"]) or next(iter(vs))
            if r["key"] == chosen:
                t.replay += 1
                continue
            if server_select and r["key"] in vs:
                t.switch += 1
                t.replay += 1
                last[r["sig"]] = r["key"]
                continue
            if r["key"] in vs:  # a known variant, but the client guessed another: fail, then it runs next time
                t.fail += 1
                t.b += 1 + r["b"]
                last[r["sig"]] = r["key"]
                continue
            t.fail += 1
            t.b += 1 + r["b"]
        else:
            t.eager += 1
            t.b += r["b"]
        if r["unguardable"]:
            continue
        seen[r["key"]] += 1
        if seen[r["key"]] >= confirm:
            variants.setdefault(r["sig"], {})[r["key"]] = None
            variants.move_to_end(r["sig"])
            last[r["sig"]] = r["key"]
            while len(variants) > plans:
                variants.popitem(last=False)
    return t


def actual(rows):
    """What reflop.capture did in the capture-mode run."""
    c = collections.Counter(r["outcome"].split(":")[0] for r in rows)
    reasons = collections.Counter(r["outcome"] for r in rows if r["outcome"] != "replay")
    return {"replay": c.get("replay", 0), "replay_pct": round(100 * c.get("replay", 0) / len(rows), 1),
            "outcomes": dict(reasons.most_common())}


def stability(rows, skip=10):
    """Per read site: distinct values and how often the value changes from one step to the next (after `skip`)."""
    by = collections.defaultdict(list)
    for r in rows[skip:]:
        per = collections.Counter()
        for op, w, v in r["reads"]:
            per[w] += 1
            by[(op, w, per[w])].append(json.dumps(v))
    out = []
    for (op, w, nth), vals in by.items():
        flips = sum(a != b for a, b in zip(vals, vals[1:]))
        out.append({"op": op.replace("aten.", "").replace(".default", ""), "where": w, "nth": nth,
                    "steps": len(vals), "distinct": len(set(vals)), "flips": flips,
                    "values": [v[:40] for v, _ in collections.Counter(vals).most_common(3)]})
    return sorted(out, key=lambda d: (-d["steps"], d["where"]))


def main() -> None:
    run = sys.argv[1]
    plans = int(os.environ.get("PLANS", "8"))
    names = sorted({f.split(".")[0] for f in os.listdir(run) if f.endswith(".eager.jsonl")})
    summary = {}
    lines = ["| workload | steps | sigs | keys | capture (actual) | P0 capture | P1 guards | P2 shapes | P3 gcapture | "
             "P3s server-select | P3 confirm=1 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    detail = []
    for name in names:
        rows = load(os.path.join(run, f"{name}.eager.jsonl"))
        n = len(rows)
        res = {"steps": n, "sigs": len({r["sig"] for r in rows}), "keys": len({r["key"] for r in rows}),
               "P0": p0(rows).as_dict(n), "P1": p1(rows).as_dict(n), "P2": p2(rows, plans).as_dict(n),
               "P3": p3(rows, plans).as_dict(n), "P3s": p3(rows, plans, server_select=True).as_dict(n),
               "P3c1": p3(rows, plans, confirm=1).as_dict(n), "stability": stability(rows),
               "eager_ms": round(sorted(r["ms"] for r in rows)[n // 2], 2)}
        cap = os.path.join(run, f"{name}.capture.jsonl")
        if os.path.exists(cap):
            res["actual"] = actual(load(cap))
        summary[name] = res

        def cell(d):
            s = f"{d['replay_pct']:.0f} % (B {d['B']:.2f})"
            if d.get("fail"):
                s += f", {d['fail']} fail"
            if d.get("refused_at") is not None:
                s += f", refused @{d['refused_at']}"
            return s
        act = res.get("actual")
        lines.append(f"| {name} | {n} | {res['sigs']} | {res['keys']} | "
                     f"{(str(act['replay_pct']) + ' %') if act else '-'} | {cell(res['P0'])} | {cell(res['P1'])} | "
                     f"{cell(res['P2'])} | {cell(res['P3'])} | {cell(res['P3s'])} | {cell(res['P3c1'])} |")
        if res["stability"]:
            detail.append(f"\n**{name}**: reads per step and their values (after 10 steps)\n")
            detail.append("| op | where | nth | steps | distinct | flips | top values |")
            detail.append("|---|---|---:|---:|---:|---:|---|")
            for s in res["stability"]:
                detail.append(f"| {s['op']} | `{s['where'][:90]}` | {s['nth']} | {s['steps']} | {s['distinct']} | "
                              f"{s['flips']} | {', '.join(s['values'])} |")
        if act:
            detail.append(f"\n{name}: reflop.capture outcomes: {act['outcomes']}")
    md = "\n".join(lines + detail) + "\n"
    open(os.path.join(run, "summary.md"), "w").write(md)
    json.dump(summary, open(os.path.join(run, "summary.json"), "w"), indent=1)
    print(md)


if __name__ == "__main__":
    main()
