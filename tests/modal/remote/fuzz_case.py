# SPDX-License-Identifier: Apache-2.0
"""Pin down a graph-fuzz failure on CUDA (run in the Owner Sandbox by the fuzzcase stage).

    fuzz_case.py <src> <out_dir> <seed>:<case> [...]

For each seed:case, in fresh child processes, with the source tree's fuzz harness:
  chain_blocking  cases 0..case of the seed in one process with CUDA_LAUNCH_BLOCKING=1, stopping at the
                  first failure, so the failing case and op are the ones that faulted, not the ones that noticed
  chain           the same without launch blocking (the fuzzer's own conditions: does it reproduce?)
  alone           only the failing case, three times
For the case that failed it writes the replay file (<out_dir>/seed<S>-case<I>.bin) and a JSON line with the graph
(op names, input metas, node arguments) and the traceback. Prints one JSON object.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import traceback
from pathlib import Path


def describe(c, OPS) -> dict:
    g = c.graph
    info = {"kind": c.kind}
    if g is not None:
        info["inputs"] = [{"kind": gi.kind, "dtype": gi.meta.dtype, "shape": list(gi.meta.shape),
                           "rest": str(gi).replace("\n", " ")[:400]} for gi in g.inputs]
        info["nodes"] = [{"op": OPS[n.op_id].name if n.op_id in OPS else n.op_id,
                          "node": str(n).replace("\n", " ")[:1500]} for n in g.nodes]
        info["outputs"] = [str(o).replace("\n", " ") for o in g.outputs]
        info["output_kinds"] = list(c.outputs)
        info["sources"] = [(repr(getattr(s, "shape", s))[:120] + " " + str(getattr(s, "dtype", "")) +
                            (" values=" + str(s.reshape(-1)[:16].tolist()) if hasattr(s, "reshape") and
                             not s.dtype.is_floating_point and not s.dtype.is_complex else ""))
                           for s in c.inputs]
    return info


def child(src: str, out: str, seed: int, start: int, end: int, only: str = "") -> None:
    sys.path[:0] = [f"{src}/tests/security/fuzz", f"{src}/tests/security/corpus", f"{src}/client/python",
                    f"{src}/server/worker"]
    from fuzzrun import frames, run_frames, save
    from graphgen import case, make_session
    from reflop_worker.ops_generated import OPS

    sess = make_session("cuda")
    tbs: list[str] = []
    orig = sess.handle

    def handle(req, cb):
        try:
            return orig(req, cb)
        except Exception:
            tbs.append(traceback.format_exc()[-6000:])
            raise

    sess.handle = handle
    order = [int(x) for x in only.split(",")] if only else range(start, end)
    for i in order:
        c = case(seed, i, sess)
        if only:
            sent: list = []
            orig_h = sess.handle

            def spy(req, cb, _sent=sent, _h=orig_h):
                return _h(req, lambda r: (_sent.append(str(r).replace("\n", " ")[:600]), cb(r)))

            sess.handle = spy
            findings = run_frames(sess, frames(c))
            sess.handle = orig_h
            print("CASE " + json.dumps({"case": i, "findings": findings, "responses": sent, **describe(c, OPS)}),
                  flush=True)
        else:
            findings = run_frames(sess, frames(c))
        if findings:
            g = c.graph
            info = {"failed_case": i, "kind": c.kind, "findings": findings, "traceback": tbs[-1:] or None}
            if g is not None:
                info["inputs"] = [{"kind": gi.kind, "dtype": gi.meta.dtype, "shape": list(gi.meta.shape),
                                   "rest": str(gi).replace("\n", " ")[:400]} for gi in g.inputs]
                info["nodes"] = [{"op": OPS[n.op_id].name if n.op_id in OPS else n.op_id,
                                  "node": str(n).replace("\n", " ")[:1500]} for n in g.nodes]
                info["outputs"] = [str(o).replace("\n", " ") for o in g.outputs]
                info["sources"] = [repr(getattr(s, "shape", s))[:120] + " " + str(getattr(s, "dtype", ""))
                                   + " stride=" + str(s.stride() if hasattr(s, "stride") else "")
                                   for s in c.inputs]
            save(c, Path(out) / f"seed{seed}-case{i}.bin")
            print("RESULT " + json.dumps(info), flush=True)
            return
    print("RESULT " + json.dumps({"failed_case": None}), flush=True)


def run(src: str, out: str, seed: int, start: int, end: int, blocking: bool, only: str = "") -> dict:
    env = dict(os.environ, REFLOP_FUZZ_DEVICE="cuda", PYTHONWARNINGS="ignore")
    if blocking:
        env["CUDA_LAUNCH_BLOCKING"] = "1"
    p = subprocess.run([sys.executable, __file__, "child", src, out, str(seed), str(start), str(end), only],
                       env=env, capture_output=True, text=True, timeout=1500)
    cases = [json.loads(line[5:]) for line in p.stdout.splitlines() if line.startswith("CASE ")]
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            r = json.loads(line[7:])
            if cases:
                r["cases"] = cases
            return r
    return {"rc": p.returncode, "stderr": p.stderr[-3000:], "cases": cases}


def bisect(src: str, out: str, seed: int, t: int) -> dict:
    """The latest earlier case k that the fault at case t needs: cases k..t fail, k+1..t do not. Then k and t
    alone, as a pair, with every response."""
    def fails(k: int) -> bool:
        return run(src, out, seed, k, t + 1, True).get("failed_case") == t

    log = []
    lo, hi = 0, t  # fails(lo) is known; fails(hi) (t alone) is known not to
    while hi - lo > 1:
        mid = (lo + hi) // 2
        f = fails(mid)
        log.append([mid, f])
        lo, hi = (mid, hi) if f else (lo, mid)
    pair = run(src, out, seed, 0, 0, True, only=f"{lo},{t}")
    return {"needed_case": lo, "steps": log, "pair": pair}


def main() -> None:
    if sys.argv[1] == "child":
        _, _, src, out, seed, start, end, only = sys.argv
        child(src, out, int(seed), int(start), int(end), only)
        return
    src, out, specs = sys.argv[1], sys.argv[2], sys.argv[3:]
    Path(out).mkdir(parents=True, exist_ok=True)
    res = {}
    if os.environ.get("FUZZCASE_BISECT"):
        for spec in specs:
            seed, idx = map(int, spec.split(":"))
            res[spec] = bisect(src, out, seed, idx)
        print(json.dumps(res))
        return
    for spec in specs:
        seed, idx = map(int, spec.split(":"))
        r = {"chain_blocking": run(src, out, seed, 0, idx + 1, True)}
        r["chain"] = run(src, out, seed, 0, idx + 1, False)
        first = r["chain_blocking"].get("failed_case")
        target = first if first is not None else idx
        r["alone"] = [run(src, out, seed, target, target + 1, b) for b in (False, False, True)]
        res[spec] = r
    print(json.dumps(res))


if __name__ == "__main__":
    main()
