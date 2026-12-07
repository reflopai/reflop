# SPDX-License-Identifier: Apache-2.0
"""Phase 0 sync census: run each program on an in-process reFLOP session and count its blocking round trips.

    PYTHONPATH= <python with torch> census.py                     # every program, each in a fresh process
    <python> census.py --only library_probe                       # one program
    <python> census.py --child library_probe:adamw                # one variant, in this process (used internally)

Each program lives in programs/<name>.py and defines VARIANTS: {variant: fn(dev, tr) -> unit}. A variant builds its
model, warms up (capture records, graphs register), calls tr.begin(), runs its loop calling tr.tick() once per
unit (an optimizer step, a generated token, an environment step), and returns the unit's name. The census then
reads tr.end(): bubbles per unit is B under ../PLAN.md's cost model.

The session is reflop's LocalConnection on the CPU: the client code and the worker code are the real ones, the
network and the sandbox are absent. B does not depend on either (synctrace.py explains why; validate.py checks it
against a daemon behind a delay proxy). Nothing here uses the GPU.

Results go to results/census.json (every variant, its bubbles grouped by source with their stacks) and
results/census.md (the summary table).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PATHS = [os.path.join(ROOT, "client", "python"), os.path.join(ROOT, "server", "worker"),
         os.path.join(ROOT, "benchmark", "live"), HERE]

PROGRAMS = ["basic", "library_probe", "shapes", "torchvision_ref", "timm_loop", "nanogpt_loop", "hf_trainer",
            "hf_generate", "lightning_fit", "rl_reinforce"]


def child(spec: str, remote: bool = False) -> dict:
    sys.path[:0] = PATHS
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import reflop
    import synctrace
    import torch

    synctrace.install()
    prog, variant = spec.split(":", 1)
    mod = importlib.import_module(f"programs.{prog}")
    dev = reflop.device(0) if remote else reflop.device(local="cpu")
    torch.manual_seed(0)
    t = time.perf_counter()
    try:
        unit = mod.VARIANTS[variant](dev, synctrace)
        rep = synctrace.end()
        rep.update(ok=True, unit=unit)
    except Exception as e:  # noqa: BLE001 - recorded as a finding
        rep = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=-8)}
    rep.update(program=prog, variant=variant, seconds=round(time.perf_counter() - t, 1),
               doc=(mod.VARIANTS[variant].__doc__ or "").strip(), torch=torch.__version__)
    return rep


def compact(r: dict) -> dict:
    """Group the bubbles by source (op, reflop entry, request, the 6 innermost callers) with a count, instead of
    one record per bubble; drop local paths from error traces."""
    for key in ("events", "deferred"):
        groups: dict = {}
        for ev in r.pop(key, []) or []:
            callers = [f"{c['file']}:{c['line']} {c['func']}: {c['code']}" for c in ev["callers"][:6]]
            k = json.dumps([ev["op"], ev["entry"], ev["request"], callers])
            g = groups.setdefault(k, {"count": 0, "op": ev["op"], "entry": ev["entry"], "request": ev["request"],
                                      "callers": callers})
            g["count"] += 1
        r[key + "_by_source"] = sorted(groups.values(), key=lambda g: -g["count"])
    if "trace" in r:
        r["trace"] = r["trace"].replace(ROOT + os.sep, "").replace(os.path.expanduser("~"), "~")
    return r


def summary_line(r: dict) -> str:
    if not r["ok"]:
        return f"| {r['program']} | {r['variant']} | failed | | | {r['error'][:120]} |"

    top = r["events_by_source"][:3]
    src = "; ".join(f"{g['count']}x {(g['op'] or g['entry']).replace('aten.', '').replace('.default', '')} at "
                    f"{g['callers'][0].split(': ', 1)[0] if g['callers'] else '(autograd thread)'}" for g in top)
    return (f"| {r['program']} | {r['variant']} | {r['B']:.3g} per {r['unit']} | {r['steps']} | "
            f"{r['requests_per_step']:.3g} | {src} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--child")
    ap.add_argument("--remote", action="store_true", help="with --child: use the paired server (validate.py)")
    ap.add_argument("--only", default="")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()
    if a.child:
        print("CENSUS " + json.dumps(child(a.child, a.remote)))
        return
    sys.path[:0] = PATHS
    progs = [p for p in PROGRAMS if not a.only or p in a.only.split(",")]
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = []
    for prog in progs:
        try:
            variants = list(importlib.import_module(f"programs.{prog}").VARIANTS)
        except Exception as e:  # noqa: BLE001 - a library that is not installed
            out.append({"ok": False, "program": prog, "variant": "*", "error": f"import: {e}"})
            print(summary_line(out[-1]), flush=True)
            continue
        for v in variants:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
                       PYTHONPATH=os.pathsep.join(PATHS))
            p = subprocess.run([a.python, __file__, "--child", f"{prog}:{v}"], capture_output=True, text=True,
                               env=env, timeout=1800, cwd=HERE)
            line = next((ln for ln in p.stdout.splitlines() if ln.startswith("CENSUS ")), None)
            if line is None:
                r = {"ok": False, "program": prog, "variant": v, "error": f"exit {p.returncode}: {p.stderr[-400:]}"}
            else:
                r = compact(json.loads(line[7:]))
            out.append(r)
            print(summary_line(r), flush=True)
    name = "census" if not a.only else "census-" + a.only.replace(",", "-")
    with open(os.path.join(HERE, "results", name + ".json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(HERE, "results", name + ".md"), "w") as f:
        f.write("| Program | Variant | B | Units | Requests/unit | Top sources (count x op at caller) |\n")
        f.write("|---|---|---|---:|---:|---|\n")
        f.writelines(summary_line(r) + "\n" for r in out)


if __name__ == "__main__":
    main()
