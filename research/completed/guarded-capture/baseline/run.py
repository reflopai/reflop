# SPDX-License-Identifier: Apache-2.0
"""Run the baseline probe: each workload in its own process, eagerly (every step's key) and under reflop.capture
(what it did on each call). Writes one JSON line per step to results/<run>/<workload>.<mode>.jsonl.

    PYTHONPATH=server/worker benchmark/.venv/bin/python research/completed/guarded-capture/baseline/run.py --steps 1000
    ... run.py --only llm_pad_longest --steps 200

In-process worker on the CPU (no GPU, no network): keys and outcomes do not depend on either.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def one(name: str, mode: str, steps: int, path: str) -> None:
    sys.path.insert(0, HERE)
    import probe
    import torch
    from torch.utils._pytree import tree_map
    from workloads import WORKLOADS

    torch.set_num_threads(4)
    dev = probe.device("cpu")
    step, data = WORKLOADS[name](dev, steps)
    move = lambda a: tree_map(lambda t: t.to(dev) if isinstance(t, torch.Tensor) else t, a)  # noqa: E731
    runner = probe.CapturedRunner(step) if mode == "capture" else None
    with probe.Probe() as p, open(path, "w") as f:
        for i, args in enumerate(data):
            args = move(args)
            if runner is None:
                _, st = p.call(step, args)
            else:
                _, st = runner(p, args)
            f.write(json.dumps({"i": i, "sig": repr(st.sig), "segments": st.segments, "reads": st.reads, "flushes": st.flushes,
                                "outcome": st.outcome, "ms": round(st.ms, 3)}, default=repr) + "\n")
    import reflop

    reflop.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--capture-steps", type=int, default=None, help="steps under reflop.capture (default: --steps)")
    ap.add_argument("--only", default="")
    ap.add_argument("--modes", default="eager,capture")
    ap.add_argument("--out", default="")
    ap.add_argument("--child", nargs=3, metavar=("WORKLOAD", "MODE", "PATH"))
    a = ap.parse_args()
    if a.child:
        name, mode, path = a.child
        one(name, mode, a.steps, path)
        return
    sys.path.insert(0, HERE)
    from workloads import WORKLOADS

    out = a.out or os.path.join(HERE, "results", time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    names = [n for n in WORKLOADS if not a.only or n in a.only.split(",")]
    for name in names:
        for mode in a.modes.split(","):
            steps = a.steps if mode == "eager" else (a.capture_steps or a.steps)
            path = os.path.join(out, f"{name}.{mode}.jsonl")
            t0 = time.time()
            r = subprocess.run([sys.executable, __file__, "--steps", str(steps), "--child", name, mode, path],
                               capture_output=True, text=True)
            status = "ok" if r.returncode == 0 else f"FAILED ({r.returncode})"
            print(f"{name:20s} {mode:8s} {steps:5d} steps {time.time() - t0:6.1f} s {status}", flush=True)
            if r.returncode:
                with open(path + ".err", "w") as f:
                    f.write(r.stderr[-20000:])
                print(r.stderr[-1500:], flush=True)
    print(out)


if __name__ == "__main__":
    main()
