# SPDX-License-Identifier: Apache-2.0
"""X2 part B: what a guard costs next to the GPU, measured natively (no reFLOP).

A guard on the worker is a device-to-host read partway through the step: the host stops queueing kernels until the
GPU has caught up. Native PyTorch pays the same stall at the same place when transformers' packed-sequence check
runs, so `benchmark/llm-lora/train.py --backend cuda` with `--packed-check` (the guard) against without it (the
check replaced by its answer) is the guard's own cost, with nothing about the network.

Variants alternate per round (A, B, B, A, ...), each a fresh process. Needs an idle GPU.

    systemd-run --user --scope -p MemoryMax=24G benchmark/.venv/bin/python \\
        research/completed/guarded-capture/baseline/guardcost.py --rounds 3 --out research/completed/guarded-capture/baseline/results/x2b
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
TRAIN = os.path.join(ROOT, "benchmark", "llm-lora", "train.py")

CASES = [  # (label, train.py arguments)
    ("qwen2.5-0.5b lora", ["--model", "Qwen/Qwen2.5-0.5B", "--method", "lora"]),
    ("qwen2.5-0.5b full b2", ["--model", "Qwen/Qwen2.5-0.5B", "--method", "full", "--batch", "2"]),
    ("qwen2.5-1.5b lora", ["--model", "Qwen/Qwen2.5-1.5B", "--method", "lora"]),
]


def gpu_busy() -> bool:
    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True,
                       text=True)
    return bool(r.stdout.strip())


def run(args: list[str]) -> dict:
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    r = subprocess.run([sys.executable, TRAIN, "--backend", "cuda", *args], capture_output=True, text=True, env=env)
    rows = [json.loads(line) for line in r.stdout.splitlines() if line.startswith("{")]
    steps = [x for x in rows if x.get("kind") == "steps"]
    if r.returncode or not steps:
        raise RuntimeError(f"train.py failed: {r.stderr[-2000:]}")
    return steps[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--read-every", default="20,1")
    ap.add_argument("--only", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if gpu_busy() and not a.force:
        sys.exit("the GPU is in use; stop and ask (AGENTS.md section 3), or pass --force")
    os.makedirs(a.out, exist_ok=True)
    raw = open(os.path.join(a.out, "raw.jsonl"), "a")
    rng = random.Random(0)
    results: dict = {}
    for label, args in CASES:
        if a.only and a.only not in label:
            continue
        for every in a.read_every.split(","):
            for rnd in range(a.rounds):
                order = [False, True]
                rng.shuffle(order)  # shuffled per round (PERFORMANCE.md: fixed order faked a regression)
                for guard in order:
                    extra = ["--packed-check"] if guard else []
                    row = run([*args, "--steps", str(a.steps), "--repeats", str(a.repeats), "--warmup", "3",
                               "--read-every", every, *extra])
                    row.update(case=label, guard=guard, round=rnd)
                    raw.write(json.dumps(row) + "\n")
                    raw.flush()
                    results.setdefault((label, every, guard), []).extend(row["repeats"])
                    print(f"{label:22s} read/{every:>2s} guard={guard!s:5s} round {rnd}: {row['ms_per_step']} ms "
                          f"{row['repeats']}", flush=True)
    lines = ["| case | read every | no guard ms (median, min-max) | guard ms | cost |", "|---|---:|---:|---:|---:|"]
    for (label, every, guard), reps in sorted(results.items()):
        if guard:
            continue
        g = results.get((label, every, True))
        if not g:
            continue
        a0, a1 = statistics.median(reps), statistics.median(g)
        lines.append(f"| {label} | {every} | {a0:.1f} ({min(reps):.1f}-{max(reps):.1f}) | {a1:.1f} "
                     f"({min(g):.1f}-{max(g):.1f}) | {100 * (a1 - a0) / a0:+.2f} % |")
    md = "\n".join(lines) + "\n"
    open(os.path.join(a.out, "summary.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
