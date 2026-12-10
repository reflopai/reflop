# SPDX-License-Identifier: Apache-2.0
"""X7 timing (gate X7-4): benchmark/llm-lora on the in-process CUDA worker, three variants of the same step.

- eager: `--mode eager --packed-check` (transformers unpatched, as a Guest runs it today);
- capture: `--mode capture` with transformers' packed-sequence check patched out (train.py's default): the upper
  bound, what reflop.capture reaches when the step has no read;
- gcapture: `--mode capture --packed-check` under the spike's gcapture (train_g.py): unpatched, the read guarded.

Fresh process per run, variants in a shuffled order each round, 20 warm-up steps, then `--repeats` x `--steps`.
REFLOP_LOCAL=cuda (the worker runs in the client's process: no network, no sandbox), attention fixed to reflop.sdpa
for both capture variants (REFLOP_CAPTURE_ATTENTION=op: no ADR-072 trial in the timed window).

    PYTHONPATH=server/worker systemd-run --user --scope -p MemoryMax=24G --quiet --collect -- \\
      benchmark/.venv/bin/python research/completed/guarded-capture/x7/bench.py --out research/completed/guarded-capture/x7/results/bench
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
TRAIN = os.path.join(ROOT, "benchmark", "llm-lora", "train.py")
TRAIN_G = os.path.join(HERE, "train_g.py")

CASES = [  # (label, train.py arguments)
    ("qwen2.5-0.5b lora", ["--model", "Qwen/Qwen2.5-0.5B", "--method", "lora"]),
    ("qwen2.5-0.5b full b2", ["--model", "Qwen/Qwen2.5-0.5B", "--method", "full", "--batch", "2"]),
    ("qwen2.5-1.5b lora", ["--model", "Qwen/Qwen2.5-1.5B", "--method", "lora"]),
]
VARIANTS = {
    "eager": (TRAIN, ["--mode", "eager", "--packed-check"]),
    "capture": (TRAIN, ["--mode", "capture"]),
    "gcapture": (TRAIN_G, ["--mode", "capture", "--packed-check"]),
}


def gpu_busy() -> bool:
    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True,
                       text=True)
    return bool(r.stdout.strip())


def run(script: str, args: list[str]) -> tuple[dict, dict | None]:
    env = dict(os.environ, HF_HUB_OFFLINE="1", REFLOP_LOCAL="cuda", REFLOP_CAPTURE_ATTENTION="op")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [os.path.join(ROOT, "server", "worker"), env.get("PYTHONPATH")]))
    r = subprocess.run([sys.executable, script, "--backend", "reflop", "--trace-steps", "0", *args],
                       capture_output=True, text=True, env=env)
    rows = [json.loads(line) for line in r.stdout.splitlines() if line.startswith("{")]
    steps = [x for x in rows if x.get("kind") == "steps"]
    if r.returncode or not steps:
        raise RuntimeError(f"train.py failed: {r.stderr[-3000:]}")
    g = [x for x in rows if x.get("kind") == "gcapture"]
    return steps[-1], (g[-1] if g else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--read-every", default="10")
    ap.add_argument("--only", default="")
    ap.add_argument("--variants", default="eager,capture,gcapture")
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
        for rnd in range(a.rounds):
            order = a.variants.split(",")
            rng.shuffle(order)
            for v in order:
                script, extra = VARIANTS[v]
                row, g = run(script, [*args, *extra, "--steps", str(a.steps), "--repeats", str(a.repeats),
                                      "--warmup", str(a.warmup), "--read-every", a.read_every])
                row.update(case=label, variant=v, round=rnd, gcapture=g)
                raw.write(json.dumps(row) + "\n")
                raw.flush()
                results.setdefault((label, v), []).extend(row["repeats"])
                print(f"{label:22s} {v:8s} round {rnd}: {row['ms_per_step']} ms {row['repeats']} "
                      f"replays={row.get('replays')} {g or ''}", flush=True)
    lines = ["| case | eager ms | capture, patched (upper bound) | gcapture, unpatched | gcapture vs capture | "
             "gcapture vs eager |", "|---|---:|---:|---:|---:|---:|"]
    for label, _ in CASES:
        r = {v: results.get((label, v)) for v in VARIANTS}
        if not all(r.values()):
            continue
        m = {v: statistics.median(x) for v, x in r.items()}
        fmt = lambda v, m=m, r=r: f"{m[v]:.1f} ({min(r[v]):.1f}-{max(r[v]):.1f})"  # noqa: E731
        lines.append(f"| {label} | {fmt('eager')} | {fmt('capture')} | {fmt('gcapture')} | "
                     f"{100 * (m['gcapture'] - m['capture']) / m['capture']:+.1f} % | "
                     f"{m['eager'] / m['gcapture']:.2f}x faster |")
    md = "\n".join(lines) + "\n"
    open(os.path.join(a.out, "summary.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
