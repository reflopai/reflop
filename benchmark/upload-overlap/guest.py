# SPDX-License-Identifier: Apache-2.0
"""The Guest side of the upload-overlap experiment: one JSON line per case.

Run with benchmark/.venv's Python and an environment from lab.Daemon.guest_env() (through a bandwidth-capped
proxy). Each case opens a fresh session and times a captured step that takes a (batch, 1024) float32 input:

    compute_only   the input is uploaded once and reused: the step's time without uploads
    upload_only    a new input is uploaded every step and the step only sums it: the upload's time
    both           a new input every step, and the full step
    both_read1     the same, reading the loss after every step (loss.item())
    both_read1_ahead  the same reads, but the next input is uploaded before reading the loss

    python guest.py --batch-kib 1024 --matmuls 8 --steps 30
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "per-latency"))

import lab  # noqa: E402,F401 - keeps the import path the same as the other benchmarks
import reflop  # noqa: E402
import torch  # noqa: E402

D = 1024
BIG = 4096


def run_case(name: str, batch_kib: int, matmuls: int, steps: int, warmup: int, read_every: int) -> dict:
    dev = reflop.device(0)
    try:
        rows = max(1, batch_kib * 1024 // (D * 4))
        gen = torch.Generator().manual_seed(0)
        inputs = [torch.randn(rows, D, generator=gen) for _ in range(4)]
        m = (torch.randn(BIG, BIG, generator=gen) / BIG ** 0.5).to(dev)
        w = (torch.randn(D, 1, generator=gen) / D ** 0.5).to(dev)
        k = 0 if name == "upload_only" else matmuls

        def step(x):
            y = m
            for _ in range(k):  # resident work, sized to take about as long as the upload
                y = torch.tanh(y @ m)
            return (x @ w).mean() + y.mean()

        fn = reflop.capture(step)
        resident = inputs[0].to(dev)

        def batch(i):
            return resident if name == "compute_only" else inputs[i % len(inputs)].to(dev)

        x = batch(0)
        for i in range(warmup):
            loss = fn(x)
            x = batch(i + 1)
        loss.item()
        t0 = time.perf_counter()
        for i in range(steps):
            if name == "both_read1_ahead":
                loss = fn(x)
                x = batch(i + 1)  # the next upload goes out before this read waits
                loss.item()
                continue
            loss = fn(x)
            if (i + 1) % read_every == 0:
                loss.item()
            x = batch(i + 1)
        loss.item()
        ms = (time.perf_counter() - t0) * 1000 / steps
        return {"case": name, "batch_kib": rows * D * 4 // 1024, "matmuls": k, "ms_per_step": round(ms, 2),
                "read_every": read_every}
    finally:
        rsession = __import__("reflop.session", fromlist=["session"])
        try:
            rsession.by_index(0).close()
        except Exception:  # noqa: BLE001
            pass


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--batch-kib", type=int, default=1024)
    p.add_argument("--matmuls", type=int, default=8)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--cases", default="compute_only,upload_only,both,both_read1,both_read1_ahead")
    a = p.parse_args()
    for name in a.cases.split(","):
        read_every = 1 if name.startswith("both_read1") else 20
        try:
            print(json.dumps(run_case(name, a.batch_kib, a.matmuls, a.steps, a.warmup, read_every)), flush=True)
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"case": name, "error": f"{type(e).__name__}: {e}"}), flush=True)


if __name__ == "__main__":
    main()
