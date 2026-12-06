#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""GH#109: how long the client takes to record an eager training step.

Runs the live suite's workloads (benchmark/live/workloads.py) eagerly with
an in-process CPU worker, so it needs no server and no GPU. "record" is the
step's wall time minus the time spent in flushes (graph building, encoding
and the worker): the client's recording cost. "total" includes the flushes.
Each figure is the median of --repeats runs of --steps steps, each run
ending with one .item().

    python tests/perf/bench_eager_recording.py [mlp:8 attn:32 ...] [--steps N] [--repeats N] [--freeze]

--freeze calls gc.freeze() after the warm-up, as the Guest guide suggests
for large eager models.
"""

from __future__ import annotations

import argparse
import gc
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "client/python"), str(ROOT / "server/worker"), str(ROOT)]
os.environ.setdefault("REFLOP_NO_KEYCHAIN", "1")

import torch  # noqa: E402

DEFAULT = ["mlp:8", "mlp:128", "attn:32", "gpt:8", "cnn:32", "resnet18:8", "lora:32"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workloads", nargs="*", default=DEFAULT, help="name:batch from benchmark/live/workloads.py")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--freeze", action="store_true", help="gc.freeze() after the warm-up")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    import reflop
    from reflop import session as rsession

    from benchmark.live import workloads as W

    in_flush = [0.0]
    flush = rsession.Session.flush

    def timed_flush(self, *args, **kwargs):
        t = time.perf_counter()
        try:
            return flush(self, *args, **kwargs)
        finally:
            in_flush[0] += time.perf_counter() - t

    dev = reflop.device(local="cpu")
    print(f"torch {torch.__version__}, python {sys.version.split()[0]}, {a.threads} threads, "
          f"median of {a.repeats} x {a.steps} steps, in-process CPU worker")
    for spec in a.workloads:
        name, batch = spec.split(":")
        torch.manual_seed(0)
        model = W.build(name).to(dev)
        opt = W.optimizer(model.parameters(), "sgd")
        step = W.make_step(model, opt, W.WORKLOADS[name].loss)
        x, y = W.WORKLOADS[name].batch(int(batch), 0)
        x, y = x.to(dev), y.to(dev)
        for _ in range(5):
            loss = step(x, y)
        loss.item()
        if a.freeze:
            gc.collect()
            gc.freeze()
        rsession.Session.flush = timed_flush
        total, record = [], []
        try:
            for _ in range(a.repeats):
                in_flush[0] = 0.0
                t = time.perf_counter()
                for _ in range(a.steps):
                    loss = step(x, y)
                loss.item()
                wall = time.perf_counter() - t
                total.append(wall / a.steps * 1e3)
                record.append((wall - in_flush[0]) / a.steps * 1e3)
        finally:
            rsession.Session.flush = flush
        print(f"{spec:12} record {statistics.median(record):8.3f} ms/step (min {min(record):.3f})   "
              f"total {statistics.median(total):8.3f} ms/step", flush=True)
        if a.freeze:
            gc.unfreeze()
        del model, opt, step, x, y, loss
        gc.collect()


if __name__ == "__main__":
    main()
