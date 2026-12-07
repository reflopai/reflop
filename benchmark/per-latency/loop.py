# SPDX-License-Identifier: Apache-2.0
"""The timed training loop shared by the native and the reFLOP runs (pure torch).

One case = one model, one optimizer (SGD with momentum, as the live suite's b01/b02), one resident batch, and a
host read of the loss (`loss.item()`) every `sync_every` steps:

  sync_every=20  b01's method: the loss is read once per 20 steps (one round trip per 20 steps)
  sync_every=1   a loop that reads (logs) its loss after every step (one round trip per step)
  sync_every=100 a loop that reads its loss rarely: the steady, pipelined throughput (windows of 100 steps)

warm-up steps (ending with a read), then `repeats` windows of max(`steps`, `sync_every`) steps; ms/step is the median window mean.
Native runs read the loss the same way (`.item()` waits for the GPU and copies 4 bytes back).
"""

from __future__ import annotations

import time


def timed(step, x, y, *, warmup: int, steps: int, repeats: int, sync_every: int, probe=None) -> dict:
    """probe("start") / probe("end"), if given, are called around the timed windows (after the warm-up), and
    probe("split") between two windows."""
    loss = None
    for _ in range(warmup):
        loss = step(x, y)
    if loss is not None:
        loss.item()
    steps = max(steps, sync_every)
    reps, wait = [], []
    if probe is not None:
        probe("start")
    for k in range(repeats):
        if k and probe is not None:
            probe("split")
        t = time.perf_counter()
        w = 0.0
        for i in range(1, steps + 1):
            loss = step(x, y)
            if i % sync_every == 0 or i == steps:
                s = time.perf_counter()
                v = loss.item()
                w += time.perf_counter() - s
        dt = time.perf_counter() - t
        reps.append(dt / steps * 1000)
        wait.append(w / steps * 1000)
    if probe is not None:
        probe("end")
    order = sorted(range(repeats), key=lambda k: reps[k])
    mid = order[len(order) // 2]
    return {"ms_per_step": reps[mid], "ms_reps": reps, "ms_read_per_step": wait[mid], "final_loss": float(v)}
