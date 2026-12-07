# SPDX-License-Identifier: Apache-2.0
"""The benchmark's own loop (benchmark/per-latency/loop.py), as a check that the census counts what the cost model
measured: B = 1 when the loss is read every step, 1/20 every 20 steps, 0 with reflop.fetch_async."""

from __future__ import annotations

import reflop
import torch
import torch.nn.functional as F

from .common import boundary, cls_batch, loop, mlp


def _setup(dev, capture):
    m = mlp(dev)
    opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9)
    x, y = cls_batch(dev)

    def step():
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(m(x), y)
        loss.backward()
        opt.step()
        return loss

    if capture:
        return reflop.capture(step), x, y
    def eager():
        loss = step()
        boundary()
        return loss
    return eager, x, y


def _reads(every, capture):
    def run(dev, tr):
        f, _, _ = _setup(dev, capture)

        def one(i):
            loss = f()
            if i < 0 or (i + 1) % every == 0:
                loss.item()
        loop(tr, one)
        return "step"
    run.__doc__ = f"{'captured' if capture else 'eager'} step, loss.item() every {every} step(s)"
    return run


def fetch_async_lag1(dev, tr):
    """captured step; the loss is read with reflop.fetch_async and looked at one step later"""
    f, _, _ = _setup(dev, True)
    pending = []

    def one(i):
        loss = f()
        pending.append(reflop.fetch_async(loss))
        if len(pending) > 1:
            pending.pop(0).result()
    loop(tr, one)
    return "step"


VARIANTS = {
    "eager_read_every_step": _reads(1, False),
    "capture_read_every_step": _reads(1, True),
    "capture_read_every_20": _reads(20, True),
    "capture_fetch_async": fetch_async_lag1,
}
