# SPDX-License-Identifier: Apache-2.0
"""Small models and loop helpers shared by the census programs."""

from __future__ import annotations

import reflop
import torch
from torch import nn

WARMUP = 4
STEPS = 40


def mlp(dev, d_in=64, h=128, n_cls=10):
    return nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, n_cls)).to(dev)


def cls_batch(dev, n=32, d_in=64, n_cls=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d_in, generator=g)
    y = torch.randint(0, n_cls, (n,), generator=g)
    return (x.to(dev), y.to(dev)) if dev is not None else (x, y)


def gpt(dev, vocab=96, T=32, d=64, heads=4, layers=2):
    import workloads

    return workloads.GPT(vocab=vocab, T=T, d=d, heads=heads, layers=layers).to(dev)


def boundary():
    """What an eager reFLOP loop does after each step (GUEST_GUIDE: keeps traces step-aligned)."""
    reflop.step_boundary()


def loop(tr, step, n=STEPS, warmup=WARMUP):
    """warm-up, then n counted units; `step(i)` runs unit i."""
    for i in range(warmup):
        step(-1 - i)
    reflop.synchronize()
    tr.begin()
    for i in range(n):
        step(i)
        tr.tick()
