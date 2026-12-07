# SPDX-License-Identifier: Apache-2.0
"""The training loop of nanoGPT's train.py, ported to a reFLOP device the way its configuration allows (`device`
set to the reFLOP device), rewritten with its structure kept: get_batch samples random windows on the CPU and moves
them to the device, gradient accumulation with the next batch fetched while the step runs, GradScaler enabled only
for float16, unscale + clip_grad_norm_(1.0), a Python cosine learning rate, loss.item() every log_interval
iterations, and estimate_loss() every eval_interval iterations (eval_iters forward passes, each read with
.item()). The model is the live suite's small GPT."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .common import boundary, gpt, loop

BLOCK = 32
BATCH = 8
VOCAB = 96


def _run(dtype, accum, log_interval, eval_interval, eval_iters):
    def run(dev, tr):
        model = gpt(dev, vocab=VOCAB, T=BLOCK)
        # configure_optimizers: fused AdamW only when device_type == 'cuda', which a reflop device is not.
        decay = [p for p in model.parameters() if p.dim() >= 2]
        no_decay = [p for p in model.parameters() if p.dim() < 2]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                                lr=6e-4, betas=(0.9, 0.95))
        scaler = torch.amp.GradScaler("reflop", enabled=(dtype == torch.float16))
        g = torch.Generator().manual_seed(0)
        data = torch.randint(0, VOCAB, (100_000,), generator=g)

        def get_batch():
            ix = torch.randint(len(data) - BLOCK, (BATCH,), generator=g)
            x = torch.stack([data[i:i + BLOCK] for i in ix])
            y = torch.stack([data[i + 1:i + 1 + BLOCK] for i in ix])
            return x.to(dev), y.to(dev)

        def loss_of(x, y):
            with torch.autocast("reflop", dtype=dtype):
                logits = model(x)
                return F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-1)

        @torch.no_grad()
        def estimate_loss():
            model.eval()
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                losses[k] = loss_of(*get_batch()).item()
            model.train()
            return losses.mean()

        def get_lr(it):
            if it < 100:
                return 6e-4 * (it + 1) / 101
            ratio = (it - 100) / (5000 - 100)
            return 6e-5 + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (6e-4 - 6e-5)

        X, Y = get_batch()
        state = {"iter": 0}

        def one(i):
            nonlocal X, Y
            it = state["iter"]
            lr = get_lr(it)
            for pg in opt.param_groups:
                pg["lr"] = lr
            if eval_interval and it % eval_interval == 0 and i >= 0:
                estimate_loss()
            for _ in range(accum):
                loss = loss_of(X, Y) / accum
                X, Y = get_batch()
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if it % log_interval == 0:
                loss.item() * accum
            state["iter"] += 1
            boundary()
        loop(tr, one, n=40)
        return "iteration"
    return run


VARIANTS = {
    "bf16_log10": _run(torch.bfloat16, 4, 10, 0, 0),
    "fp16_log10": _run(torch.float16, 4, 10, 0, 0),
    "bf16_log1": _run(torch.bfloat16, 4, 1, 0, 0),
    "bf16_eval20x10": _run(torch.bfloat16, 4, 10, 20, 10),
}
VARIANTS["bf16_log10"].__doc__ = "bfloat16 (scaler disabled), 4 micro-steps, log every 10 iterations"
VARIANTS["fp16_log10"].__doc__ = "float16 (GradScaler on), 4 micro-steps, log every 10 iterations"
VARIANTS["bf16_log1"].__doc__ = "bfloat16, log every iteration (log_interval=1, as in the Shakespeare config)"
VARIANTS["bf16_eval20x10"].__doc__ = "bfloat16, log every 10, estimate_loss every 20 iterations with eval_iters=10"
