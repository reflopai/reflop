# SPDX-License-Identifier: Apache-2.0
"""One common training-loop feature at a time, in a loop that never reads a value itself: every bubble counted
here comes from the feature (a library reading quietly, or control flow on a tensor). Eager steps with
reflop.step_boundary(), as library code (Trainer, Lightning) runs them."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .common import boundary, cls_batch, loop, mlp


def _probe(make_opt=None, *, scaler=False, autocast=False, after_backward=None, after_step=None, sched=None):
    def run(dev, tr):
        m = mlp(dev)
        opt = make_opt(m.parameters()) if make_opt else torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9)
        x, y = cls_batch(dev)
        sc = torch.amp.GradScaler("reflop") if scaler else None
        s = sched(opt) if sched else None

        def one(i):
            opt.zero_grad(set_to_none=True)
            if autocast:
                with torch.autocast("reflop", dtype=torch.float16):
                    loss = F.cross_entropy(m(x), y)
            else:
                loss = F.cross_entropy(m(x), y)
            if sc is not None:
                sc.scale(loss).backward()
                if after_backward:
                    sc.unscale_(opt)
                    after_backward(m, loss)
                sc.step(opt)
                sc.update()
            else:
                loss.backward()
                if after_backward:
                    after_backward(m, loss)
                opt.step()
            if s is not None:
                if isinstance(s, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    s.step(loss)
                else:
                    s.step()
            if after_step:
                after_step(loss)
            boundary()
        loop(tr, one)
        return "step"
    return run


def _doc(fn, text):
    fn.__doc__ = text
    return fn


def _clip(**kw):
    return lambda m, loss: torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, **kw)


def _clip_logged(m, loss):
    n = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    float(n)  # a loop that logs the grad norm each step


def _nan_guard(loss):
    if not torch.isfinite(loss):
        raise FloatingPointError("loss is not finite")


def _nan_guard_any(loss):
    if torch.isnan(loss) or torch.isinf(loss):
        raise FloatingPointError("loss is not finite")


class _Meter:
    """The usual AverageMeter: keeps a Python float sum."""

    def __init__(self):
        self.sum, self.n = 0.0, 0

    def update(self, v, n=1):
        self.sum += v * n
        self.n += n


_meter = _Meter()

VARIANTS = {
    "sgd_momentum": _doc(_probe(), "SGD with momentum: the control (no feature)"),
    "adam": _doc(_probe(lambda p: torch.optim.Adam(p, lr=1e-3)), "torch.optim.Adam, default implementation"),
    "adamw": _doc(_probe(lambda p: torch.optim.AdamW(p, lr=1e-3)), "torch.optim.AdamW, default implementation"),
    "adamw_fused": _doc(_probe(lambda p: torch.optim.AdamW(p, lr=1e-3, fused=True)), "AdamW(fused=True)"),
    "adamw_foreach": _doc(_probe(lambda p: torch.optim.AdamW(p, lr=1e-3, foreach=True)), "AdamW(foreach=True)"),
    "gradscaler_sgd": _doc(_probe(scaler=True, autocast=True), "autocast fp16 + GradScaler, SGD (not fused)"),
    "gradscaler_adamw": _doc(_probe(lambda p: torch.optim.AdamW(p, lr=1e-3), scaler=True, autocast=True),
                             "autocast fp16 + GradScaler, AdamW default"),
    "gradscaler_adamw_fused": _doc(_probe(lambda p: torch.optim.AdamW(p, lr=1e-3, fused=True), scaler=True,
                                          autocast=True), "autocast fp16 + GradScaler, AdamW(fused=True)"),
    "gradscaler_clip": _doc(_probe(scaler=True, autocast=True, after_backward=_clip()),
                            "GradScaler with unscale_ + clip_grad_norm_ (the documented AMP clipping recipe)"),
    "clip_grad_norm": _doc(_probe(after_backward=_clip()), "clip_grad_norm_(max_norm=1.0), defaults"),
    "clip_grad_norm_nonfinite_error": _doc(_probe(after_backward=_clip(error_if_nonfinite=True)),
                                           "clip_grad_norm_(error_if_nonfinite=True)"),
    "clip_grad_norm_logged": _doc(_probe(after_backward=_clip_logged), "clip_grad_norm_, norm logged every step"),
    "clip_grad_value": _doc(_probe(after_backward=lambda m, loss: torch.nn.utils.clip_grad_value_(m.parameters(), 1.0)),
                            "clip_grad_value_"),
    "nan_guard_isfinite": _doc(_probe(after_step=_nan_guard), "if not torch.isfinite(loss): raise"),
    "nan_guard_isnan_or_isinf": _doc(_probe(after_step=_nan_guard_any),
                                     "if torch.isnan(loss) or torch.isinf(loss): raise"),
    "meter_item": _doc(_probe(after_step=lambda loss: _meter.update(loss.item(), 32)),
                       "AverageMeter.update(loss.item()) every step (timm, torchvision references)"),
    "sched_onecycle": _doc(_probe(sched=lambda o: torch.optim.lr_scheduler.OneCycleLR(o, 0.1, total_steps=10_000)),
                           "OneCycleLR.step() every step"),
    "sched_cosine_warm": _doc(_probe(sched=lambda o: torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(o, 10)),
                              "CosineAnnealingWarmRestarts.step() every step"),
    "sched_plateau_each_step": _doc(_probe(sched=lambda o: torch.optim.lr_scheduler.ReduceLROnPlateau(o)),
                                    "ReduceLROnPlateau.step(loss) every step (normally once per epoch)"),
    "lambda_lr_math": _doc(_probe(sched=lambda o: torch.optim.lr_scheduler.LambdaLR(
        o, lambda s: 0.5 * (1 + math.cos(math.pi * s / 10_000)))), "LambdaLR with a Python cosine"),
}
