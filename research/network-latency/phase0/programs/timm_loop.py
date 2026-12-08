# SPDX-License-Identifier: Apache-2.0
"""The per-step work of timm's train.py (train_one_epoch), with timm's own library pieces: a timm model,
timm.optim.create_optimizer_v2, timm.utils.NativeScaler (AMP + clipping), timm's cosine scheduler stepped every
update (step_update with the running loss as metric), timm.utils.AverageMeter fed loss.item() every step, and
ModelEmaV2. train.py itself is a script, not part of the package; this keeps its calls and their order."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset

from .common import boundary, loop


def _run(amp: bool, ema: bool):
    def run(dev, tr):
        import timm
        from timm.loss import LabelSmoothingCrossEntropy
        from timm.optim import create_optimizer_v2
        from timm.scheduler import CosineLRScheduler
        from timm.utils import AverageMeter, ModelEmaV2, NativeScaler

        model = timm.create_model("resnet10t", num_classes=10, pretrained=False).to(dev)
        opt = create_optimizer_v2(model, opt="adamw", lr=1e-3, weight_decay=0.05)
        loss_scaler = NativeScaler(device="reflop") if amp else None
        sched = CosineLRScheduler(opt, t_initial=10_000, warmup_t=100, warmup_lr_init=1e-6, t_in_epochs=False)
        # ModelEmaV3 (train.py's default) fails on a reflop device: it makes a torch.Generator on the
        # model's device, which reFLOP does not support (see ../FINDINGS.md). ModelEmaV2 does the same
        # per-step update without one.
        model_ema = ModelEmaV2(model, decay=0.999) if ema else None
        loss_fn = LabelSmoothingCrossEntropy(0.1)
        losses_m = AverageMeter()
        g = torch.Generator().manual_seed(0)
        ds = TensorDataset(torch.randn(32 * 64, 3, 32, 32, generator=g), torch.randint(0, 10, (32 * 64,), generator=g))
        it = iter(DataLoader(ds, batch_size=32, shuffle=True))
        state = {"num_updates": 0}

        def one(i):
            inp, target = next(it)
            inp, target = inp.to(dev), target.to(dev)
            with torch.autocast("reflop", dtype=torch.float16, enabled=amp):
                output = model(inp)
                loss = loss_fn(output, target)
            if loss_scaler is not None:
                loss_scaler(loss, opt, clip_grad=1.0, clip_mode="norm", parameters=model.parameters())
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            opt.zero_grad()
            losses_m.update(loss.item(), inp.size(0))
            state["num_updates"] += 1
            if model_ema is not None:
                model_ema.update(model)
            sched.step_update(num_updates=state["num_updates"], metric=losses_m.avg)
            boundary()
        loop(tr, one)
        return "step"
    return run


VARIANTS = {"amp_ema": _run(True, True), "fp32": _run(False, False)}
VARIANTS["amp_ema"].__doc__ = "--amp --clip-grad 1 --model-ema, AdamW"
VARIANTS["fp32"].__doc__ = "fp32, clip-grad 1, AdamW, no EMA"
