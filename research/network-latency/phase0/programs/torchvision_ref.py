# SPDX-License-Identifier: Apache-2.0
"""The per-step work of torchvision's classification reference (references/classification/train.py,
train_one_epoch), rewritten here with its structure kept: batches from a DataLoader moved to the device each step,
optional AMP with GradScaler and gradient clipping, top-1/top-5 accuracy, and a metric logger that stores Python
floats (loss.item(), acc1.item(), acc5.item()) every step and prints every print_freq steps. The script itself is
not a package; the census runs the same calls."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .common import boundary, loop


def _accuracy(output, target, topk=(1,)):
    """torchvision references/classification/utils.py accuracy(), same computation, except under no_grad: the
    reference uses torch.inference_mode(), which failed on reflop tensors until GH PR #156 (see ../FINDINGS.md)."""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        if target.ndim == 2:
            target = target.max(dim=1)[1]
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target[None])
        res = []
        for k in topk:
            correct_k = correct[:k].flatten().sum(dtype=torch.float32)
            res.append(correct_k * (100.0 / batch_size))
        return res


class _Meter:
    def __init__(self):
        self.total, self.count = 0.0, 0

    def update(self, v, n=1):
        self.total += v * n
        self.count += n


def _run(amp: bool, clip: float | None):
    def run(dev, tr):
        import workloads

        model = workloads.CNN(num_classes=10).to(dev)
        opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("reflop") if amp else None
        g = torch.Generator().manual_seed(0)
        ds = TensorDataset(torch.randn(32 * 64, 3, 32, 32, generator=g), torch.randint(0, 10, (32 * 64,), generator=g))
        it = iter(DataLoader(ds, batch_size=32, shuffle=True))
        meters = {"loss": _Meter(), "acc1": _Meter(), "acc5": _Meter(), "lr": _Meter()}

        def one(i):
            image, target = next(it)
            image, target = image.to(dev, non_blocking=True), target.to(dev, non_blocking=True)
            with torch.autocast("reflop", dtype=torch.float16, enabled=amp):
                output = model(image)
                loss = F.cross_entropy(output, target, label_smoothing=0.1)
            opt.zero_grad()
            if scaler is not None:
                scaler.scale(loss).backward()
                if clip is not None:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                if clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt.step()
            acc1, acc5 = _accuracy(output, target, topk=(1, 5))
            batch_size = image.shape[0]
            meters["loss"].update(loss.item())
            meters["lr"].update(opt.param_groups[0]["lr"])
            meters["acc1"].update(acc1.item(), n=batch_size)
            meters["acc5"].update(acc5.item(), n=batch_size)
            boundary()
        loop(tr, one)
        return "step"
    return run


VARIANTS = {
    "fp32": _run(False, None),
    "amp_clip": _run(True, 1.0),
}
VARIANTS["fp32"].__doc__ = "fp32, no clipping (the script's defaults)"
VARIANTS["amp_clip"].__doc__ = "--amp --clip-grad-norm 1"
