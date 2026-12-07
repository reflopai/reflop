# SPDX-License-Identifier: Apache-2.0
"""Data-dependent shapes and other reads that ordinary tensor code makes without saying so. Each variant adds one
pattern to an eager training step that otherwise reads nothing."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .common import boundary, cls_batch, gpt, loop, mlp


def _cls(extra):
    def run(dev, tr):
        m = mlp(dev)
        opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9)
        x, y = cls_batch(dev)

        def one(i):
            opt.zero_grad(set_to_none=True)
            out = m(x)
            loss = extra(out, x, y)
            loss.backward()
            opt.step()
            boundary()
        loop(tr, one)
        return "step"
    return run


def _doc(fn, text):
    fn.__doc__ = text
    return fn


def _plain(out, x, y):
    return F.cross_entropy(out, y)


def _bool_mask(out, x, y):
    keep = y != 0                      # e.g. drop a padding class
    return F.cross_entropy(out[keep], y[keep])


def _ignore_index(out, x, y):
    return F.cross_entropy(out, y, ignore_index=0)  # the same loss without a data-dependent shape


def _masked_select(out, x, y):
    return out.masked_select(out > 0).sum() * 0 + F.cross_entropy(out, y)


def _nonzero(out, x, y):
    idx = torch.nonzero(y > 4).squeeze(1)
    return F.cross_entropy(out.index_select(0, idx), y.index_select(0, idx))


def _unique(out, x, y):
    u = torch.unique(y)
    return F.cross_entropy(out, y) + out[:, u].sum() * 0


def _where_mask(out, x, y):
    w = torch.where(y != 0, 1.0, 0.0)
    return (F.cross_entropy(out, y, reduction="none") * w).sum() / w.sum().clamp_min(1)


def _accuracy_sum_item(out, x, y):
    (out.argmax(1) == y).sum().item()
    return F.cross_entropy(out, y)


def _accuracy_tensor(out, x, y):
    _accuracy_tensor.acc = (out.argmax(1) == y).sum()  # kept on the device, read later
    return F.cross_entropy(out, y)


def _mlm(dev, tr):
    """masked-LM loss as BERT-style code writes it: logits[mask] with a random 15% mask"""
    m = gpt(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(0, 96, (8, 32), generator=g).to(dev)

    def one(i):
        opt.zero_grad(set_to_none=True)
        mask = torch.rand(idx.shape, device=dev) < 0.15
        logits = m(idx)
        loss = F.cross_entropy(logits[mask], idx[mask])
        loss.backward()
        opt.step()
        boundary()
    loop(tr, one)
    return "step"


VARIANTS = {
    "control": _doc(_cls(_plain), "cross-entropy, nothing else"),
    "bool_mask_index": _doc(_cls(_bool_mask), "out[mask], y[mask] (boolean-mask indexing)"),
    "ignore_index": _doc(_cls(_ignore_index), "the same loss with ignore_index: no data-dependent shape"),
    "masked_select": _doc(_cls(_masked_select), "masked_select"),
    "nonzero": _doc(_cls(_nonzero), "torch.nonzero + index_select"),
    "unique": _doc(_cls(_unique), "torch.unique"),
    "where_weights": _doc(_cls(_where_mask), "torch.where weights: no data-dependent shape"),
    "accuracy_item": _doc(_cls(_accuracy_sum_item), "(pred == y).sum().item() every step"),
    "accuracy_on_device": _doc(_cls(_accuracy_tensor), "(pred == y).sum() kept on the device"),
    "mlm_bool_mask": _mlm,
}
