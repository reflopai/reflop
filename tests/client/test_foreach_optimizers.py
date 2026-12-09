# SPDX-License-Identifier: Apache-2.0
"""Optimizers and grad clipping take the foreach path on reflop tensors (GH#109, ADR-118).

Regression: PyTorch picks foreach for foreach=None only when type(p) is in
its allow-lists (Tensor, Parameter). A reflop parameter is a RemoteTensor,
so every optimizer ran one op per parameter (AdamW on ResNet-18: 766 ops per
eager step instead of 278), and on CUDA its Adam-family results differed
from native PyTorch, whose default there is foreach. reflop now adds
RemoteTensor to both lists, as PyTorch does for DTensor.

aten._foreach_copy_ (Rprop's foreach step, ASGD's capturable one) is not in
the opset: the client splits it into copy_ ops instead of running it on the
client CPU (or failing where local fallback is off).
"""

from __future__ import annotations

import warnings

import pytest
import reflop
import torch
import torch.optim.optimizer as optim_mod
import torch.utils._foreach_utils as foreach_utils
from reflop import tensor as rtensor
from reflop.tensor import RemoteTensor

O = torch.optim
SHAPES = [(5, 4), (4,), (3, 5), (3,)]
STEPS = 3

# name -> factory(params, foreach). Rprop and ASGD cover _foreach_copy_ and
# the rarer foreach ops (sign, maximum, ...).
OPTIMIZERS = {
    "SGD": lambda p, fe: O.SGD(p, lr=0.1, foreach=fe),
    "SGD momentum": lambda p, fe: O.SGD(p, lr=0.1, momentum=0.9, nesterov=True, weight_decay=1e-2, foreach=fe),
    "Adam": lambda p, fe: O.Adam(p, lr=1e-2, foreach=fe),
    "Adam amsgrad": lambda p, fe: O.Adam(p, lr=1e-2, amsgrad=True, maximize=True, foreach=fe),
    "AdamW": lambda p, fe: O.AdamW(p, lr=1e-2, weight_decay=0.1, foreach=fe),
    "Adamax": lambda p, fe: O.Adamax(p, lr=1e-2, foreach=fe),
    "NAdam": lambda p, fe: O.NAdam(p, lr=1e-2, foreach=fe),
    "RAdam": lambda p, fe: O.RAdam(p, lr=1e-2, foreach=fe),
    "RMSprop": lambda p, fe: O.RMSprop(p, lr=1e-2, centered=True, momentum=0.9, foreach=fe),
    "Adagrad": lambda p, fe: O.Adagrad(p, lr=1e-2, foreach=fe),
    "Adadelta": lambda p, fe: O.Adadelta(p, lr=1.0, foreach=fe),
    "Rprop": lambda p, fe: O.Rprop(p, lr=1e-2, foreach=fe),
    "ASGD": lambda p, fe: O.ASGD(p, lr=1e-2, foreach=fe),
}


@pytest.fixture(scope="module")
def dev(devname):
    return reflop.device(index=118, local=devname)


def _data(seed: int):
    g = torch.Generator().manual_seed(seed)
    params = [torch.randn(s, generator=g) for s in SHAPES]
    grads = [[torch.randn(s, generator=g) for s in SHAPES] for _ in range(STEPS)]
    return params, grads


def _run(factory, foreach, device, seed=118):
    params, grads = _data(seed)
    ps = [p.to(device).requires_grad_() for p in params]
    opt = factory(ps, foreach)
    for step in grads:
        for p, g in zip(ps, step):
            p.grad = g.to(device)
        opt.step()
    return [p.detach().cpu() for p in ps]


def _spy(monkeypatch):
    seen = []
    orig = rtensor._torch_dispatch

    def spy(func, args, kwargs):
        seen.append(str(func))
        return orig(func, args, kwargs)

    monkeypatch.setattr(rtensor, "_torch_dispatch", spy)
    return seen


def test_remote_tensor_is_in_both_allow_lists(dev):
    assert RemoteTensor in optim_mod._foreach_supported_types
    assert RemoteTensor in foreach_utils._foreach_supported_types
    p = torch.zeros(3).to(dev).requires_grad_()
    assert type(p) is RemoteTensor
    assert optim_mod._default_to_fused_or_foreach([p], differentiable=False) == (False, True)
    assert foreach_utils._has_foreach_support([p], p.device)


def test_default_sgd_records_one_op_for_all_parameters(dev, monkeypatch):
    params, grads = _data(1)
    ps = [p.to(dev).requires_grad_() for p in params]
    for p, g in zip(ps, grads[0]):
        p.grad = g.to(dev)
    opt = O.SGD(ps, lr=0.1)
    seen = _spy(monkeypatch)
    opt.step()
    assert "aten._foreach_add_.List" in seen
    assert "aten.add_.Tensor" not in seen


def test_default_clip_grad_norm_uses_foreach(dev, monkeypatch):
    params, grads = _data(2)
    ps = [p.to(dev).requires_grad_() for p in params]
    for p, g in zip(ps, grads[0]):
        p.grad = g.to(dev)
    seen = _spy(monkeypatch)
    total = torch.nn.utils.clip_grad_norm_(ps, 0.5)
    assert any(name.startswith("aten._foreach_norm") for name in seen)
    cpu = [p.clone().requires_grad_() for p in params]
    for p, g in zip(cpu, grads[0]):
        p.grad = g.clone()
    ref = torch.nn.utils.clip_grad_norm_(cpu, 0.5)
    # the norm and the clipped gradients PyTorch computes for the same gradients on the CPU
    torch.testing.assert_close(total.cpu(), ref)
    for p, c in zip(ps, cpu):
        torch.testing.assert_close(p.grad.cpu(), c.grad)


@pytest.mark.parametrize("name", OPTIMIZERS)
def test_default_matches_native_foreach(dev, devname, name):
    """reflop's default step gives what native PyTorch's foreach step gives on
    the session's device: bit for bit (native CUDA's default is foreach)."""
    factory = OPTIMIZERS[name]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # no op may fall back to the client CPU
        got = _run(factory, None, dev)
    want = _run(factory, True, devname)
    for g, w in zip(got, want):
        assert torch.equal(g, w), (name, (g - w).abs().max().item())


def test_foreach_copy_is_split_into_copies(dev):
    a, b = torch.zeros(3).to(dev), torch.zeros(2, 2).to(dev)
    src_remote = torch.arange(3.0).to(dev)
    src_cpu = torch.full((2, 2), 7.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        torch._foreach_copy_([a, b], [src_remote, src_cpu])
    assert a.cpu().tolist() == [0.0, 1.0, 2.0]
    assert b.cpu().tolist() == [[7.0, 7.0], [7.0, 7.0]]
    with pytest.raises(RuntimeError, match="same number of tensors"):
        torch._foreach_copy_([a, b], [src_remote])


def test_foreach_copy_into_a_client_tensor(dev):
    dst = torch.zeros(3)
    torch._foreach_copy_([dst], [torch.tensor([1.0, 2.0, 3.0]).to(dev)])
    assert dst.tolist() == [1.0, 2.0, 3.0]
