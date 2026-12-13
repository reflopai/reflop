# SPDX-License-Identifier: Apache-2.0
"""reflop.capture and reflop.gcapture record again when the call's state
changes, not only its shapes (GH#265).

Regression: a plan was keyed on the arguments' shapes, dtypes and types.
A call that differed only in an argument's requires_grad, in grad mode, in
reflop autocast or in the arguments' session replayed the old plan: no
x.grad, float32 under autocast, a training step that updated weights under
torch.no_grad(), and an unknown-handle error for another session.
"""

from __future__ import annotations

import os

import pytest
import reflop
import torch

DEVICE = "cuda" if torch.cuda.is_available() and os.environ.get("REFLOP_TEST_DEVICE", "cuda") == "cuda" else "cpu"


@pytest.fixture(scope="module")
def dev():
    return reflop.device(index=96, local=DEVICE)


@pytest.fixture(scope="module")
def dev2():
    return reflop.device(index=97, local=DEVICE)


@pytest.mark.parametrize("wrap", [reflop.capture, reflop.gcapture])
def test_requires_grad_of_an_argument(dev, wrap):
    @wrap
    def step(x):
        y = (x * x).sum()
        if y.requires_grad:
            y.backward()
        return y

    for i in range(3):
        step(torch.full((3,), float(i)).to(dev))
    x = torch.full((3,), 5.0).to(dev).requires_grad_()
    step(x)
    assert x.grad is not None
    torch.testing.assert_close(x.grad.cpu(), torch.full((3,), 10.0))


def test_grad_mode(dev):
    w = torch.randn(3).to(dev).requires_grad_()

    @reflop.capture
    def step(x):
        return w * x

    with torch.no_grad():
        for _ in range(3):
            step(torch.ones(3).to(dev))
    assert step(torch.ones(3).to(dev)).requires_grad


def test_a_training_step_under_no_grad_raises_as_eager(dev):
    w = torch.randn(3).to(dev).requires_grad_()
    opt = torch.optim.SGD([w], lr=0.1)

    @reflop.capture
    def step(x):
        opt.zero_grad(set_to_none=False)
        loss = (w * x).sum()
        loss.backward()
        opt.step()
        return loss

    for _ in range(3):
        step(torch.ones(3).to(dev))
    before = w.detach().cpu().clone()
    with torch.no_grad(), pytest.raises(RuntimeError, match="does not require grad"):
        step(torch.ones(3).to(dev))
    torch.testing.assert_close(w.detach().cpu(), before)


def test_reflop_autocast(dev):
    w = torch.randn(4, 4).to(dev)

    @reflop.capture
    def step(x):
        return x @ w

    for _ in range(3):
        step(torch.randn(4, 4).to(dev))
    with torch.autocast("reflop", dtype=torch.bfloat16):
        assert step(torch.randn(4, 4).to(dev)).dtype == torch.bfloat16


def test_arguments_on_another_session(dev, dev2):
    @reflop.capture
    def step(x):
        return x * 2

    for _ in range(3):
        step(torch.ones(2).to(dev))
    r = step(torch.ones(2).to(dev2))
    assert r.device == torch.device(dev2)
    torch.testing.assert_close(r.cpu(), torch.full((2,), 2.0))


@pytest.mark.parametrize("wrap", [reflop.capture, reflop.gcapture])
def test_a_cpu_inference_tensor_argument_runs_eagerly(dev, wrap):
    step = wrap(lambda x: x.to(dev) * 2)
    with torch.no_grad():
        for _ in range(3):
            step(torch.ones(4))
    with torch.inference_mode():
        x = torch.full((4,), 3.0)
        got = step(x)
    torch.testing.assert_close(got.cpu(), x * 2)
