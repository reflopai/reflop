# SPDX-License-Identifier: Apache-2.0
"""reflop.capture with tensor arguments written in place, returned, or
passed twice.

Regression: the plan stored the outputs of the recording call. A step that
wrote to its argument (w.add_(1)) replayed the write into the recorded
argument's handle, so step(a) then step(b) left b unchanged and changed a
instead; backward did the same with the recorded argument's .grad; a step
that returned its argument returned the recorded tensor. A plan recorded
with step(p, p) read one input for both, so step(p, q) computed step(p, p).
Now a replay writes and returns the tensors of the call it serves, and
replays only for the same pattern of repeated arguments.
"""

from __future__ import annotations

import os

import pytest
import reflop
import torch

DEVICE = "cuda" if torch.cuda.is_available() and os.environ.get("REFLOP_TEST_DEVICE", "cuda") == "cuda" else "cpu"
INDEX = 92


@pytest.fixture(scope="module")
def dev():
    return reflop.device(index=INDEX, local=DEVICE)


def test_an_argument_written_in_place_is_the_one_passed(dev):
    a, b = torch.zeros(4).to(dev), torch.full((4,), 100.0).to(dev)
    ra, rb = torch.zeros(4), torch.full((4,), 100.0)

    def step(w):
        w.add_(1)
        return w.sum()

    s = reflop.capture(step)
    for t, r in [(a, ra), (a, ra), (a, ra), (b, rb), (a, ra), (b, rb), (b, rb)]:
        assert s(t).item() == step(r).item()
    assert torch.equal(a.cpu(), ra) and torch.equal(b.cpu(), rb)
    assert s.replays == 5


def test_swapped_arguments_read_and_written(dev):
    a, b = torch.ones(2).to(dev), torch.full((2,), 3.0).to(dev)
    ra, rb = torch.ones(2), torch.full((2,), 3.0)

    def step(x, y):
        x.mul_(2).add_(y)
        return x.sum()

    s = reflop.capture(step)
    for p, q, rp, rq in [(a, b, ra, rb), (a, b, ra, rb), (b, a, rb, ra), (a, b, ra, rb), (b, a, rb, ra)]:
        assert s(p, q).item() == step(rp, rq).item()
    assert torch.equal(a.cpu(), ra) and torch.equal(b.cpu(), rb)
    assert s.replays == 3


@pytest.mark.parametrize("ret", ["whole", "view"])
def test_a_returned_argument_is_the_one_passed(dev, ret):
    a, b = torch.zeros(3).to(dev), torch.full((3,), 10.0).to(dev)
    ra, rb = torch.zeros(3), torch.full((3,), 10.0)

    def step(w):
        w.add_(1)
        return w if ret == "whole" else w[1:]

    s = reflop.capture(step)
    for t, r in [(a, ra), (a, ra), (a, ra), (b, rb), (a, ra), (b, rb)]:
        out = s(t)
        want = step(r)
        if ret == "whole":
            assert out is t
        assert torch.equal(out.cpu(), want)
    assert s.replays == 4


def test_backward_writes_the_grad_of_the_argument_passed(dev):
    torch.manual_seed(0)
    w1, w2 = torch.randn(3), torch.randn(3)
    x = torch.arange(3.0)
    d1, d2 = w1.to(dev).requires_grad_(), w2.to(dev).requires_grad_()
    r1, r2 = w1.clone().requires_grad_(), w2.clone().requires_grad_()
    xd = x.to(dev)

    def step(w, x):
        loss = (w * w * x).sum()
        loss.backward()
        return loss

    s = reflop.capture(step)
    for d, r in [(d1, r1), (d1, r1), (d1, r1), (d2, r2), (d1, r1), (d2, r2), (d2, r2)]:
        s(d, xd)
        step(r, x)
    assert torch.allclose(d1.grad.cpu(), r1.grad) and torch.allclose(d2.grad.cpu(), r2.grad)
    assert s.replays >= 3


@pytest.mark.parametrize("where", ["remote", "cpu"])
def test_an_argument_passed_twice_is_not_replayed_for_distinct_ones(dev, where):
    p, q = torch.ones(2), torch.full((2,), 3.0)
    if where == "remote":
        p, q = p.to(dev), q.to(dev)

    def step(x, y):
        return x.to(dev) * 2 + y.to(dev)

    s = reflop.capture(step)
    for x, y in [(p, p), (p, p), (p, p), (p, q), (q, q), (p, q)]:
        assert torch.equal(s(x, y).cpu(), x.cpu() * 2 + y.cpu())


def test_the_same_view_passed_twice(dev):
    X = torch.arange(8.0).reshape(4, 2)
    D = X.to(dev)
    s = reflop.capture(lambda x, y: x * 2 + y)
    for i, j in [(0, 0), (0, 0), (0, 0), (0, 1), (2, 2), (3, 1)]:
        assert torch.equal(s(D[i], D[j]).cpu(), X[i] * 2 + X[j]), (i, j)


def test_a_written_argument_later_passed_as_a_view_or_cpu_tensor(dev):
    X, w = torch.zeros(4, 2).to(dev), torch.zeros(2).to(dev)
    rX, rw = torch.zeros(4, 2), torch.zeros(2)

    def step(v):
        v.add_(1)
        return v

    s = reflop.capture(step)
    for _ in range(3):
        s(w)
        rw += 1
    assert torch.equal(s(X[2]).cpu(), rX[2].add_(1))
    assert torch.equal(X.cpu(), rX)
    c = torch.zeros(2)
    s(c)  # a CPU argument is written on the host, so it is recorded again
    s(w)
    rw += 1
    assert torch.equal(c, torch.ones(2)) and torch.equal(w.cpu(), rw)
