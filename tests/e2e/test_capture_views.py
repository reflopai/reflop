# SPDX-License-Identifier: Apache-2.0
"""reflop.capture with view arguments (step(X[i]), step(X[a:b].t())).

Regression: a view argument has no server handle of its own, so the
recorded graph read its base with the view's position (the index i) baked
in. Two calls with the same view made a plan, and later calls with another
view of the same shape replayed the recorded one: step(X[3]) silently
returned step(X[0]). Now each call copies a view argument into a tensor of
its own that the plan binds; a step whose graph still depends on the view's
position (it writes to the base, reads the base, or the view requires grad)
replays only the same view.
"""

from __future__ import annotations

import os
import warnings

import pytest
import reflop
import torch

DEVICE = "cuda" if torch.cuda.is_available() and os.environ.get("REFLOP_TEST_DEVICE", "cuda") == "cuda" else "cpu"
INDEX = 90
B = torch.arange(40.0).reshape(10, 4)


@pytest.fixture(scope="module")
def dev():
    return reflop.device(index=INDEX, local=DEVICE)


def test_a_different_view_of_the_same_shape_is_not_replayed_as_the_recorded_one(dev):
    X = B.to(dev)
    s = reflop.capture(lambda x: (x * 2).sum())
    got = [s(X[i]).item() for i in [0, 0, 0, 3, 5, 1]]
    assert got == [(B[i] * 2).sum().item() for i in [0, 0, 0, 3, 5, 1]]
    assert s.replays == 4  # a loop over views keeps replaying


@pytest.mark.parametrize("view", ["slice_t", "column", "nested"])
def test_slices_transposes_and_nested_views(dev, view):
    X = B.to(dev)
    pick = {
        "slice_t": lambda T, i: (T[i:i + 2].t(),),
        "column": lambda T, i: (T[:, i % 4],),
        "nested": lambda T, i: ({"a": T[i], "b": [T[i + 1], T[i:i + 3, 1]], "same": T[i]},),
    }[view]

    def step(*a):
        flat = torch.utils._pytree.tree_flatten(a)[0]
        return sum((t * (k + 1)).sum() for k, t in enumerate(flat))

    s = reflop.capture(step)
    for i in [0, 0, 0, 2, 6, 3]:
        assert s(*pick(X, i)).item() == step(*pick(B, i)).item(), i
    assert s.replays == 4


def test_a_view_argument_after_a_plan_recorded_with_a_whole_tensor(dev):
    X, Y = B.to(dev), torch.zeros(4).to(dev)
    s = reflop.capture(lambda x: (x + 1).sum())
    for _ in range(3):
        assert s(Y).item() == 4
    assert s(X[2]).item() == B[2].sum().item() + 4
    assert s(X[9]).item() == B[9].sum().item() + 4
    assert s.replays == 3


def test_writing_through_a_view_argument_pins_the_plan_to_that_view(dev):
    X, ref = B.clone().to(dev), B.clone()

    def step(x):
        x.add_(1)
        return x.sum()

    s = reflop.capture(step)
    for i in [0, 0, 0, 0, 3, 5, 0, 0]:
        r = s(X[i])
        ref[i] += 1
        assert r.item() == ref[i].sum().item(), i
    assert torch.equal(X.cpu(), ref)
    assert s.replays == 4  # X[0] calls after the plan; X[3] and X[5] ran eagerly


def test_a_step_that_writes_a_different_view_every_call_warns(dev):
    X, ref = B.clone().to(dev), B.clone()

    def step(x):
        x.mul_(2)
        return x

    s = reflop.capture(step)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        for i in range(6):
            s(X[i])
            ref[i] *= 2
    assert torch.equal(X.cpu(), ref) and s.replays == 0
    assert any("a view argument changes every call" in str(x.message) for x in w)


def test_a_view_that_requires_grad_is_pinned(dev):
    torch.manual_seed(0)
    W = torch.nn.Parameter(torch.randn(10, 4))
    Wd = torch.nn.Parameter(W.detach().clone().to(dev))

    def step(x):
        loss = (x * x).sum()
        loss.backward()
        return loss

    s = reflop.capture(step)
    for i in [1, 1, 1, 1, 4, 6, 1]:
        s(Wd[i])
        (W[i] * W[i]).sum().backward()
        torch.testing.assert_close(Wd.grad.cpu(), W.grad)
    assert s.replays == 2


def test_as_strided_on_a_view_argument_addresses_the_base(dev):
    X = B.to(dev)

    def step(x):
        return x.as_strided((2,), (1,), x.storage_offset() + 1).sum()

    s = reflop.capture(step)
    for i in [0, 0, 0, 3, 4]:
        assert s(X[i]).item() == step(B[i]).item(), i


def test_reading_the_base_and_a_view_of_it(dev):
    X = B.to(dev)
    s = reflop.capture(lambda a, x: a.sum() + x.sum())
    for i in [0, 0, 0, 3, 4]:
        assert s(X, X[i]).item() == (B.sum() + B[i].sum()).item(), i
