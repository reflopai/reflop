# SPDX-License-Identifier: Apache-2.0
"""What the client records for views of views.

Output i of unbind, split and split_with_sizes is recorded as one view of
its own (select or slice): each output's view chain is replayed on its own,
so the multi-output op used to be recorded again, whole, for every output
read (an LSTM step had 128 unbinds of 64 views each, of which one was read).
t after t, and transpose after a transpose of the same two dims, give back
the tensor: neither view is recorded. Values, strides, writes through the
views and gradients match PyTorch.
"""

from __future__ import annotations

import collections
import os

import pytest
import reflop
import torch
from reflop import session as rsession

DEVICE = "cuda" if torch.cuda.is_available() and os.environ.get("REFLOP_TEST_DEVICE", "cuda") == "cuda" else "cpu"
X = torch.randn(4, 6, 5, generator=torch.Generator().manual_seed(3))


@pytest.fixture(scope="module")
def dev():
    yield reflop.device(index=71, local=DEVICE)
    reflop.close()


@pytest.fixture
def recorded(monkeypatch):
    """Names of the ops the client records."""
    n = collections.Counter()
    real = rsession.Session.record_values

    def record_values(self, name, *a, **k):
        n[name] += 1
        return real(self, name, *a, **k)

    monkeypatch.setattr(rsession.Session, "record_values", record_values)
    return n


SPLITS = {
    "unbind0": lambda x: x.unbind(0),
    "unbind_neg": lambda x: x.unbind(-1),
    "split_even": lambda x: x.split(2, 1),
    "split_uneven": lambda x: x.split(4, 1),
    "split_neg_dim": lambda x: x.split(2, -1),
    "split_larger_than_dim": lambda x: x.split(10, 0),
    "split_with_sizes": lambda x: x.split([1, 0, 3, 2], 1),
    "chunk": lambda x: x.chunk(3, 2),
    "after_transpose": lambda x: x.transpose(0, 2).unbind(1),
}


@pytest.mark.parametrize("case", sorted(SPLITS))
def test_each_output_is_one_view(dev, recorded, case):
    f = SPLITS[case]
    want = f(X)
    got = f(X.to(dev))
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g.shape == w.shape and g.stride() == w.stride() and g.storage_offset() == w.storage_offset()
    for g, w in zip(got, want):
        assert torch.equal(g.cpu(), w)
    assert not {"aten.unbind.int", "aten.split.Tensor", "aten.split_with_sizes.default"} & set(recorded), recorded


@pytest.mark.parametrize("case", sorted(SPLITS))
def test_writes_through_each_output_reach_the_base(dev, case):
    f = SPLITS[case]
    x, r = X.clone(), X.to(dev)
    for i, (a, b) in enumerate(zip(f(x), f(r))):
        a.add_(i + 1)
        b.add_(i + 1)
    assert torch.equal(r.cpu(), x)


def test_unbind_gradients_match_torch(dev):
    x = X.clone().requires_grad_(True)
    r = X.to(dev).requires_grad_(True)
    for t in (x, r):
        u = t.unbind(1)
        (u[0] * u[3] + u[5]).pow(2).sum().backward()
    assert torch.allclose(r.grad.cpu(), x.grad, atol=1e-5)


def test_one_select_per_output_read(dev, recorded):
    u = X.to(dev).unbind(1)
    (u[0] + u[2]).cpu()
    assert recorded["aten.select.int"] == 2, recorded


UNDO = {
    "t_t": lambda x: x[0].t().t(),
    "transpose_same": lambda x: x.transpose(0, 2).transpose(0, 2),
    "transpose_swapped": lambda x: x.transpose(0, 2).transpose(2, 0),
    "transpose_negative": lambda x: x.transpose(0, -1).transpose(2, 0),
}


@pytest.mark.parametrize("case", sorted(UNDO))
def test_a_view_that_undoes_the_last_records_nothing(dev, recorded, case):
    f = UNDO[case]
    w, g = f(X), f(X.to(dev))
    assert g.shape == w.shape and g.stride() == w.stride()
    assert torch.equal(g.cpu(), w)
    assert not {"aten.t.default", "aten.transpose.int"} & set(recorded), recorded


KEEP = {
    "transpose_other_dims": lambda x: x.transpose(0, 2).transpose(0, 1),
    "t_then_transpose": lambda x: x[0].t().transpose(0, 1).add(1),
    "t_view_t": lambda x: x[0].t().reshape(5, 6).t(),
}


@pytest.mark.parametrize("case", sorted(KEEP))
def test_other_view_pairs_stay(dev, case):
    f = KEEP[case]
    w, g = f(X), f(X.to(dev))
    assert g.shape == w.shape and g.stride() == w.stride()
    assert torch.equal(g.cpu(), w)


def test_writes_through_t_t_reach_the_base(dev):
    x, r = X.clone(), X.to(dev)
    for t in (x, r):
        t[1].t().t().mul_(3)
        t.transpose(0, 1).transpose(1, 0)[2].sub_(1)
    assert torch.equal(r.cpu(), x)


def test_linear_weight_gradients_match_torch(dev, recorded):
    # autograd transposes each linear layer's weight gradient twice
    lin = torch.nn.Linear(5, 3)
    ref = torch.nn.Linear(5, 3)
    ref.load_state_dict(lin.state_dict())
    lin = lin.to(dev)
    for m, x in ((ref, X), (lin, X.to(dev))):
        m(x).pow(2).sum().backward()
    assert torch.allclose(lin.weight.grad.cpu(), ref.weight.grad, atol=1e-5)
    assert torch.allclose(lin.bias.grad.cpu(), ref.bias.grad, atol=1e-5)
