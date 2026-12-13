# SPDX-License-Identifier: Apache-2.0
"""torch.bincount runs on the server in two steps (GH#240, ADR-135):
reflop.bincount_size gives the output length, the client reads it, and
reflop.bincount_static counts into that many bins. A server without the
natives still gets the call through the client fallback."""

from __future__ import annotations

import os

import pytest
import reflop
import torch
from reflop import session
from reflop import tensor as rtensor
from reflop.session import Session

DEVICE = "cuda" if torch.cuda.is_available() and os.environ.get("REFLOP_TEST_DEVICE", "cuda") == "cuda" else "cpu"
INDEX = 47
V = torch.tensor([4, 0, 4, 2, 9])
W = torch.tensor([0.5, 1.0, 2.0, -1.0, 3.0])


@pytest.fixture(scope="module")
def dev():
    return reflop.device(index=INDEX, local=DEVICE)


@pytest.fixture
def fetches(monkeypatch):
    n = []
    real = Session.fetch_scalar
    monkeypatch.setattr(Session, "fetch_scalar", lambda self, v: n.append(1) or real(self, v))

    def refuse(*a, **k):
        raise AssertionError("bincount ran on the client")

    monkeypatch.setattr(rtensor, "_run_locally", refuse)
    return n


@pytest.mark.parametrize("w", [None, W, W.double()])
@pytest.mark.parametrize("minlength", [0, 3, 14])
def test_bincount_reads_one_scalar(dev, fetches, w, minlength):
    got = torch.bincount(V.to(dev), None if w is None else w.to(dev), minlength=minlength)
    assert isinstance(got, rtensor.RemoteTensor)
    assert torch.equal(got.cpu(), torch.bincount(V, w, minlength=minlength))
    assert len(fetches) == 1


def test_empty_bincount_needs_no_read(dev, fetches):
    got = torch.bincount(V[:0].to(dev), W[:0].to(dev), minlength=4)
    assert torch.equal(got.cpu(), torch.bincount(V[:0], W[:0], minlength=4))
    assert not fetches


def test_bincount_on_a_server_without_the_natives(dev):
    s = session.by_index(INDEX)
    before = set(s.enabled)
    s.enabled.discard("reflop.bincount_size.default")
    try:
        with reflop.placement("auto"):
            got = torch.bincount(V.to(dev), W.to(dev))
        assert torch.equal(got.cpu(), torch.bincount(V, W))
    finally:
        s.enabled.clear()
        s.enabled.update(before)
