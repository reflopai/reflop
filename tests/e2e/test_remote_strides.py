# SPDX-License-Identifier: Apache-2.0
"""A remote tensor's strides are the layout the server holds (ADR-087).

Regression: the client recorded strides the server did not have. x.to(dev)
of a transposed tensor reported the CPU strides but was uploaded
contiguous, and empty_strided, channels_last tensors and lazy zeros were
contiguous on the server. as_strided then read the wrong elements and view
failed on the server. Now uploads are contiguous and report it, and the
other cases keep their strides on the server too.
"""

from __future__ import annotations

import os

import pytest
import reflop
import torch
import torch.nn as nn

DEVICE = "cuda" if torch.cuda.is_available() and os.environ.get("REFLOP_TEST_DEVICE", "cuda") == "cuda" else "cpu"
INDEX = 93
A = torch.arange(24.0).reshape(6, 4)
CL = torch.channels_last


@pytest.fixture(scope="module")
def dev():
    return reflop.device(index=INDEX, local=DEVICE)


def test_an_upload_is_contiguous_and_says_so(dev):
    r = A.t().to(dev)
    assert r.is_contiguous() and r.stride() == (6, 1)
    assert torch.equal(r.as_strided((3, 3), (1, 4)).cpu(), A.t().contiguous().as_strided((3, 3), (1, 4)))
    assert torch.equal(r.view(-1).cpu(), A.t().reshape(-1))


def test_a_channels_last_upload_runs_a_conv_and_flattens(dev):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(4 * 6 * 6, 2))
    x = torch.randn(2, 3, 6, 6).contiguous(memory_format=CL)
    want = m(x)
    got = m.to(dev)(x.to(dev)).cpu()
    torch.testing.assert_close(got, want)


def test_to_with_a_memory_format_keeps_it(dev):
    x = A.reshape(1, 2, 3, 4)
    r = x.to(dev, memory_format=CL)
    c = x.contiguous(memory_format=CL)
    assert r.stride() == c.stride()
    assert torch.equal(r.as_strided((5,), (2,)).cpu(), c.as_strided((5,), (2,)))


def test_empty_strided_keeps_its_layout(dev):
    e = torch.empty_strided((4, 6), (1, 4), device=dev).copy_(A.t())
    assert e.stride() == (1, 4)
    assert torch.equal(e.as_strided((4,), (1,)).cpu(), A[0])


def test_empty_strided_with_gaps_keeps_its_layout(dev):
    e = torch.empty_strided((2, 3), (5, 1), device=dev).copy_(A.reshape(-1)[:6].reshape(2, 3))
    assert torch.equal(e.as_strided((2,), (5,)).cpu(), torch.tensor([0.0, 3.0]))
    assert torch.equal(e.cpu(), A.reshape(-1)[:6].reshape(2, 3))


def test_a_channels_last_empty_keeps_its_layout(dev):
    e = torch.empty(1, 2, 3, 4, device=dev, memory_format=CL).copy_(A.reshape(1, 2, 3, 4))
    c = A.reshape(1, 2, 3, 4).contiguous(memory_format=CL)
    assert e.stride() == c.stride()
    assert torch.equal(e.as_strided((6,), (1,)).cpu(), c.as_strided((6,), (1,)))


def test_lazy_zeros_keep_their_layout(dev):
    e = torch.empty_strided((4, 6), (1, 4), device=dev).add_(A.t())
    c = torch.zeros(6, 4).t().add_(A.t())
    assert torch.equal(e.as_strided((4,), (1,)).cpu(), c.as_strided((4,), (1,)))


def test_a_write_through_a_view_of_a_strided_tensor(dev):
    e = torch.empty_strided((4, 6), (1, 4), device=dev)
    e[1:3].copy_(torch.ones(2, 6))
    c = torch.zeros(6, 4).t()
    c[1:3].copy_(torch.ones(2, 6))
    assert torch.equal(e.as_strided((8,), (1,)).cpu(), c.as_strided((8,), (1,)))
    e.t().copy_(A)
    assert torch.equal(e.as_strided((4,), (1,)).cpu(), A[0])


def test_a_strided_tensor_after_a_flush(dev):
    e = torch.empty_strided((4, 6), (1, 4), device=dev).copy_(A.t())
    g = torch.empty_strided((2, 3), (5, 1), device=dev).copy_(A[:2, :3])
    reflop.synchronize()
    assert torch.equal(e.t().view(-1).cpu(), A.reshape(-1))
    assert torch.equal(e.as_strided((4,), (1,)).cpu(), A[0])
    assert torch.equal((g + 1).cpu(), A[:2, :3] + 1)


def test_copying_a_transposed_tensor_into_a_contiguous_one_can_be_viewed(dev):
    b = torch.zeros(4, 6, device=dev)
    b.copy_(A.to(dev).t())
    assert torch.equal(b.view(-1).cpu(), A.t().reshape(-1))
    b2 = torch.zeros(4, 6, device=dev, dtype=torch.float64)
    b2.copy_(A.t())
    assert torch.equal(b2.view(-1).cpu(), A.t().reshape(-1).double())


def test_a_capture_with_a_transposed_upload(dev):
    s = reflop.capture(lambda x: x.as_strided(x.shape, x.stride()) * 2)
    for _ in range(3):
        assert torch.equal(s(A.t().to(dev)).cpu(), A.t() * 2)
