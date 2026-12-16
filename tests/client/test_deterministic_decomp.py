# SPDX-License-Identifier: Apache-2.0
"""On a session opened with numerics={"deterministic": True} on a CUDA
device, F.interpolate (bilinear, trilinear, bicubic), F.pad(mode="replicate")
and F.max_pool3d(return_indices=True) record PyTorch's deterministic
decompositions, as native CUDA does under use_deterministic_algorithms
(ADR-090).

Regression: PyTorch picks the decomposition in Python on the Guest, where
the session's deterministic flag is not set, so reFLOP recorded the fused
kernel. Its CUDA backward adds with atomics, and the live suite's UNet
(nn.Upsample, bilinear) drifted from native training (a15).
"""

from __future__ import annotations

import collections
import os
import types

import pytest
import torch
import torch._decomp.decompositions
import torch.nn.functional as F
from reflop import determinism
from reflop._pb import graph_pb2 as gpb
from torch.utils._python_dispatch import TorchDispatchMode

CUDA = torch.cuda.is_available() and os.environ.get("REFLOP_TEST_DEVICE", "cuda") == "cuda"


class Ops(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.n = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.n[func.__name__.split(".")[0]] += 1
        return func(*args, **(kwargs or {}))


# (name, call, input shape, its fused op, whether native CUDA decomposes it when deterministic)
CASES = [
    ("bilinear", lambda t: F.interpolate(t, scale_factor=2, mode="bilinear"), (2, 3, 5, 6), "upsample_bilinear2d", True),
    ("bilinear-size", lambda t: F.interpolate(t, size=(7, 9), mode="bilinear", align_corners=True), (2, 3, 5, 6),
     "upsample_bilinear2d", True),
    ("bicubic", lambda t: F.interpolate(t, scale_factor=1.7, mode="bicubic"), (2, 3, 5, 6), "upsample_bicubic2d", True),
    ("trilinear", lambda t: F.interpolate(t, scale_factor=(2, 1.5, 2), mode="trilinear"), (1, 2, 3, 4, 4),
     "upsample_trilinear3d", True),
    ("replicate", lambda t: F.pad(t, (1, 2, 3, 1), mode="replicate"), (2, 3, 5, 6), "replication_pad2d", True),
    # PyTorch 2.13 added the decomposition and the branch that takes it (GH#337).
    ("max_pool3d", lambda t: F.max_pool3d(t, 2, return_indices=True)[0], (1, 2, 4, 6, 6),
     "max_pool3d_with_indices", hasattr(torch._decomp.decompositions, "max_pool3d_with_indices")),
    ("nearest", lambda t: F.interpolate(t, scale_factor=2), (2, 3, 5, 6), "upsample_nearest2d", False),
    ("linear", lambda t: F.interpolate(t, scale_factor=2, mode="linear"), (2, 3, 5), "upsample_linear1d", False),
    ("bilinear-aa", lambda t: F.interpolate(t, scale_factor=2, mode="bilinear", antialias=True), (2, 3, 5, 6),
     "_upsample_bilinear2d_aa", False),
    ("reflect", lambda t: F.pad(t, (1, 2, 3, 1), mode="reflect"), (2, 3, 5, 6), "reflection_pad2d", False),
]
def _run(dev, f, shape):
    x = torch.randn(shape, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    w = torch.randn_like(f(x))
    ops = Ops()
    xd = x.to(dev).requires_grad_()
    with ops:
        y = f(xd)
        y.mul(w.to(dev)).sum().backward()
    xr = x.clone().requires_grad_()
    f(xr).mul(w).sum().backward()
    torch.testing.assert_close(y.cpu(), f(x))
    torch.testing.assert_close(xd.grad.cpu(), xr.grad)
    return ops.n


@pytest.fixture(scope="module")
def cpu_devs():
    import reflop

    yield reflop.device(index=71, local="cpu", numerics={"deterministic": True})
    reflop.close()


def _sess(kind, deterministic):
    return types.SimpleNamespace(conn=types.SimpleNamespace(numerics=types.SimpleNamespace(deterministic=deterministic)),
                                 gdevice=gpb.Device(kind=kind))


def test_only_deterministic_cuda_sessions_decompose():
    assert determinism.wanted(_sess(gpb.DEVICE_CUDA, True))
    assert not determinism.wanted(_sess(gpb.DEVICE_CUDA, False))
    assert not determinism.wanted(_sess(gpb.DEVICE_CPU, True))
    assert not determinism.wanted(types.SimpleNamespace(conn=types.SimpleNamespace(numerics=None),
                                                        gdevice=gpb.Device(kind=gpb.DEVICE_CUDA)))


@pytest.mark.parametrize("name,f,shape,fused,decomposed", CASES, ids=[c[0] for c in CASES])
def test_records_the_decomposition_where_native_cuda_does(cpu_devs, monkeypatch, name, f, shape, fused,
                                                         decomposed):
    # The worker here is CPU; what is under test is the graph the client records.
    monkeypatch.setattr(determinism, "wanted", lambda sess: True)
    n = _run(cpu_devs, f, shape)
    assert (n[fused] == 0) == decomposed, n


def test_cpu_session_keeps_the_fused_kernel(cpu_devs):
    n = _run(cpu_devs, CASES[0][1], CASES[0][2])
    assert n["upsample_bilinear2d"] == 1, n


@pytest.fixture(scope="module")
def cuda_dev():
    import reflop

    yield reflop.device(index=72, local="cuda", numerics={"deterministic": True})
    reflop.close()


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("name,f,shape,fused,decomposed", CASES, ids=[c[0] for c in CASES])
def test_deterministic_cuda_session(cuda_dev, name, f, shape, fused, decomposed):
    assert (_run(cuda_dev, f, shape)[fused] == 0) == decomposed
