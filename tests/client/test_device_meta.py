# SPDX-License-Identifier: Apache-2.0
"""The client's metas follow the session's device where its kernels return
other shapes than PyTorch's meta kernel (#25 E), cached or not."""

from types import SimpleNamespace

import pytest
import reflop
import torch
from reflop._pb import capabilities_pb2 as kpb
from reflop._pb import graph_pb2 as gpb
from reflop.tensor import _META_CACHE, _outmeta_device, meta_cached

A = torch.ops.aten


def test_meta_cache_keeps_devices_apart():
    x = torch.empty(4, 5, device="meta")
    f = A.log_sigmoid_forward.default
    _META_CACHE.clear()
    for _ in range(2):  # the second round reads the cache
        _, cpu_buffer = meta_cached(f, (x,), {}, cuda=None)
        _, cuda_buffer = meta_cached(f, (x,), {}, cuda=(8, 0))
        assert tuple(cpu_buffer.shape) == (4, 5)
        assert tuple(cuda_buffer.shape) == (0,)
    assert len([k for k in _META_CACHE if k[0] is f]) == 2


def test_bf16_conv_layout_follows_the_server_gpu():
    # GH#237: before sm_80 a channels-last bfloat16 convolution comes back
    # contiguous; the capability is the server's, not this machine's.
    devs = [kpb.DeviceInfo(device=gpb.Device(kind=gpb.DEVICE_CUDA, index=i), compute_capability_major=m,
                           compute_capability_minor=n) for i, (m, n) in enumerate([(7, 5), (8, 0)])]
    cl = torch.channels_last
    x = torch.empty(2, 4, 6, 6, dtype=torch.bfloat16, device="meta").contiguous(memory_format=cl)
    w = torch.empty(3, 4, 3, 3, dtype=torch.bfloat16, device="meta").contiguous(memory_format=cl)
    args = (x, w, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
    _META_CACHE.clear()
    for i, want in ((0, False), (1, True), (0, False)):  # the last reads the cache
        sess = SimpleNamespace(gdevice=devs[i].device, caps=SimpleNamespace(devices=devs))
        cap = _outmeta_device(sess)
        assert cap == ((7, 5), (8, 0))[i] and _outmeta_device(sess) is cap
        out = meta_cached(A.convolution.default, args, {}, cuda=cap)
        assert out.is_contiguous(memory_format=cl) is want
        assert out.is_contiguous() is not want


@pytest.mark.parametrize("betas", [(0.0, 1.0), (1.0, 0.0), (0, 2), (2.5, -0.0)])
def test_addmv_of_an_empty_matrix_has_the_shape_its_beta_gives(betas, request):
    """Its shape depends on whether beta is 0, so beta is sent as it is, and
    the cache of shapes tells the two apart."""
    request.addfinalizer(reflop.close)
    dev = reflop.device(local="cpu")
    v, m, x = torch.ones(1), torch.zeros(3, 0), torch.zeros(0)
    for beta in betas:
        want = torch.addmv(v, m, x, beta=beta)
        got = torch.addmv(v.to(dev), m.to(dev), x.to(dev), beta=beta)
        assert got.shape == want.shape and torch.equal((got + 1).cpu(), want + 1), beta
