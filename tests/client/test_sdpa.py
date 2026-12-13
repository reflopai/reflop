# SPDX-License-Identifier: Apache-2.0
"""F.scaled_dot_product_attention on reflop tensors records one reflop.sdpa
node, and its backward one reflop.sdpa_backward node (ADR-070, GH#74
stage 1), instead of about 25 ops each. Calls the op does not cover, a
server without it, and sdpa_kernel(SDPBackend.MATH) keep the decomposition.
Results match PyTorch: bit for bit on a deterministic session (math path),
to rounding on a default CPU session (PyTorch's CPU flash kernel).
"""

from __future__ import annotations

import collections
import contextlib

import pytest
import torch
import torch.nn.functional as F
from reflop import _backward
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint

FWD, BWD = "reflop.sdpa.default", "reflop.sdpa_backward.default"


@pytest.fixture(scope="module")
def devs():
    import reflop

    fast = reflop.device(index=51, local="cpu")
    det = reflop.device(index=52, local="cpu", numerics={"deterministic": True})
    yield fast, det
    reflop.close()


class Ops(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.n = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.n[str(func)] += 1
        return func(*args, **(kwargs or {}))


def _g(*shape, seed=0, dtype=torch.float32):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)).to(dtype)


def _qkv(L=6, S=9, E=8, Ev=8, dtype=torch.float32):
    return _g(2, 3, L, E, dtype=dtype), _g(2, 3, S, E, seed=1, dtype=dtype), _g(2, 3, S, Ev, seed=2, dtype=dtype)


def _run(dev, qkv, grad, ctx=None, **kw):
    """Forward and backward on dev; the recorded op counts and results."""
    q, k, v = (t.to(dev).requires_grad_() for t in qkv)
    ops = Ops()
    with ctx or contextlib.nullcontext(), ops:
        y = F.scaled_dot_product_attention(q, k, v, **kw)
        y.backward(grad.to(dev))
    return ops.n, [t.cpu() for t in (y.detach(), q.grad, k.grad, v.grad)]


def _native(qkv, grad, **kw):
    q, k, v = (t.clone().requires_grad_() for t in qkv)
    with sdpa_kernel(SDPBackend.MATH):
        y = F.scaled_dot_product_attention(q, k, v, **kw)
    y.backward(grad)
    return [y.detach(), q.grad, k.grad, v.grad]


@pytest.mark.parametrize("kw", [{}, {"is_causal": True}, {"scale": 0.2}, {"is_causal": True, "scale": -0.7}],
                         ids=str)
@pytest.mark.parametrize("shape", [(6, 9, 8, 8), (5, 5, 16, 4)], ids=str)
def test_one_node_each_way(devs, kw, shape):
    fast, det = devs
    qkv = _qkv(*shape)
    grad = _g(2, 3, shape[0], shape[3], seed=3)
    want = _native(qkv, grad, **kw)
    n, got = _run(det, qkv, grad, **kw)
    assert n[FWD] == 1 and n[BWD] == 1 and n["aten.bmm.default"] == 0, n
    for w, x in zip(want, got):
        assert torch.equal(w, x)  # deterministic session: the math path, bit for bit
    n, got = _run(fast, qkv, grad, **kw)
    assert n[FWD] == 1 and n[BWD] == 1, n
    for w, x in zip(want, got):
        torch.testing.assert_close(x, w, atol=1e-5, rtol=1e-5)


def test_no_grad_records_the_forward_only(devs):
    fast, _ = devs
    q, k, v = (t.to(fast) for t in _qkv())
    ops = Ops()
    with torch.no_grad(), ops:
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert ops.n[FWD] == 1 and ops.n[BWD] == 0
    torch.testing.assert_close(y.cpu(), F.scaled_dot_product_attention(*_qkv(), is_causal=True))


def _mask():
    return torch.ones(6, 9, dtype=torch.bool).tril()


FALLBACK = {
    "attn_mask": (lambda qkv, d: {"attn_mask": _mask().to(d)}, lambda qkv: {"attn_mask": _mask()}),
}


@pytest.mark.parametrize("case", list(FALLBACK))
def test_calls_it_does_not_cover_keep_the_decomposition(devs, case):
    _, det = devs
    qkv, grad = _qkv(), _g(2, 3, 6, 8, seed=3)
    remote_kw, local_kw = FALLBACK[case]
    q, k, v = (t.to(det).requires_grad_() for t in qkv)
    ops = Ops()
    with ops:
        y = F.scaled_dot_product_attention(q, k, v, **remote_kw(qkv, det))
        y.backward(grad.to(det))
    assert ops.n[FWD] == 0 and ops.n[BWD] == 0 and ops.n["aten.bmm.default"] > 0
    assert torch.equal(y.detach().cpu(), _native(qkv, grad, **local_kw(qkv))[0])


@pytest.mark.skipif(not _backward.TORCH_FUNCTION_IN_BACKWARD, reason="GQA keeps the decomposition before torch 2.13")
@pytest.mark.parametrize("hk", [1, 2, 4])
def test_gqa_repeats_key_and_value(devs, hk):
    """GH#254: enable_gqa runs on reflop.sdpa with the key and value heads
    repeated, as PyTorch's GQA repeats them, instead of the decomposition and
    its (B, H, L, S) scores."""
    fast, det = devs
    qkv = (_g(2, 4, 6, 8), _g(2, hk, 9, 8, seed=1), _g(2, hk, 9, 8, seed=2))
    grad = _g(2, 4, 6, 8, seed=3)
    want = _native(qkv, grad, is_causal=True, enable_gqa=True)
    for dev in (det, fast):
        n, got = _run(dev, qkv, grad, is_causal=True, enable_gqa=True)
        assert n[FWD] == 1 and n[BWD] == 1 and n["aten.bmm.default"] == 0, n
        for w, x in zip(want, got):
            torch.testing.assert_close(x, w, atol=1e-5, rtol=1e-5)


def test_dropout_keeps_the_decomposition(devs):
    _, det = devs
    q, k, v = (t.to(det) for t in _qkv())
    ops = Ops()
    with ops:
        F.scaled_dot_product_attention(q, k, v, dropout_p=0.5)
    assert ops.n[FWD] == 0


@pytest.mark.parametrize("shapes", [((3, 6, 8), (3, 9, 8), (3, 9, 8)), ((2, 3, 6, 8), (1, 3, 9, 8), (1, 3, 9, 8))],
                         ids=["3-d", "broadcast"])
def test_other_shapes_keep_the_decomposition(devs, shapes):
    _, det = devs
    ts = [_g(*s, seed=i) for i, s in enumerate(shapes)]
    ops = Ops()
    with ops:
        y = F.scaled_dot_product_attention(*(t.to(det) for t in ts))
    assert ops.n[FWD] == 0
    with sdpa_kernel(SDPBackend.MATH):
        assert torch.equal(y.cpu(), F.scaled_dot_product_attention(*ts))


def test_math_backend_keeps_the_decomposition(devs):
    _, det = devs
    qkv, grad = _qkv(), _g(2, 3, 6, 8, seed=3)
    n, got = _run(det, qkv, grad, ctx=sdpa_kernel(SDPBackend.MATH), is_causal=True)
    assert n[FWD] == 0 and n[BWD] == 0
    for w, x in zip(_native(qkv, grad, is_causal=True), got):
        assert torch.equal(w, x)


def test_server_without_the_ops_keeps_the_decomposition(devs):
    from reflop.tensor import _session_for

    _, det = devs
    sess = _session_for(det)
    saved = set(sess.enabled)
    sess.enabled -= {FWD, BWD}
    try:
        n, got = _run(det, _qkv(), _g(2, 3, 6, 8, seed=3), is_causal=True)
    finally:
        sess.enabled = saved
    assert n[FWD] == 0 and n[BWD] == 0
    for w, x in zip(_native(_qkv(), _g(2, 3, 6, 8, seed=3), is_causal=True), got):
        assert torch.equal(w, x)


def test_autocast_runs_it_in_bfloat16(devs):
    fast, _ = devs
    qkv, grad = _qkv(), _g(2, 3, 6, 8, seed=3)
    q, k, v = (t.to(fast).requires_grad_() for t in qkv)
    ops = Ops()
    with torch.autocast("reflop", dtype=torch.bfloat16), ops:
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert ops.n[FWD] == 1 and y.dtype == torch.bfloat16
    y.float().backward(grad.to(fast))
    assert q.grad.dtype == torch.float32
    want = F.scaled_dot_product_attention(*(t.bfloat16() for t in qkv), is_causal=True)
    torch.testing.assert_close(y.cpu(), want, atol=3e-2, rtol=3e-2)


def test_local_placement_runs_the_reference(devs):
    import reflop

    _, det = devs
    qkv = _qkv()
    q, k, v = (t.to(det) for t in qkv)
    with reflop.placement("local"):
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(torch.as_tensor(y.cpu()), F.scaled_dot_product_attention(*qkv, is_causal=True))


@pytest.mark.parametrize("causal", [False, True])
def test_double_backward_matches_math(devs, causal):
    """A gradient penalty differentiates the attention gradients: with
    create_graph=True the backward records differentiable ops, as the
    decomposition did, instead of the reflop.sdpa_backward node."""
    _, det = devs
    qkv, w = _qkv(), _g(2, 3, 6, 8, seed=5)

    def penalty(q, k, v, w):
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        gq, gk = torch.autograd.grad((y * w).sum(), (q, k), create_graph=True)
        (gq.pow(2).sum() + gk.pow(2).sum() + y.sum()).backward()

    q, k, v = (t.to(det).requires_grad_() for t in qkv)
    penalty(q, k, v, w.to(det))
    qn, kn, vn = (t.clone().requires_grad_() for t in qkv)
    with sdpa_kernel(SDPBackend.MATH):
        penalty(qn, kn, vn, w)
    for a, b in ((q, qn), (k, kn), (v, vn)):
        torch.testing.assert_close(a.grad.cpu(), b.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not _backward.TORCH_FUNCTION_IN_BACKWARD, reason="needs torch 2.13's _skip_one_hop_torch_function")
@pytest.mark.parametrize("gqa", [False, True])
def test_checkpoint_recompute_records_the_node_again(devs, gqa):
    """GH#254: the backward of a non-reentrant activation checkpoint reruns
    the block on PyTorch's autograd thread, and must save what the forward
    saved. It used to take the decomposition there (no __torch_function__ on
    that thread), and torch.utils.checkpoint refused the mismatch."""
    _, det = devs
    hk = 1 if gqa else 3
    w0 = _g(8, 8 * (3 + 2 * hk), seed=4)
    x0 = _g(2, 6, 8, seed=5)

    def block(x, w):
        q, k, v = (x @ w).split([24, 8 * hk, 8 * hk], -1)
        q, k, v = (t.unflatten(-1, (-1, 8)).transpose(1, 2) for t in (q, k, v))
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=gqa)

    def grads(dev, ctx=None):
        w = w0.to(dev).requires_grad_()
        with ctx or contextlib.nullcontext():
            checkpoint(block, x0.to(dev), w, use_reentrant=False).sum().backward()
        return w.grad.cpu()

    ops = Ops()
    got = grads(det, ops)
    assert ops.n[FWD] == 2 and ops.n[BWD] == 1, ops.n  # forward, recompute; one backward
    torch.testing.assert_close(got, grads("cpu", sdpa_kernel(SDPBackend.MATH)), atol=1e-5, rtol=1e-5)
