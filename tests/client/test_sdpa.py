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
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._python_dispatch import TorchDispatchMode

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
    "enable_gqa": (lambda qkv, d: {"enable_gqa": True}, lambda qkv: {"enable_gqa": True}),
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


@pytest.mark.parametrize("T,uses_op", [(256, True), (5, False)])
def test_captured_step_matches_eager(devs, T, uses_op):
    """Inside reflop.capture a CPU session records reflop.sdpa only where CPU
    flash beats the decomposition's replay (from 256 tokens for float32,
    ADR-071); eager steps always record it."""
    import reflop

    fast, _ = devs
    torch.manual_seed(0)

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv, self.proj = nn.Linear(16, 48), nn.Linear(16, 16)

        def forward(self, x):
            q, k, v = (t.view(2, T, 2, 8).transpose(1, 2) for t in self.qkv(x).split(16, dim=2))
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.proj(y.transpose(1, 2).reshape(2, T, 16))

    eager, cap = Attn(), Attn()
    cap.load_state_dict(eager.state_dict())
    eager, cap = eager.to(fast), cap.to(fast)
    oe, oc = (torch.optim.SGD(m.parameters(), 0.1) for m in (eager, cap))
    x = _g(2, T, 16, seed=4).to(fast)

    def step(m, o):
        o.zero_grad(set_to_none=False)
        loss = m(x).pow(2).mean()
        loss.backward()
        o.step()
        return loss

    s = reflop.capture(lambda: step(cap, oc))
    for _ in range(6):
        eo, co = Ops(), Ops()
        with eo:
            le = step(eager, oe)
        with co:
            lc = s()
        torch.testing.assert_close(le.cpu(), lc.cpu(), atol=1e-6, rtol=1e-5)
        assert eo.n[FWD] == 1 and eo.n[BWD] == 1
    assert s.replays >= 3
    s2 = reflop.capture(lambda: step(cap, oc))
    co = Ops()
    with co:
        s2()
    assert (co.n[FWD] > 0) == uses_op and (co.n[BWD] > 0) == uses_op


def test_captured_deterministic_session_keeps_the_decomposition(devs):
    """The math path's recomputed forward lost to the decomposition's replay
    everywhere (ADR-071); eager calls still record the op."""
    import reflop

    _, det = devs
    q = _g(2, 3, 256, 8).to(det).requires_grad_()

    def step():
        return torch.autograd.grad(F.scaled_dot_product_attention(q, q, q).sum(), q)[0]

    co, eo = Ops(), Ops()
    with co:
        reflop.capture(step)()
    with eo:
        step()
    assert FWD not in co.n and eo.n[FWD] == 1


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
