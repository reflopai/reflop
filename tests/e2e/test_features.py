# SPDX-License-Identifier: Apache-2.0
"""Optimizer, capture and mixed-precision paths match plain PyTorch."""

from __future__ import annotations

import os

import pytest
import reflop
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() and os.environ.get("REFLOP_TEST_DEVICE", "cuda") == "cuda" else "cpu"
X = torch.randn(32, 16, generator=torch.Generator().manual_seed(1))
Y = torch.randint(0, 4, (32,), generator=torch.Generator().manual_seed(2))


@pytest.fixture(scope="module")
def dev():
    return reflop.device(index=5, local=DEVICE)


def mk():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))


def tol():
    return 1e-4 if DEVICE == "cuda" else 1e-6


def test_fused_adamw(dev):
    m, r = mk().to(dev), mk()
    o = torch.optim.AdamW(m.parameters(), 1e-2, fused=True)
    ro = torch.optim.AdamW(r.parameters(), 1e-2)
    for _ in range(3):
        loss = F.cross_entropy(m(X.to(dev)), Y.to(dev))
        o.zero_grad()
        loss.backward()
        o.step()
        rl = F.cross_entropy(r(X), Y)
        ro.zero_grad()
        rl.backward()
        ro.step()
    assert abs(loss.item() - rl.item()) < tol()


def test_foreach_optimizer_step_stays_eligible_for_a_cuda_graph(dev):
    # Since ADR-118 one foreach node updates every parameter, so the live
    # suite's captured autoencoder step (momentum SGD) fell to 26 and 20
    # nodes, under MIN_NODES, and lost its CUDA graph: 15-25 % slower per
    # step (GH#219). A foreach node now counts once per tensor.
    from reflop import session as rsession
    from reflop_worker import cudagraphs

    torch.manual_seed(0)
    m = nn.Sequential(nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
                      nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(32, 3, 4, 2, 1)).to(dev)
    o = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9)

    def step(x):
        o.zero_grad(set_to_none=True)
        loss = F.mse_loss(m(x), x)
        loss.backward()
        o.step()
        return loss

    s = reflop.capture(step)
    x = torch.randn(4, 3, 32, 32, generator=torch.Generator().manual_seed(3)).to(dev)
    for _ in range(4):
        s(x)
    reflop.synchronize()
    sizes = []
    for prog in rsession.by_index(5).conn.worker.programs.values():
        plans = getattr(prog, "_compiled", (None,))[0]
        if plans is None or not any(p[1].op.name.startswith("aten._foreach_") for p in plans):
            continue
        sizes.append(len(plans))
        assert cudagraphs.GraphCache.groups(plans, cudagraphs.GraphCache.cut_nodes(prog)) is not None, len(plans)
    assert sizes and min(sizes) < cudagraphs.MIN_NODES, sizes


_FUSED_TENSOR_LR = {
    "adam": lambda p, lr, **k: torch.optim.Adam(p, lr, **k),
    "adamw-amsgrad": lambda p, lr, **k: torch.optim.AdamW(p, lr, amsgrad=True, **k),
    "sgd-momentum": lambda p, lr, **k: torch.optim.SGD(p, lr, momentum=0.9, nesterov=True, **k),
    "adagrad": lambda p, lr, **k: torch.optim.Adagrad(p, lr, **k),
}


@pytest.mark.parametrize("kind", _FUSED_TENSOR_LR)
def test_fused_tensor_lr_is_captured_without_reads(dev, kind):
    # A tensor lr makes the fused optimizers call aten._fused_*_.tensor_lr,
    # which ran on the Guest's CPU every step and made reflop.capture refuse
    # the step (GH#190). Now it is one server node that reads lr on the
    # device, so the step replays and a new lr needs no recapture.
    import warnings

    make = _FUSED_TENSOR_LR[kind]
    m, r = mk().to(dev), mk()
    lr = torch.tensor(1e-2).to(dev)
    o = make(m.parameters(), lr, fused=True)
    ro = make(r.parameters(), 1e-2)

    def step(x, y):
        o.zero_grad(set_to_none=False)
        loss = F.cross_entropy(m(x), y)
        loss.backward()
        o.step()
        return loss

    s = reflop.capture(step)
    x, y = X.to(dev), Y.to(dev)
    reflop.synchronize()
    before = dict(reflop.stats()[5])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*running it on the client CPU")
        for i in range(6):
            if i == 3:
                lr.fill_(5e-3)
                for g in ro.param_groups:
                    g["lr"] = 5e-3
            loss = s(x, y)
            rl = F.cross_entropy(r(X), Y)
            ro.zero_grad()
            rl.backward()
            ro.step()
    reflop.synchronize()
    assert reflop.stats()[5]["bytes_down"] == before["bytes_down"]
    assert s.replays >= 3
    for p, q in zip(m.parameters(), r.parameters(), strict=True):
        torch.testing.assert_close(p.cpu(), q, rtol=max(tol(), 1e-5), atol=max(tol(), 1e-5))
    assert abs(loss.item() - rl.item()) < max(tol(), 1e-5)


@pytest.mark.filterwarnings("error:.*running it on the client CPU")
def test_fused_tensor_lr_on_a_server_without_the_ops(dev, monkeypatch):
    # A reflopd that predates the .tensor_lr ops still gets the step on the
    # server, with lr read as a float.
    from reflop.session import Session

    real = Session.op_enabled
    monkeypatch.setattr(Session, "op_enabled", lambda self, n: not n.endswith(".tensor_lr") and real(self, n))
    m, r = mk().to(dev), mk()
    o = torch.optim.AdamW(m.parameters(), torch.tensor(1e-2).to(dev), fused=True)
    ro = torch.optim.AdamW(r.parameters(), 1e-2)
    for _ in range(3):
        loss = F.cross_entropy(m(X.to(dev)), Y.to(dev))
        o.zero_grad()
        loss.backward()
        o.step()
        rl = F.cross_entropy(r(X), Y)
        ro.zero_grad()
        rl.backward()
        ro.step()
    assert abs(loss.item() - rl.item()) < tol()


@pytest.mark.parametrize("opt", [
    lambda p: torch.optim.Adam(p, 1e-2, foreach=True),
    lambda p: torch.optim.NAdam(p, 1e-2, foreach=True),
    lambda p: torch.optim.RAdam(p, 1e-2, foreach=True),
])
def test_foreach_optimizers(dev, opt):
    # Their step sizes are Scalar[] arguments (_foreach_addcdiv_.ScalarList),
    # which failed with an internal error on every execute (GH#126).
    m, r = mk().to(dev), mk()
    o, ro = opt(m.parameters()), opt(r.parameters())
    for _ in range(3):
        loss = F.cross_entropy(m(X.to(dev)), Y.to(dev))
        o.zero_grad()
        loss.backward()
        o.step()
        rl = F.cross_entropy(r(X), Y)
        ro.zero_grad()
        rl.backward()
        ro.step()
    assert abs(loss.item() - rl.item()) < tol()
    for p, q in zip(m.parameters(), r.parameters(), strict=True):
        torch.testing.assert_close(p.cpu(), q, rtol=tol(), atol=tol())


_SCALAR_LIST_OPS = [
    lambda xs, s: torch._foreach_add(xs, s),
    lambda xs, s: torch._foreach_sub(xs, s),
    lambda xs, s: torch._foreach_mul(xs, s),
    lambda xs, s: torch._foreach_div(xs, s),
    lambda xs, s: torch._foreach_addcmul(xs, xs, xs[::-1], s),
    lambda xs, s: torch._foreach_addcdiv(xs, xs, xs[::-1], s),
    lambda xs, s: torch._foreach_lerp(xs, xs[::-1], s),
    lambda xs, s: torch._foreach_maximum(xs, s),
    lambda xs, s: torch._foreach_minimum(xs, s),
    lambda xs, s: torch._foreach_clamp_min(xs, s),
    lambda xs, s: torch._foreach_clamp_max(xs, s),
    lambda xs, s: torch._foreach_pow(xs, s),
    lambda xs, s: (torch._foreach_mul_(xs, s), xs)[1],
]


@pytest.mark.parametrize("fn", _SCALAR_LIST_OPS)
def test_foreach_scalar_lists(dev, fn):
    # Every element is a scalar graph input; values change between calls.
    for s in ([0.5, 2, -1.5], [3.0, -1, 0.25], [1, 2, float("inf")]):
        xs = [torch.randn(4, 3, generator=torch.Generator().manual_seed(k)) for k in range(3)]
        want = fn([x.clone() for x in xs], s)
        got = fn([x.to(dev) for x in xs], s)
        for a, b in zip(got, want, strict=True):
            assert a.dtype == b.dtype
            torch.testing.assert_close(a.cpu(), b, rtol=tol(), atol=tol(), equal_nan=True)


def test_capture_with_capturable_adamw(dev):
    m, r = mk().to(dev), mk()
    o = torch.optim.AdamW(m.parameters(), 1e-2, capturable=True)
    ro = torch.optim.AdamW(r.parameters(), 1e-2)

    def step(x, y):
        o.zero_grad(set_to_none=False)
        loss = F.cross_entropy(m(x), y)
        loss.backward()
        o.step()
        return loss

    s = reflop.capture(step)
    x, y = X.to(dev), Y.to(dev)
    for _ in range(6):
        loss = s(x, y)
        rl = F.cross_entropy(r(X), Y)
        ro.zero_grad()
        rl.backward()
        ro.step()
    assert s.replays >= 3
    # capturable=True computes bias corrections with tensor ops, the reference
    # with Python floats: equal up to float32 rounding.
    assert abs(loss.item() - rl.item()) < max(tol(), 1e-5)


def test_capture_uploads_cpu_batches_inside_the_step(dev):
    m, r = mk().to(dev), mk()
    o = torch.optim.SGD(m.parameters(), 0.1, momentum=0.9)
    ro = torch.optim.SGD(r.parameters(), 0.1, momentum=0.9)

    def step(x, y):
        o.zero_grad(set_to_none=True)
        loss = F.cross_entropy(m(x.to(dev)), y.to(dev))
        loss.backward()
        o.step()
        return loss

    s = reflop.capture(step)
    g = torch.Generator().manual_seed(3)
    for _ in range(6):
        x, y = torch.randn(32, 16, generator=g), torch.randint(0, 4, (32,), generator=g)
        loss = s(x, y)
        rl = F.cross_entropy(r(x), y)
        ro.zero_grad()
        rl.backward()
        ro.step()
        assert abs(loss.item() - rl.item()) < tol()
    assert s.replays >= 3


def test_capture_binds_tensors_inside_dict_arguments(dev):
    # A dataset batch is a dict of tensors.
    m, r = mk().to(dev), mk()
    o = torch.optim.SGD(m.parameters(), 0.1, momentum=0.9)
    ro = torch.optim.SGD(r.parameters(), 0.1, momentum=0.9)

    def step(b):
        o.zero_grad(set_to_none=True)
        loss = F.cross_entropy(m(b["x"]), b["y"])
        loss.backward()
        o.step()
        return loss

    s = reflop.capture(step)
    g = torch.Generator().manual_seed(4)
    for _ in range(6):
        x, y = torch.randn(32, 16, generator=g), torch.randint(0, 4, (32,), generator=g)
        loss = s({"x": x.to(dev), "y": y.to(dev)})
        rl = F.cross_entropy(r(x), y)
        ro.zero_grad()
        rl.backward()
        ro.step()
        assert abs(loss.item() - rl.item()) < tol()
    assert s.replays >= 3


def test_capture_refuses_drifting_scalars(dev):
    m = mk().to(dev)
    o = torch.optim.Adam(m.parameters(), 1e-2)

    def step(x, y):
        o.zero_grad(set_to_none=False)
        loss = F.cross_entropy(m(x), y)
        loss.backward()
        o.step()
        return loss

    s = reflop.capture(step)
    with pytest.raises(reflop.CaptureError):
        for _ in range(4):
            s(X.to(dev), Y.to(dev))


def test_autocast_bf16(dev):
    m = mk().to(dev)
    with torch.autocast("reflop", dtype=torch.bfloat16):
        out = m(X.to(dev))
        loss = F.cross_entropy(out, Y.to(dev))
    assert out.dtype == torch.bfloat16 and loss.dtype == torch.float32
    loss.backward()
    assert m[0].weight.grad.dtype == torch.float32


def test_grad_scaler(dev):
    m = mk().to(dev)
    o = torch.optim.SGD(m.parameters(), 0.1)
    sc = torch.amp.GradScaler("reflop")
    first = None
    for _ in range(5):
        with torch.autocast("reflop", dtype=torch.float16):
            loss = F.cross_entropy(m(X.to(dev)), Y.to(dev))
        o.zero_grad()
        sc.scale(loss).backward()
        sc.step(o)
        sc.update()
        first = first if first is not None else loss.item()
    assert loss.item() < first
    assert sc.get_scale() > 0


def test_capture_stays_eager_and_warns_when_the_step_mutates_a_cpu_argument(dev):
    # Replaying would skip the CPU-side x.mul_(2). Two equal batches followed
    # by a different one must not replay a baked-in copy of the first.
    w = torch.ones(4, device=dev)

    def step(x):
        x.mul_(2)
        return (x.to(dev) * w).sum()

    s = reflop.capture(step)
    with pytest.warns(RuntimeWarning, match="modifies a CPU argument in place"):
        for i in range(6):
            v = 1.0 if i < 3 else 5.0
            assert s(torch.full((4,), v)).item() == 8 * v
    assert s.replays == 0


def test_capture_still_replays_when_the_step_mutates_a_device_argument(dev):
    w = torch.ones(4, device=dev)

    def step(acc, x):
        acc.add_(x)
        return (acc * w).sum()

    s = reflop.capture(step)
    acc = torch.zeros(4).to(dev)
    for _ in range(6):
        loss = s(acc, torch.ones(4).to(dev))
    assert loss.item() == 24 and s.replays >= 3


def test_graph_larger_than_the_device_is_torch_out_of_memory(dev):
    with pytest.raises(torch.OutOfMemoryError, match="bytes of device memory") as e:
        torch.empty(1 << 40, dtype=torch.uint8, device=dev).sum().item()
    assert isinstance(e.value, reflop.OutOfMemoryError)
    assert "earlier" not in str(e.value)
    assert torch.ones(2, device=dev).sum().item() == 2  # the session still works


def test_capture_recaptures_after_a_shape_change(dev):
    # Regression: after a new batch shape the old plan stayed, and the second
    # call with the new shape replayed it (BINDING: "bound tensor is
    # [16,784], the graph expects [32,784]").
    w = torch.arange(784, dtype=torch.float32).to(dev)

    def step(x):
        return (x * w).sum(dim=1)

    s = reflop.capture(step)
    g = torch.Generator().manual_seed(4)
    for b in (32, 32, 32, 16, 16, 16, 16, 32, 32, 32):
        x = torch.randn(b, 784, generator=g)
        out = s(x.to(dev))
        assert out.shape == (b,)
        torch.testing.assert_close(out.cpu(), (x * torch.arange(784, dtype=torch.float32)).sum(dim=1),
                                   atol=1e-3, rtol=1e-4)
    # Replays: the third 32, the last two 16s, the last 32.
    assert s.replays == 4
