# SPDX-License-Identifier: Apache-2.0
"""torch.backends.cuda.can_use_*_attention for reflop tensors (ADR-172):
the answer is whether the worker's reflop.sdpa runs that kernel for the
params (W8 decision 2), from the worker's probe in the session's
capabilities (sdpa_flash, sdpa_efficient_<dtype>)."""

from __future__ import annotations

import itertools
import warnings
from types import SimpleNamespace

import pytest
import reflop
import torch
from reflop import attention, session
from torch.backends.cuda import SDPAParams

FLASH = {"sdpa_flash", "sdpa_efficient_float16", "sdpa_efficient_bfloat16", "sdpa_efficient_float32"}
NO_FLASH = {"sdpa_efficient_float32"}


@pytest.fixture(scope="module")
def dev():
    return reflop.device(index=112, local="cpu")


def _p(dev, dt=torch.float16, L=8, S=8, e=64, causal=False, mask=None, p=0.0, h=2, hk=2, gqa=False):
    q = torch.zeros(1, h, L, e, dtype=dt).to(dev)
    k = torch.zeros(1, hk, S, e, dtype=dt).to(dev)
    return SDPAParams(q, k, k, mask, p, causal, gqa)


def _ask(monkeypatch, params, which, caps=FLASH, deterministic=False, debug=False, cuda=True):
    sess = session.of_device(params.query.device)
    monkeypatch.setattr(sess, "caps", SimpleNamespace(capabilities=sorted(caps)))
    if cuda:  # the in-process session is the CPU's: answer as a CUDA one would
        from reflop._pb import graph_pb2

        monkeypatch.setattr(sess, "gdevice", graph_pb2.Device(kind=graph_pb2.DEVICE_CUDA))
    return attention.can_use(params, which, debug, sess, deterministic)


def test_the_kernel_the_worker_runs(dev, monkeypatch):
    ask = lambda *a, **k: _ask(monkeypatch, *a, **k)  # noqa: E731
    assert ask(_p(dev), "flash") and not ask(_p(dev), "efficient")
    assert not ask(_p(dev, torch.float32), "flash") and ask(_p(dev, torch.float32), "efficient")
    assert ask(_p(dev), "efficient", NO_FLASH) is False  # float16 has no efficient kernel there: math
    assert ask(_p(dev, L=8, S=16, causal=True), "efficient")  # flash aligns is_causal bottom-right
    assert not ask(_p(dev, e=60), "flash") and not ask(_p(dev, e=60), "efficient")
    assert not ask(_p(dev), "flash", deterministic=True)
    assert not ask(_p(dev), "flash", caps=set())  # an Owner that does not report its probe


def test_what_reflop_decomposes_uses_no_fused_kernel(dev, monkeypatch):
    ask = lambda *a, **k: _ask(monkeypatch, *a, **k)  # noqa: E731
    mask = torch.zeros(8, 8, dtype=torch.bool).to(dev)
    assert not ask(_p(dev, mask=mask), "flash")
    assert not ask(_p(dev, p=0.1), "flash")
    assert not ask(_p(dev), "cudnn")
    assert not ask(_p(dev, h=4, hk=2), "flash")  # without enable_gqa the heads must match
    monkeypatch.setattr(attention._backward, "TORCH_FUNCTION_IN_BACKWARD", False)
    assert not ask(_p(dev, h=4, hk=2, gqa=True), "flash")  # decomposed before PyTorch 2.13
    monkeypatch.setattr(attention._backward, "TORCH_FUNCTION_IN_BACKWARD", True)
    assert ask(_p(dev, h=4, hk=2, gqa=True), "flash")


def test_gqa_counts_key_and_value_at_the_querys_heads():
    # sdpa() repeats key and value to the query's heads before the kernel.
    qs, kv = (1, 32, 1, 128), (1, 32, 1 << 20, 128)
    assert attention.kernel(qs, kv, kv, torch.float16, False, FLASH, False)[0] == "math"


def test_debug_says_why(dev, monkeypatch):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert not _ask(monkeypatch, _p(dev, torch.float32), "flash", debug=True)
        assert _ask(monkeypatch, _p(dev), "flash", debug=True)
    assert len(w) == 1 and "runs the efficient kernel" in str(w[0].message)


def test_the_debug_reason_tells_an_old_owner_from_one_without_kernels(dev, monkeypatch):
    def reason(caps):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            assert not _ask(monkeypatch, _p(dev), "flash", caps=caps, debug=True)
        return str(w[0].message)

    assert "needs reflopd" in reason({"fused_attention"})  # fused kernels, but an older reflopd
    for caps in (set(), {"linalg"}):  # a CPU worker, or a GPU with no fused kernel
        assert "runs no fused attention kernel" in reason(caps)


def test_other_tensors_get_pytorchs_answer(dev):
    cpu = torch.zeros(1, 2, 8, 64)
    sess = session.of_device(dev)
    assert attention.can_use(SDPAParams(cpu, cpu, cpu, None, 0.0, False, False), "flash", False, sess,
                             False) is NotImplemented


def test_the_rule_is_the_workers(monkeypatch):
    """attention.kernel is natives.kernel evaluated on the Guest: the two
    agree over a grid of shapes, dtypes, causal and the deterministic flag."""
    natives = pytest.importorskip("reflop_worker.natives")
    for flash, eff in ((True, (torch.float16, torch.bfloat16, torch.float32)), (False, (torch.float32,)), (False, ())):
        monkeypatch.setattr(natives, "CUDA_FUSED", {"flash": flash, "efficient": frozenset(eff)})
        caps = ({"sdpa_flash"} if flash else set()) | {"sdpa_efficient_" + str(d).removeprefix("torch.") for d in eff}
        for dt, e, ev, (L, S), causal, det in itertools.product(
                (torch.float16, torch.bfloat16, torch.float32, torch.float64), (64, 60, 264), (64, 128),
                ((8, 8), (8, 16), (0, 8)), (False, True), (False, True)):
            q = torch.empty(2, 4, L, e, dtype=dt, device="meta")
            k = torch.empty(2, 4, S, e, dtype=dt, device="meta")
            v = torch.empty(2, 4, S, ev, dtype=dt, device="meta")
            monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda det=det: det)
            want = natives.kernel(q, k, v, causal, "cuda")
            got = attention.kernel(tuple(q.shape), tuple(k.shape), tuple(v.shape), dt, causal, caps, det)[0]
            assert got == want, (flash, eff, dt, e, ev, L, S, causal, det)


@pytest.mark.parametrize("variant", ["upper_left", "lower_right"])
def test_a_causal_bias_mask_gives_pytorchs_values(dev, variant):
    """torch.nn.attention.bias.CausalBias on reflop tensors (found in W8b's
    review): its uninitialized buffer was sent as the mask."""
    import torch.nn.functional as F
    from torch.nn.attention import bias

    g = torch.Generator().manual_seed(0)
    q, k = torch.randn(1, 2, 4, 8, generator=g), torch.randn(1, 2, 8, 8, generator=g)
    mask = getattr(bias, f"causal_{variant}")(4, 8)
    want = F.scaled_dot_product_attention(q, k, k, attn_mask=mask)
    got = F.scaled_dot_product_attention(q.to(dev), k.to(dev), k.to(dev), attn_mask=mask)
    assert torch.allclose(got.cpu(), want, atol=1e-5)


def test_a_causal_bias_with_is_causal_raises_as_natively(dev):
    import torch.nn.functional as F
    from torch.nn.attention import bias

    q = torch.zeros(1, 2, 4, 8)
    mask = bias.causal_upper_left(4, 4)
    with pytest.raises(ValueError, match="causal=True") as native:
        F.scaled_dot_product_attention(q, q, q, attn_mask=mask, is_causal=True)
    with pytest.raises(ValueError, match="causal=True") as remote:
        F.scaled_dot_product_attention(q.to(dev), q.to(dev), q.to(dev), attn_mask=mask, is_causal=True)
    assert str(remote.value) == str(native.value)


def test_a_causal_bias_counts_as_sdpa_runs_it(dev, monkeypatch):
    """can_use_* reads a CausalBias as sdpa() runs it (W8b review)."""
    from torch.nn.attention import bias

    assert _ask(monkeypatch, _p(dev, mask=bias.causal_upper_left(8, 8)), "flash")
    assert _ask(monkeypatch, _p(dev, mask=bias.causal_lower_right(8, 8)), "flash")  # square: is_causal
    assert not _ask(monkeypatch, _p(dev, S=16, mask=bias.causal_lower_right(8, 16)), "flash")  # a real mask


def test_a_cpu_session_has_no_cuda_attention_kernel(dev, monkeypatch):
    assert not _ask(monkeypatch, _p(dev, torch.float32), "efficient", caps={"sdpa_efficient_float32"}, cuda=False)
