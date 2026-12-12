# SPDX-License-Identifier: Apache-2.0
"""The layouts reflop.sdpa hands the fused CUDA kernels (ADR-122, GH#187).

Regression (GH#187): `.contiguous()` returns a contiguous tensor as it is,
whatever its start address, so a view that starts one element into its
storage reached the flash kernel, which faulted with "misaligned address" and
lost the worker's CUDA context; the efficient kernel refused it ("no kernel
found to launch"), as it refuses strides that are not a multiple of 16 bytes
on size-1 dims. Now an argument reaches a fused kernel as it is only if it
starts 16-byte aligned, every stride is a multiple of 16 bytes, its last
stride is 1 and it is contiguous or the (B, L, H, E) rows PyTorch's attention
modules pass; anything else is copied into a fresh contiguous tensor. Both
give the same bits.
"""

from __future__ import annotations

import pytest
import torch
from helpers import INTS, NONE, B, I, graph, make_session, run, tin, tnode
from reflop_worker import natives
from reflop_worker._pb import compute_pb2 as cpb

CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs CUDA")


def _blhe(b, h, l_, e, dt=torch.float32, device="cpu", pad=0, offset=0):
    """(B, H, L, E) rows of a (B, L, H*E + pad) buffer, from element `offset`."""
    base = torch.zeros(b * l_ * (h * e + pad) + offset, dtype=dt, device=device)
    return base[offset:].view(b, l_, h * e + pad)[..., :h * e].view(b, l_, h, e).transpose(1, 2)


# ---------------------------------------------------------------- the rule (runs anywhere)


@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16, torch.float16], ids=str)
def test_rule_takes_the_layouts_models_pass(dt):
    contiguous = torch.zeros(2, 3, 8, 16, dtype=dt)
    assert natives._kernel_ready(contiguous)
    assert natives._kernel_ready(_blhe(2, 3, 8, 16, dt))             # x.view(B, L, H, E).transpose(1, 2)
    assert natives._kernel_ready(_blhe(2, 3, 8, 16, dt, pad=16))     # q of a packed qkv projection


@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16, torch.float16], ids=str)
def test_rule_refuses_what_the_kernels_fault_on_or_refuse(dt):
    a = 16 // torch.empty(0, dtype=dt).element_size()
    flat = torch.zeros(2 * 3 * 8 * 16 + 1, dtype=dt)
    assert not natives._kernel_ready(flat[1:].view(2, 3, 8, 16))     # contiguous, start not 16-byte aligned
    assert not natives._kernel_ready(_blhe(2, 3, 8, 16, dt, offset=1))
    assert not natives._kernel_ready(_blhe(2, 3, 8, 16, dt, pad=1))  # row stride not a multiple of 16 bytes
    one = torch.zeros(1, 1, 1, 16 + a + 1, dtype=dt)[..., :16]       # size-1 dims, odd strides: still "contiguous"
    assert one.is_contiguous() and not natives._kernel_ready(one)
    assert not natives._kernel_ready(torch.zeros(2, 3, 16, 8, dtype=dt).transpose(2, 3))  # last stride not 1
    assert not natives._kernel_ready(torch.zeros(2, 8, 16, 3, dtype=dt).permute(0, 3, 1, 2)[..., :8])
    expanded = torch.zeros(1, 3, 8, 16, dtype=dt).expand(2, 3, 8, 16)  # batch stride 0: rows overlap
    assert not natives._kernel_ready(expanded)
    huge = torch.empty_strided((2, 1, 1, 16), (1 << 31, 16, 16, 1), dtype=dt, device="meta")
    assert not natives._kernel_ready(huge)                           # elements span 2**31 or more


def test_refused_inputs_become_fresh_contiguous_copies():
    flat = torch.arange(2 * 3 * 8 * 16 + 1, dtype=torch.float32)
    q = flat[1:].view(2, 3, 8, 16)
    c = natives._kernel_input(q, True)
    assert c is not q and torch.equal(c, q) and c.is_contiguous() and c.data_ptr() % 16 == 0
    ok = _blhe(2, 3, 8, 16)
    assert natives._kernel_input(ok, True) is ok
    assert natives._kernel_input(ok, False).is_contiguous()  # CPU flash: contiguous as before


# ---------------------------------------------------------------- the kernels


@pytest.fixture(scope="module")
def fused():
    if not CUDA:
        pytest.skip("needs CUDA")
    from reflop_worker import core

    natives.CUDA_FUSED.update(core.probe_fused_attention(torch.device("cuda")))
    prev, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    yield natives
    torch.use_deterministic_algorithms(prev, warn_only=warn)


def _layouts(b, h, l_, e, dt):
    g = torch.Generator(device="cuda").manual_seed(l_ * 31 + e)

    def fill(t):
        t.copy_(torch.randn(t.shape, generator=g, device="cuda").to(dt))
        return t

    flat = torch.empty(b * h * l_ * e + 1, dtype=dt, device="cuda")
    yield "contiguous", fill(torch.empty(b, h, l_, e, dtype=dt, device="cuda"))
    yield "misaligned contiguous", fill(flat[1:].view(b, h, l_, e))
    yield "blhe", fill(_blhe(b, h, l_, e, dt, "cuda"))
    yield "qkv slice", fill(_blhe(b, h, l_, e, dt, "cuda", pad=2 * h * e))
    yield "misaligned qkv slice", fill(_blhe(b, h, l_, e, dt, "cuda", pad=2 * h * e, offset=1))
    yield "odd row stride", fill(_blhe(b, h, l_, e, dt, "cuda", pad=3))
    if b == 1 and h == 1:
        buf = torch.empty(l_ * e + 64, dtype=dt, device="cuda")
        yield "size-1 dims, odd strides", fill(buf.as_strided((1, 1, l_, e), (13, 7, e, 1)))


def _alive():
    torch.ones(1, device="cuda").sum().item()  # raises if the context was lost


def _fresh(ts):
    return [t.clone(memory_format=torch.contiguous_format) for t in ts]


@needs_cuda
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16, torch.float32], ids=str)
@pytest.mark.parametrize("shape", [(2, 3, 64, 32), (1, 1, 17, 64), (2, 2, 33, 128)], ids=str)
@pytest.mark.parametrize("causal", [False, True])
def test_every_layout_gives_the_contiguous_result(fused, dt, shape, causal):
    """Through the worker's own sdpa/sdpa_backward: forward and gradients
    bit for bit those of fresh contiguous copies, and the context lives."""
    b, h, l_, e = shape
    for name, x in _layouts(b, h, l_, e, dt):
        others = _fresh([x * 0.5, x.flip(-1), x * -0.25])
        for g, q, k, v in ((others[2], x, others[0], others[1]), (x, x, x, x)):
            kind = fused.kernel(q, k, v, causal, "cuda")
            # A GPU without an efficient bfloat16 build (T4, GH#235) runs bf16 on math.
            assert kind in (("flash", "efficient") if dt in fused.CUDA_FUSED["efficient"] else ("math",)), (name, kind)
            fq, fk, fv, fg = _fresh([q, k, v, g])
            want = (fused.sdpa(fq, fk, fv, causal), *fused.sdpa_backward(fg, fq, fk, fv, causal))
            got = (fused.sdpa(q, k, v, causal), *fused.sdpa_backward(g, q, k, v, causal))
            torch.cuda.synchronize()
            for w, y, what in zip(want, got, ("out", "dq", "dk", "dv")):
                assert torch.equal(w, y), f"{name} {kind} {what}"
                assert y.is_contiguous()
        _alive()


@needs_cuda
def test_a_misaligned_view_through_a_cuda_worker(fused):
    """GH#187 end to end: validated view ops make a misaligned contiguous q,
    k and v; the execute succeeds with the aligned result instead of losing
    the session."""
    s = make_session("cuda")
    assert "fused_attention" in s.caps
    b, h, l_, e = 2, 2, 32, 64
    n = b * h * l_ * e
    for dt in (torch.bfloat16, torch.float32):
        flat = torch.randn(3 * n + 1, dtype=torch.float32).to(dt)
        nodes = []
        for j in range(3):
            nodes.append(("aten.slice.Tensor", [tin(0), I(0), I(1 + j * n), I(1 + (j + 1) * n), I(1)]))
            nodes.append(("aten.view.default", [tnode(2 * j), INTS(b, h, l_, e)]))
        nodes.append(("reflop.sdpa.default", [tnode(1), tnode(3), tnode(5), B(True), NONE]))
        g = graph(s, [(dt, (3 * n + 1,))], nodes, [(dt, (b, h, l_, e))])
        r = run(s, g, [flat])
        assert isinstance(r, cpb.ExecuteResult), r
        from helpers import decode

        q, k, v = (flat[1 + j * n:1 + (j + 1) * n].view(b, h, l_, e).cuda() for j in range(3))  # fresh, aligned
        want = natives.sdpa(q, k, v, True).cpu()
        assert torch.equal(decode(r.returned[0]), want)
        _alive()
