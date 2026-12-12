# SPDX-License-Identifier: Apache-2.0
"""reflop.sdpa on a GPU (ADR-071, GH#74 stage 2): the worker runs PyTorch's
flash and efficient attention kernels on inputs it builds itself.

- natives.kernel(), a static rule V5 can apply to metas, picks a fused kernel
  only where PyTorch's own checks (can_use_flash/efficient_attention) agree.
- Results match a float64 math reference for every dtype, causal or not,
  L != S, Ev != E, and scales PyTorch's flash gets wrong (<= 0).
- V5's estimate covers the memory the node really uses.
- Raw graphs run through a CUDA worker, and the client records one node each
  way on a GPU session only for calls the allowlist covers.

Needs CUDA; the kernels' crash cases are fuzzed in subprocesses by
tests/security/fuzz/sdpa_cuda_fuzz.py.
"""

from __future__ import annotations

import itertools

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DEV = torch.device("cuda")
FWD, BWD = "reflop.sdpa.default", "reflop.sdpa_backward.default"
TOL = {torch.float16: 1e-2, torch.bfloat16: 3e-2, torch.float32: 2e-4}


@pytest.fixture(scope="module", autouse=True)
def fused():
    from reflop_worker import core, natives

    natives.CUDA_FUSED.update(core.probe_fused_attention(DEV))
    prev, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    yield natives
    torch.use_deterministic_algorithms(prev, warn_only=warn)


def _qkv(dt, L, S, E, Ev, B=2, H=3, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return tuple(torch.randn(*s, generator=g, device=DEV).to(dt)
                 for s in ((B, H, L, E), (B, H, S, E), (B, H, S, Ev), (B, H, L, Ev)))


SHAPES = [(64, 64, 64, 64), (6, 9, 64, 64), (9, 6, 32, 32), (128, 128, 32, 32), (33, 77, 40, 40), (16, 48, 64, 32),
          (5, 5, 256, 256), (7, 7, 8, 8)]


@pytest.mark.parametrize("dt", list(TOL), ids=str)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape", SHAPES + [(9, 9, 12, 12), (9, 9, 264, 264), (9, 9, 64, 60)], ids=str)
def test_kernel_rule_agrees_with_pytorch(fused, dt, causal, shape):
    from torch.backends.cuda import SDPAParams, can_use_efficient_attention, can_use_flash_attention

    q, k, v, _ = _qkv(dt, *shape)
    p = SDPAParams(q, k, v, None, 0.0, causal, False)
    kind = fused.kernel(q, k, v, causal, "cuda")
    meta = fused.kernel(*(t.to("meta") for t in (q, k, v)), causal, "cuda")
    assert kind == meta  # V5 decides from metas
    if kind == "flash":
        assert can_use_flash_attention(p, False)
    elif kind == "efficient":
        assert can_use_efficient_attention(p, False)
    else:
        e, ev = shape[2], shape[3]
        assert e % 8 or ev % 8 or max(e, ev) > 256 or not can_use_efficient_attention(p, False)
        if dt not in fused.CUDA_FUSED["efficient"]:
            assert not can_use_efficient_attention(p, False)  # no such build on this GPU (T4 bf16, GH#235)


def _ref(q, k, v, g, causal, scale):
    """float64 math on the CPU: a local CUDA backward fails once the reFLOP
    device is registered (GH#55)."""
    q, k, v = (t.cpu().double().requires_grad_() for t in (q, k, v))
    with sdpa_kernel(SDPBackend.MATH):
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)
    return (y, *torch.autograd.grad(y, (q, k, v), g.cpu().double()))


@pytest.mark.parametrize("dt", list(TOL), ids=str)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("scale", [None, 0.3, 0.0, -0.5])
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_fused_results_match_math(fused, dt, causal, scale, shape):
    q, k, v, g = _qkv(dt, *shape)
    kind = fused.kernel(q, k, v, causal, "cuda")
    # A GPU without an efficient bfloat16 build (T4, GH#235) runs bf16 on math.
    assert kind in (("flash", "efficient") if dt in fused.CUDA_FUSED["efficient"] else ("math",))
    got = (fused.sdpa(q, k, v, causal, scale), *fused.sdpa_backward(g, q, k, v, causal, scale))
    for x, w, what in zip(got, _ref(q, k, v, g, causal, scale), ("out", "dq", "dk", "dv")):
        assert x.dtype == dt and x.shape == w.shape and x.is_contiguous(), what
        assert not x.isnan().any(), f"{kind} {what}"
        err = float((x.cpu().double() - w).abs().max() / (w.abs().max() + 1e-6))
        assert err < TOL[dt], f"{kind} {what}: relative error {err:.2e}"


def test_strided_inputs(fused):
    """Models pass q, k, v as (B, L, H, E) memory seen as (B, H, L, E)."""
    q, k, v, g = (t.transpose(1, 2).contiguous().transpose(1, 2) for t in _qkv(torch.bfloat16, 64, 64, 64, 64))
    assert not q.is_contiguous()
    got = (fused.sdpa(q, k, v, True), *fused.sdpa_backward(g, q, k, v, True))
    for x, w in zip(got, _ref(q, k, v, g, True, None)):
        assert float((x.cpu().double() - w).abs().max() / w.abs().max()) < TOL[torch.bfloat16]


def test_deterministic_sessions_take_math(fused):
    q, k, v, _ = _qkv(torch.float32, 16, 16, 64, 64)
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        assert fused.kernel(q, k, v, False, "cuda") == "math"
    finally:
        torch.use_deterministic_algorithms(False)


WS_SHAPES = [(8, 6, 128, 128, 32, 32), (4, 8, 1024, 1024, 64, 64), (2, 4, 2048, 512, 128, 128),
             (2, 4, 512, 2048, 64, 32), (1, 2, 2048, 2048, 256, 256), (16, 16, 256, 256, 8, 8),
             (2, 2, 333, 777, 40, 40)]


@pytest.mark.parametrize("dt", list(TOL), ids=str)
@pytest.mark.parametrize("shape", WS_SHAPES, ids=str)
def test_v5_estimate_covers_the_kernel(fused, dt, shape):
    from reflop_worker import cost

    B, H, L, S, E, Ev = shape
    for causal, strided in itertools.product((False, True), (False, True)):
        q, k, v, g = _qkv(dt, L, S, E, Ev, B=B, H=H)
        if strided:
            q, k, v, g = (t.transpose(1, 2).contiguous().transpose(1, 2) for t in (q, k, v, g))
        for backward in (False, True):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            outs = fused.sdpa_backward(g, q, k, v, causal) if backward else (fused.sdpa(q, k, v, causal),)
            torch.cuda.synchronize()
            used = torch.cuda.max_memory_allocated() - base - sum(t.numel() * t.element_size() for t in outs)
            ins = ([g] if backward else []) + [q, k, v, causal, None]
            metas = [t.to("meta") if isinstance(t, torch.Tensor) else t for t in ins]
            est = cost.WORKSPACE[BWD if backward else FWD](None, metas, [t.to("meta") for t in outs], "cuda")
            assert used <= est, f"causal={causal} strided={strided} backward={backward}: {used} > {est}"
            del outs


# ---------------------------------------------------------------- through a CUDA worker


def test_raw_graphs_run_on_a_cuda_worker():
    from helpers import NONE, B, decode, graph, make_session, run, tin
    from helpers import F as FL
    from reflop_worker import natives
    from reflop_worker._pb import compute_pb2 as cpb

    s = make_session("cuda")
    assert "fused_attention" in s.caps
    dt = torch.bfloat16
    q, k, v, g = (t.cpu() for t in _qkv(dt, 64, 64, 64, 64))
    shp = tuple(q.shape)
    for causal, scale in ((False, NONE), (True, FL(-0.25))):
        fg = graph(s, [(dt, shp)] * 3, [(FWD, [tin(0), tin(1), tin(2), B(causal), scale])], [(dt, shp)])
        r = run(s, fg, [q, k, v])
        assert isinstance(r, cpb.ExecuteResult), r
        sc = None if scale is NONE else -0.25
        want = natives.sdpa(*(t.cuda() for t in (q, k, v)), causal, sc).cpu()
        assert torch.equal(decode(r.returned[0]), want)
        bg = graph(s, [(dt, shp)] * 4, [(BWD, [tin(0), tin(1), tin(2), tin(3), B(causal), scale])], [(dt, shp)] * 3,
                   outputs=[(0, 0), (0, 1), (0, 2)])
        r = run(s, bg, [g, q, k, v])
        assert isinstance(r, cpb.ExecuteResult), r
        for got, w in zip(r.returned, natives.sdpa_backward(*(t.cuda() for t in (g, q, k, v)), causal, sc)):
            assert torch.equal(decode(got), w.cpu())


# ---------------------------------------------------------------- the client on a GPU session


class _Ops(torch.utils._python_dispatch.TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.n: dict = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.n[str(func)] = self.n.get(str(func), 0) + 1
        return func(*args, **(kwargs or {}))


@pytest.fixture(scope="module")
def gpu_devs():
    import reflop

    fast = reflop.device(index=54, local="cuda")
    det = reflop.device(index=55, local="cuda", numerics={"deterministic": True})
    yield fast, det
    reflop.close()


@pytest.mark.parametrize("dt", list(TOL), ids=str)
def test_client_records_one_node_each_way(gpu_devs, dt):
    fast, _ = gpu_devs
    q, k, v, g = (t.cpu() for t in _qkv(dt, 128, 128, 64, 64))
    qr, kr, vr = (t.to(fast).requires_grad_() for t in (q, k, v))
    ops = _Ops()
    with ops:
        y = F.scaled_dot_product_attention(qr, kr, vr, is_causal=True)
        y.backward(g.to(fast))
    assert ops.n.get(FWD) == 1 and ops.n.get(BWD) == 1, ops.n
    want = _ref(q, k, v, g, True, None)
    for x, w in zip((y.detach(), qr.grad, kr.grad, vr.grad), want):
        assert float((x.cpu().double() - w).abs().max() / w.abs().max()) < TOL[dt]


def test_capture_trial_picks_a_variant_and_trains_like_eager(gpu_devs):
    """reflop.capture times reflop.sdpa against the decomposition on the GPU
    (ADR-072): the trial finishes, caches a choice, and every step of it,
    timed or recorded, trains like eager steps."""
    import reflop
    from reflop.tensor import _session_for

    fast, _ = gpu_devs
    sess = _session_for(fast)
    assert "timed_execute" in sess.caps.capabilities
    torch.manual_seed(0)
    lin = torch.nn.Linear(64, 192).to(fast)
    x = torch.randn(4, 128, 64).to(fast)

    def step():
        q, k, v = (t.view(4, 128, 4, 16).transpose(1, 2) for t in lin(x).split(64, dim=2))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return torch.autograd.grad(y.pow(2).mean(), lin.weight)[0]

    s = reflop.capture(step)
    want = step().cpu()
    for _ in range(30):
        torch.testing.assert_close(s().cpu(), want, atol=1e-4, rtol=1e-4)
    assert s.tune is None and s.plan is not None
    assert set(sess.attention_choice.values()) <= {"op", "decomp"} and sess.attention_choice


def test_timed_execute_waits_for_the_device(monkeypatch):
    """Execute.timed (ADR-072): the worker synchronizes the device before and
    after the run, so duration_us covers the graph's kernels; an untimed
    execute stays asynchronous."""
    from helpers import NAME, graph, make_session, register, tensor_binding, tin
    from reflop_worker import execute
    from reflop_worker._pb import compute_pb2 as cpb

    s = make_session("cuda")
    assert "timed_execute" in s.caps
    g = graph(s, [(torch.float32, (128, 128))], [("aten.mm.default", [tin(0), tin(0)])],
              [(torch.float32, (128, 128))])
    h = register(s, g).graph_registered.graph_hash
    syncs = []
    real = execute.torch.cuda.synchronize
    monkeypatch.setattr(execute.torch.cuda, "synchronize", lambda d=None: (syncs.append(d), real(d)))
    x = torch.randn(128, 128)
    for timed in (False, True):
        syncs.clear()
        ex = cpb.Execute(graph_hash=h, timed=timed)
        ex.bindings.append(tensor_binding(x))
        ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_DISCARD))
        out = []
        s.handle(cpb.Envelope(request_id=3, execute=ex), out.append)
        assert out[0].WhichOneof("body") == "execute_result", out[0]
        r = out[0].execute_result
        assert len(syncs) == (2 if timed else 0), syncs
        assert r.duration_us > 0
    _ = NAME
