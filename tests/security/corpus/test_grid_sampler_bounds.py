# SPDX-License-Identifier: Apache-2.0
"""CPU grid_sampler_2d past its index range (ADR-139). The vectorized CPU
kernels index float16 and bfloat16 inputs with an int16, and under border
and reflection padding clip coordinates to size - 1 rounded to the input
dtype, which can round up to size. Both read past the input, and the
backward adds past grad_input. The worker runs those inputs in float32
(float64 for float32) and rounds back; inputs the kernel can index run in
their own dtype. Each case below read or wrote out of bounds before."""

from __future__ import annotations

import pytest
import torch
from helpers import B, I, decode, graph, make_session, run, tin, tnode
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb

FWD, BWD = "aten.grid_sampler_2d.default", "aten.grid_sampler_2d_backward.default"
BF16, F16, F32, F64 = torch.bfloat16, torch.float16, torch.float32, torch.float64
ZEROS, BORDER, REFLECTION = 0, 1, 2


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def sess(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    return make_session(request.param, max_inline_tensor_bytes=1 << 28, max_frame_bytes=1 << 28)


def _mask(*v):
    return gpb.Arg(bools=gpb.BoolList(values=list(v)))


def _grid(n, ho, wo, dtype):
    g = torch.rand(n, ho, wo, 2, generator=torch.Generator().manual_seed(0)) * 2.1 - 1.05
    g[0, 0, :4] = torch.tensor([[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [1.2, 1.0]])
    return g.to(dtype)


def _run(sess, inp, grid, mode, padding, mask=(True, True), grid_src=None):
    """The worker's forward and backward. grid_src, when given, is bound
    instead of grid, and the graph slices grid out of it."""
    dt, n, c = inp.dtype, inp.shape[0], inp.shape[1]
    ho, wo = grid.shape[1], grid.shape[2]
    go = torch.ones(n, c, ho, wo, dtype=dt)
    ins = [(dt, inp.shape), (dt, go.shape)]
    nodes, g = [], tin(2)
    if grid_src is not None:
        ins.append((dt, grid_src.shape))
        nodes.append(("aten.slice.Tensor", [tin(2), I(3), I(0), I(2), I(1)]))
        g = tnode(0)
    else:
        ins.append((dt, grid.shape))
    k = len(nodes)
    nodes += [(FWD, [tin(0), g, I(mode), I(padding), B(True)]),
              (BWD, [tin(1), tin(0), g, I(mode), I(padding), B(True), _mask(*mask)])]
    # Graph outputs leave out the undefined grad_input.
    outs = [(k, 0), (k + 1, 1)] + [(k + 1, 0)] if mask[0] else [(k, 0), (k + 1, 0)]
    metas = [(dt, go.shape), (dt, grid.shape)] + ([(dt, inp.shape)] if mask[0] else [])
    r = run(sess, graph(sess, ins, nodes, metas, outputs=outs),
            [inp, go, grid if grid_src is None else grid_src])
    assert isinstance(r, cpb.ExecuteResult), r
    return [decode(t) for t in r.returned], go


def _want(inp, grid, go, mode, padding, wide):
    # The worker widens on CPU only; CUDA checks bounds and runs as is.
    if inp.device.type != "cpu":
        wide = inp.dtype
    out = torch.ops.aten.grid_sampler_2d.default(inp.to(wide), grid.to(wide), mode, padding, True)
    gi, gg = torch.ops.aten.grid_sampler_2d_backward.default(go.to(wide), inp.to(wide), grid.to(wide),
                                                            mode, padding, True, [True, True])
    return [out.to(inp.dtype), gg.to(inp.dtype), gi.to(inp.dtype)]


def _check(sess, got, want):
    for a, b in zip(got, want):
        b = b.cpu()
        if sess.device.type == "cpu":
            assert torch.equal(a, b)
        else:
            scale = max(1.0, b.float().abs().max().item())
            torch.testing.assert_close(a.float(), b.float(), rtol=2e-2, atol=2e-2 * scale)


def _input(shape, dtype):
    return torch.arange(torch.Size(shape).numel(), dtype=F64).reshape(shape).remainder(997).to(dtype)


CASES = [
    # bfloat16 rounds 259 up to 260, float16 rounds 2051 up to 2052.
    ("bf16-w260-border", (1, 2, 3, 260), BF16, BORDER),
    ("bf16-w260-reflection", (1, 2, 3, 260), BF16, REFLECTION),
    ("bf16-h260-border", (1, 1, 260, 3), BF16, BORDER),
    ("f16-w2052-border", (1, 1, 2, 2052), F16, BORDER),
    # 256 * 256 offsets pass int16 under any padding.
    ("f16-256x256-zeros", (1, 1, 256, 256), F16, ZEROS),
    ("bf16-256x256-border", (1, 1, 256, 256), BF16, BORDER),
]


@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_inputs_past_the_kernels_index_run_in_float32(sess, case, mode):
    _, shape, dt, padding = case
    inp, grid = _input(shape, dt).to(sess.device), _grid(shape[0], 4, 8, dt).to(sess.device)
    got, go = _run(sess, inp.cpu(), grid.cpu(), mode, padding)
    _check(sess, got, _want(inp, grid, go.to(sess.device), mode, padding, F32))


def test_strided_grid_past_the_kernels_index(sess):
    # The kernel gathers a strided grid with lane offsets of grid.stride(2),
    # in int16 for float16: 2200 times 15 lanes passes 32767.
    inp = _input((1, 1, 8, 8), F16)
    src = (torch.rand(1, 4, 64, 2200, generator=torch.Generator().manual_seed(1)) * 2 - 1).to(F16)
    grid = src[..., :2]
    got, go = _run(sess, inp, grid, 0, ZEROS, grid_src=src)
    d = sess.device
    _check(sess, got, _want(inp.to(d), grid.to(d), go.to(d), 0, ZEROS, F32))


def test_float32_past_2_24_runs_in_float64(sess):
    # float32 rounds 2**24 + 3 up to 2**24 + 4. Only CPU widens: the CUDA
    # kernel checks bounds and reads 0 past the input.
    if sess.device.type != "cpu":
        pytest.skip("CPU kernel only")
    w = 2**24 + 4
    inp = torch.zeros(1, 1, 1, w)
    inp[0, 0, 0, -1] = 7.0
    grid = torch.tensor([[[[1.0, 0.0], [-1.0, 0.0]]]])
    got, go = _run(sess, inp, grid, 0, BORDER)
    assert got[0].flatten().tolist() == [7.0, 0.0]
    assert got[2][0, 0, 0, -1] == 1.0 and got[2].sum() == 2.0


def test_grad_input_not_asked_for(sess):
    inp, grid = _input((1, 2, 3, 260), BF16), _grid(1, 4, 8, BF16)
    got, go = _run(sess, inp, grid, 0, BORDER, mask=(False, True))
    d = sess.device
    _check(sess, got, _want(inp.to(d), grid.to(d), go.to(d), 0, BORDER, F32)[:2])


@pytest.mark.parametrize("dt", [F16, BF16])
@pytest.mark.parametrize("padding", [ZEROS, BORDER, REFLECTION])
def test_inputs_the_kernel_can_index_run_in_their_own_dtype(sess, dt, padding):
    # 255 and 2047 are exact in bfloat16 and float16, and 180 * 181 offsets
    # fit int16.
    for shape in ((1, 2, 3, 256 if dt == BF16 else 2048), (1, 1, 181, 181)):
        inp, grid = _input(shape, dt), _grid(1, 4, 8, dt)
        got, go = _run(sess, inp, grid, 0, padding)
        if sess.device.type == "cpu":
            _check(sess, got, _want(inp, grid, go, 0, padding, dt))
