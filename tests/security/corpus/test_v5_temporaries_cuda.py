# SPDX-License-Identifier: Apache-2.0
"""V5 counts the temporaries kernels take beyond their outputs (ADR-189).

Broadcast indices made index_put walk N*N positions from 16*N bytes of
input; losses with a reduction keep the elementwise loss in the broadcast
shape; sort-based kernels (median, mode, sort, randperm), the counting
natives, int8 cumsum, masked_scatter, embedding_renorm and the backward,
scatter_reduce's mean and non-power-of-two FFTs allocate several times their
input. V5 counted none of it, so a device-memory quota could be passed many
times over and a graph larger than the GPU failed at E3 instead of V5. Each
case is sized so the temporaries are far above the allocator's rounding;
the allocator's peak during the execute must stay within V5's estimate.
The executor also kept a node's unused output alive through the next
kernel, which V5 counts as freed.
"""

from __future__ import annotations

import pytest
import torch
from helpers import INTS, B, graph, make_session, tensor_binding, tin
from parity import Call, _call, encode, graph_of, infer_outputs
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")

F32, F16, I8, I64 = torch.float32, torch.float16, torch.int8, torch.int64
M = 1 << 22  # 4M elements


def _g():
    return torch.Generator().manual_seed(0)


def _ri(lo, hi, *shape, dt=I64):
    return torch.randint(lo, hi, shape, generator=_g()).to(dt)


def _rn(*shape, dt=F32):
    return torch.randn(*shape, generator=_g()).to(dt)


CASES = {
    "index_put broadcast": lambda: ("aten.index_put.default",
                                    [torch.zeros(16, 16), [_ri(0, 16, 2048, 1), _ri(0, 16, 1, 2048)], torch.ones(1), False]),
    "index_put broadcast accumulate": lambda: ("aten.index_put.default",
                                               [torch.zeros(16, 16), [_ri(0, 16, 2048, 1), _ri(0, 16, 1, 2048)],
                                                torch.ones(1), True]),
    "index_put accumulate int8": lambda: ("aten.index_put.default",
                                          [torch.zeros(16, 16, dtype=I8),
                                           [_ri(0, 16, 2048, 1, dt=torch.int32), _ri(0, 16, 1, 2048, dt=torch.int32)],
                                           torch.ones(1, dtype=I8), True]),
    "index_put plain accumulate": lambda: ("aten.index_put.default", [torch.zeros(1 << 16), [_ri(0, 1 << 16, M)],
                                                                      _rn(M), True]),
    "index_put accumulate dim 1": lambda: ("aten.index_put.default",  # x[:, idx] += v
                                           [torch.zeros(8, 4096), [None, _ri(0, 4096, 1 << 18)], _rn(8, 1 << 18), True]),
    "unsafe_index_put accumulate": lambda: ("aten._unsafe_index_put.default",
                                            [torch.zeros(16, 16), [_ri(0, 16, 2048, 1), _ri(0, 16, 1, 2048)],
                                             torch.ones(1), True]),
    "mse_loss broadcast mean": lambda: ("aten.mse_loss.default", [_rn(2048, 1), _rn(1, 2048), 1]),
    "mse_loss same sum": lambda: ("aten.mse_loss.default", [_rn(2048, 2048), _rn(2048, 2048), 2]),
    "smooth_l1 broadcast": lambda: ("aten.smooth_l1_loss.default", [_rn(2048, 1), _rn(1, 2048), 1, 1.0]),
    "smooth_l1 f16 and f64": lambda: ("aten.smooth_l1_loss.default",  # the temporary is float64
                                      [_rn(4096, 1, dt=F16), _rn(1, 4096, dt=torch.float64), 1, 1.0]),
    "huber broadcast f16": lambda: ("aten.huber_loss.default", [_rn(2048, 1, dt=F16), _rn(1, 2048, dt=F16), 1, 1.0]),
    "median int8": lambda: ("aten.median.default", [_ri(-100, 100, M, dt=I8)]),
    "median f16": lambda: ("aten.median.default", [_rn(M, dt=F16)]),
    "nanmedian int64": lambda: ("aten.nanmedian.default", [_ri(-100, 100, M)]),
    "mode 1-d int8": lambda: ("aten.mode.default", [_ri(-100, 100, M, dt=I8), -1, False]),
    "mode 2-d": lambda: ("aten.mode.default", [_rn(2048, 2048), -1, False]),
    "sort f16": lambda: ("aten.sort.default", [_rn(M, dt=F16), -1, False]),
    "sort stable int64": lambda: ("aten.sort.stable", [_ri(-100, 100, M), True, -1, False]),
    "randperm_seeded": lambda: ("reflop.randperm_seeded.default", [M, 3, torch.int32]),
    "nonzero_count": lambda: ("reflop.nonzero_count.default", [_rn(M)]),
    "mask_count": lambda: ("reflop.mask_count.default", [_ri(0, 2, M, dt=torch.uint8)]),
    "cumsum int8": lambda: ("aten.cumsum.default", [_ri(-3, 3, M, dt=I8), 0, None]),
    "masked_scatter": lambda: ("aten.masked_scatter.default", [torch.zeros(M), _ri(0, 2, M, dt=torch.bool), _rn(M)]),
    "embedding_renorm": lambda: ("aten.embedding_renorm.default", [_rn(1024, 4), _ri(0, 1024, M), 1.0, 2.0]),
    "embedding_dense_backward": lambda: ("aten.embedding_dense_backward.default",
                                         [_rn(M, 1), _ri(0, 1024, M), 1024, -1, False]),
    "scatter_reduce mean": lambda: ("aten.scatter_reduce.two", [torch.zeros(1024), 0, _ri(0, 1024, M), _rn(M), "mean", True]),
    "fft_r2c prime-ish": lambda: ("aten._fft_r2c.default", [_rn(4194301), [0], 0, True]),
    "fft_r2c odd smooth": lambda: ("aten._fft_r2c.default", [_rn(3 ** 13 * 5), [0], 0, True]),
    "fft_c2c prime-ish": lambda: ("aten._fft_c2c.default", [_rn(4194301).to(torch.complex64), [0], 0, True]),
    "fft_c2r prime-ish": lambda: ("aten._fft_c2r.default",  # judged by the output's length
                                  [_rn(2097151).to(torch.complex64), [0], 0, 4194301]),
    "fft_c2r odd smooth": lambda: ("aten._fft_c2r.default", [_rn(3 ** 13 * 5 // 2 + 1).to(torch.complex64), [0], 0,
                                                             3 ** 13 * 5]),
    "fft_r2c power of two": lambda: ("aten._fft_r2c.default", [_rn(M), [0], 0, True]),
}


def _peak(sess, request):
    dev = sess.device
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    base = torch.cuda.memory_allocated(dev)
    reply = _call(sess, request)
    torch.cuda.synchronize(dev)
    return reply, torch.cuda.max_memory_allocated(dev) - base


@pytest.fixture(scope="module")
def sess():
    return make_session("cuda", max_inline_tensor_bytes=1 << 30, max_frame_bytes=1 << 30)


def _execute(sess, g, inputs):
    r = _call(sess, cpb.Envelope(request_id=1, register_graph=cpb.RegisterGraph(graph=g)))
    assert r.WhichOneof("body") == "graph_registered", r
    ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash)
    for t in inputs:
        ex.bindings.append(tensor_binding(t))
    for _ in g.outputs:
        ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_DISCARD))
    e, peak = _peak(sess, cpb.Envelope(request_id=2, execute=ex))
    assert e.WhichOneof("body") == "execute_result", e
    return r.graph_registered.peak_memory_bytes, peak


@pytest.mark.parametrize("case", sorted(CASES))
def test_v5_counts_kernel_temporaries(sess, case):
    op, args = CASES[case]()
    call = Call(op, args)
    outs, err = infer_outputs(sess, call)
    assert err is None, err
    inputs, nodes = encode(sess, call)
    v5, peak = _execute(sess, graph_of(sess, inputs, nodes, outs), inputs)
    # The allocator rounds each block up to 512 bytes, and a reduction's own
    # few KiB depend on the GPU: 2 KiB on an RTX 5070, 5 KiB on an H100.
    assert peak <= v5 + 16384, f"{case}: the execute took {peak / 2**20:.1f} MiB, V5 counted {v5 / 2**20:.1f} MiB"


def test_unused_output_is_freed_before_the_next_kernel(sess):
    # neg(a) is never read: V5 frees it after its node, and so must the
    # executor (its loop locals held it through the next node's kernel).
    n = 1 << 24
    # One input for every node, so it stays alive (V5 counts graph inputs to
    # the end, which would hide the leak) and node 1 cannot write its result
    # into it (buffer donation clears the locals already).
    g = graph(sess, [(F32, (n,))],
              [("aten.neg.default", [tin(0)]), ("aten.neg.default", [tin(0)]),
               ("aten.sum.dim_IntList", [tin(0), INTS(0), B(False), gpb.Arg(none=True)])],
              [(F32, (n,)), (F32, ())], outputs=[(1, 0), (2, 0)])
    v5, peak = _execute(sess, g, [torch.ones(n)])
    assert peak <= v5 + 4096, f"the execute took {peak / 2**20:.1f} MiB, V5 counted {v5 / 2**20:.1f} MiB"
