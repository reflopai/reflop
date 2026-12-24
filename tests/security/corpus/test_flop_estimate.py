# SPDX-License-Identifier: Apache-2.0
"""V5's FLOP estimate, which the per-execute FLOP quota and the usage ledger
use, covers the work each op does. It charged most ops by the size of their
output, so a loss over a huge input, a large-window pool or a distance matrix
over an expanded input cost almost nothing against the quota."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from helpers import INTS, NONE, B, F, I, graph, make_session, register, tin, tnode
from parity import Call, encode, graph_of, infer_outputs
from reflop_worker import cost
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb

f32, f64, c64, i64 = torch.float32, torch.float64, torch.complex64, torch.int64


def _bools(*v):
    return gpb.Arg(bools=gpb.BoolList(values=list(v)))


def _list(*inputs):
    return gpb.Arg(tensors=gpb.TensorList(items=[gpb.ValueRef(graph_input=i) for i in inputs]))


def _conv(transposed, inp, w, out, padding=(0, 0)):
    return ([(f32, inp), (f32, w)],
            [("aten.convolution.default", [tin(0), tin(1), NONE, INTS(1, 1), INTS(*padding), INTS(1, 1),
                                           B(transposed), INTS(0, 0), I(1)])], out)


def _pool(name, outputs):
    return ([(f32, (1, 1, 256, 256))],
            [(name, [tin(0), INTS(64, 64), INTS(1, 1), INTS(0, 0)] +
              ([B(False), B(True), NONE] if name.startswith("aten.avg") else [INTS(1, 1), B(False)]))],
            (1, 1, 193, 193))


def _work():
    """(inputs, nodes, output shape, output dtype, FLOPs the op must do)."""
    ex = [(f32, (1, 1))]
    return {
        # The sweep's case: a distance matrix over an input expanded from
        # one element.
        "cdist_expanded": (ex, [("aten.expand.default", [tin(0), INTS(1024, 262144), B(False)]),
                                ("aten._cdist_forward.default", [tnode(0), tnode(0), F(2.0), NONE])],
                           (1024, 1024), f32, 2 * 1024 * 1024 * 262144),
        # The sweep's other case: grad input and grad weight of a 3x3 conv
        # with 4096 output channels.
        "conv_backward": ([(f32, (8, 4096, 32, 32)), (f32, (8, 4, 32, 32)), (f32, (4096, 4, 3, 3))],
                          [("aten.convolution_backward.default",
                            [tin(0), tin(1), tin(2), NONE, INTS(1, 1), INTS(1, 1), INTS(1, 1), B(False),
                             INTS(0, 0), I(1), _bools(True, True, False)])],
                          (8, 4, 32, 32), f32, 2 * 2 * 8 * 4096 * 32 * 32 * 4 * 9),
        "conv_transposed": (*_conv(True, (1, 1024, 16, 16), (1024, 1, 3, 3), (1, 1, 18, 18)), f32,
                            2 * 1024 * 16 * 16 * 9),
        "avg_pool2d": (*_pool("aten.avg_pool2d.default", 1), f32, 193 * 193 * 64 * 64),
        "max_pool2d": (*_pool("aten.max_pool2d_with_indices.default", 2), f32, 193 * 193 * 64 * 64),
        "mse_loss": ([(f32, (1024, 1024))] * 2, [("aten.mse_loss.default", [tin(0), tin(1), I(1)])], (), f32,
                     1024 * 1024),
        "upsample_backward": ([(f32, (1, 1, 4096, 4096))],
                              [("aten.upsample_bilinear2d_backward.default",
                                [tin(0), INTS(4096, 4096), INTS(1, 1, 2, 2), B(False), NONE, NONE])],
                              (1, 1, 2, 2), f32, 4096 * 4096),
        "embedding_bag": ([(f32, (1000, 512)), (i64, (100000,)), (i64, (1,))],
                          [("aten._embedding_bag.default",
                            [tin(0), tin(1), tin(2), B(False), I(0), B(False), NONE, B(False), I(-1)])],
                          (1, 512), f32, 100000 * 512),
        # The usual count for a complex FFT of n points: 5 n log2 n.
        "fft": ([(c64, (1 << 16,))], [("aten._fft_c2c.default", [tin(0), INTS(0), I(0), B(True)])], (1 << 16,), c64,
                5 * (1 << 16) * 16),
        "foreach_norm": ([(f32, (128, 128))] * 64, [("aten._foreach_norm.Scalar", [_list(*range(64)), F(2.0), NONE])],
                         (), f32, 64 * 128 * 128),
        # The most matmuls torch 2.15 runs for a float64 matrix at the
        # largest norm (measured on the CPU); V5 cannot see the values.
        "matrix_exp": ([(f64, (64, 64))], [("aten.linalg_matrix_exp.default", [tin(0)])], (64, 64), f64,
                       1029 * 2 * 64 ** 3),
    }


def _flops(s, ins, nodes, shape, dt):
    r = register(s, graph(s, ins, nodes, [(dt, shape)]))
    assert r.WhichOneof("body") == "graph_registered", r
    return r.graph_registered.flops


@pytest.fixture(scope="module")
def s():
    return make_session("cpu")


@pytest.mark.parametrize("case", list(_work()))
def test_estimate_covers_the_work(s, case):
    ins, nodes, shape, dt, work = _work()[case]
    est = _flops(s, ins, nodes, shape, dt)
    assert work <= est <= 4 * work, (est, work)


@pytest.mark.parametrize("case", ["cdist_expanded", "conv_backward"])
def test_quota_refuses_the_sweep_cases(case):
    """Both passed a 1e9 FLOP quota; they do 5.6e11 and 4.8e9."""
    s = make_session("cpu")
    s.executor.flops_quota = 10 ** 9
    ins, nodes, shape, dt, _ = _work()[case]
    r = register(s, graph(s, ins, nodes, [(dt, shape)]))
    ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash, outputs=[cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN)])
    out = []
    s.handle(cpb.Envelope(request_id=2, execute=ex), out.append)
    err = out[0].error
    assert err.code == cpb.ERROR_QUOTA and err.stage == cpb.STAGE_V5_SAFETY, err


ATTENTION = ["aten._scaled_dot_product_flash_attention", "aten._scaled_dot_product_efficient_attention",
             "aten._scaled_dot_product_cudnn_attention", "aten._scaled_dot_product_flash_attention_for_cpu",
             "reflop.sdpa"]


@pytest.mark.parametrize("name", ATTENTION)
@pytest.mark.parametrize("target,source", [(1, 4096), (4096, 1), (64, 64)])
def test_attention_counts_every_query_against_every_key(name, target, source):
    """The backward was charged target x target: its first tensor is grad_out,
    which was taken for the query."""
    b, h, e = 2, 4, 32
    out = q = torch.empty(b, h, target, e, device="meta")
    k = v = torch.empty(b, h, source, e, device="meta")

    def flops(op, ins, outs):
        return cost.node_flops(SimpleNamespace(op=SimpleNamespace(name=op, cost="attention", fn=None), args=[]), ins, outs)

    forward = 4 * b * h * target * source * e
    assert forward <= flops(f"{name}.default", [q, k, v], [out]) <= 2 * forward
    assert 2 * forward <= flops(f"{name}_backward.default", [out, q, k, v], [q, k, v]) <= 5 * forward


def test_attention_counts_every_query_head_of_grouped_queries():
    # enable_gqa: 8 query heads share 2 key and value heads.
    q, kv = torch.zeros(2, 8, 16, 32), torch.zeros(2, 2, 64, 32)
    s = make_session("cpu")
    call = Call("aten._scaled_dot_product_attention_math.default", [q, kv, kv, None, 0.0, False, None, None, True])
    outs, err = infer_outputs(s, call)
    assert err is None, err
    inputs, nodes = encode(s, call)
    r = register(s, graph_of(s, inputs, nodes, outs))
    assert r.WhichOneof("body") == "graph_registered", r
    assert r.graph_registered.flops == 4 * 2 * 8 * 16 * 64 * 32


def test_quota_refuses_an_attention_backward_with_many_keys():
    q, k = torch.zeros(1, 1, 1, 64), torch.zeros(1, 1, 1 << 14, 64)
    out, lse = torch.zeros(1, 1, 1, 64), torch.zeros(1, 1, 1)
    s = make_session("cpu")
    call = Call("aten._scaled_dot_product_flash_attention_for_cpu_backward.default",
                [out, q, k, k, out, lse, 0.0, False, None, None])
    outs, err = infer_outputs(s, call)
    assert err is None, err
    inputs, nodes = encode(s, call)
    r = register(s, graph_of(s, inputs, nodes, outs))
    assert r.graph_registered.flops >= 10 * (1 << 14) * 64, r


def _cheap():
    """(inputs, nodes, output shape, output dtype, most FLOPs to charge):
    ops that read far less than their largest input."""
    big = (f32, (1 << 20, 64))
    return {
        # n^2 k for k right-hand sides, not (the size of B)^3.
        "triangular_solve": ([(f32, (8, 30000)), (f32, (8, 8))],
                             [("aten.triangular_solve.default", [tin(0), tin(1), B(True), B(False), B(False)])],
                             (8, 30000), f32, 4 * 8 * 8 * 30000),
        "index_select": ([big, (i64, (10,))], [("aten.index_select.default", [tin(0), I(0), tin(1)])], (10, 64), f32,
                         10 * 64),
        "slice": ([big], [("aten.slice.Tensor", [tin(0), I(0), I(0), I(1), I(1)])], (1, 64), f32, 64),
        "searchsorted": ([(f32, (1 << 20,)), (f32, (16,))],
                         [("aten.searchsorted.Tensor", [tin(0), tin(1), B(False), B(False), NONE, NONE])],
                         (16,), i64, 16 * 21),
    }


@pytest.mark.parametrize("case", list(_cheap()))
def test_estimate_does_not_charge_unread_input(s, case):
    ins, nodes, shape, dt, most = _cheap()[case]
    assert _flops(s, ins, nodes, shape, dt) <= most
