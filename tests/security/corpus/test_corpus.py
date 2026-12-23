# SPDX-License-Identifier: Apache-2.0
"""Security corpus (PLAN.md §17.3): every case must be rejected with a
structured error, and the worker must keep serving afterwards."""

from __future__ import annotations

import pytest
import torch
from helpers import (
    INTS,
    NAME,
    NONE,
    B,
    F,
    I,
    call,
    decode,
    graph,
    make_session,
    meta,
    register,
    run,
    tensor_binding,
    tin,
    tnode,
)
from reflop_worker import cost
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb
from reflop_worker._pb import worker_pb2 as wpb

E = cpb  # error codes


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def sess(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    return make_session(request.param)


def ok_after(sess):
    """The worker still works after a rejection."""
    g = graph(sess, [(torch.float32, (2,))], [("aten.neg.default", [tin(0)])], [(torch.float32, (2,))])
    r = run(sess, g, [torch.ones(2)])
    assert isinstance(r, cpb.ExecuteResult), r
    assert decode(r.returned[0]).tolist() == [-1.0, -1.0]


def expect(err, code, stage=None):
    assert isinstance(err, cpb.Error), f"expected rejection, got {type(err).__name__}"
    assert err.code == code, f"code {cpb.ErrorCode.Name(err.code)}: {err.message}"
    if stage is not None:
        assert err.stage == stage, cpb.ValidationStage.Name(err.stage)


# ---------------------------------------------------------------- structure


def test_unknown_op_id(sess):
    g = graph(sess, [(torch.float32, (2,))], [("aten.neg.default", [tin(0)])], [(torch.float32, (2,))])
    g.nodes[0].op_id = 999999
    expect(register(sess, g).error, E.ERROR_INVALID_GRAPH, E.STAGE_V2_STRUCTURE)
    ok_after(sess)


# The fused CUDA attention kernels and _cudnn_rnn crash the worker on
# inputs a Guest controls (SIGFPE, segfaults, illegal and misaligned
# addresses), so they are BANNED (ADR-051).
FUSED_CUDA = [f"aten._scaled_dot_product_{k}_attention{b}.default" for k in ("flash", "efficient", "cudnn")
              for b in ("", "_backward")] + ["aten._cudnn_rnn.default", "aten._cudnn_rnn_backward.default"]


@pytest.mark.parametrize("name", ["aten.resize_.default", "aten._local_scalar_dense.default", "aten.sym_size.int",
                                  *FUSED_CUDA])
def test_banned_and_client_ops(sess, name):
    if name not in NAME:
        pytest.skip(f"{name} not in opset")
    g = graph(sess, [(torch.float32, (2,))], [("aten.neg.default", [tin(0)])], [(torch.float32, (2,))])
    g.nodes[0].op_id = NAME[name]
    err = register(sess, g).error
    expect(err, E.ERROR_INVALID_GRAPH, E.STAGE_V2_STRUCTURE)
    assert "must never be sent" in err.message


def test_forward_reference(sess):
    g = graph(sess, [(torch.float32, (2,))], [("aten.neg.default", [tnode(0)])], [(torch.float32, (2,))])
    expect(register(sess, g).error, E.ERROR_INVALID_GRAPH, E.STAGE_V2_STRUCTURE)


def test_cycle_impossible(sess):
    g = graph(sess, [(torch.float32, (2,))], [("aten.neg.default", [tin(0)]), ("aten.neg.default", [tnode(1)])],
              [(torch.float32, (2,))])
    expect(register(sess, g).error, E.ERROR_INVALID_GRAPH)


def test_out_of_range_output_index(sess):
    g = graph(sess, [(torch.float32, (2,))], [("aten.neg.default", [tin(0)])], [(torch.float32, (2,))], outputs=[(0, 5)])
    expect(register(sess, g).error, E.ERROR_INVALID_GRAPH)


def test_missing_input(sess):
    g = graph(sess, [(torch.float32, (2,))], [("aten.neg.default", [tin(7)])], [(torch.float32, (2,))])
    expect(register(sess, g).error, E.ERROR_INVALID_GRAPH)


def test_node_limit():
    s = make_session("cpu", max_nodes=10)
    nodes = [("aten.neg.default", [tin(0)])] + [("aten.neg.default", [tnode(i)]) for i in range(10)]
    g = graph(s, [(torch.float32, (2,))], nodes, [(torch.float32, (2,))])
    expect(register(s, g).error, E.ERROR_RESOURCE_LIMIT)


def test_wrong_arity(sess):
    g = graph(sess, [(torch.float32, (2,))], [("aten.add.Tensor", [tin(0), tin(0)])], [(torch.float32, (2,))])
    expect(register(sess, g).error, E.ERROR_INVALID_GRAPH)


def test_wrong_device(sess):
    g = graph(sess, [(torch.float32, (2,))], [("aten.neg.default", [tin(0)])], [(torch.float32, (2,))])
    g.device.kind = gpb.DEVICE_CUDA if g.device.kind == gpb.DEVICE_CPU else gpb.DEVICE_CPU
    expect(register(sess, g).error, E.ERROR_INVALID_GRAPH)


def test_unsupported_opset(sess):
    g = graph(sess, [(torch.float32, (2,))], [("aten.neg.default", [tin(0)])], [(torch.float32, (2,))])
    g.opset_version = 2
    expect(register(sess, g).error, E.ERROR_UNSUPPORTED_VERSION)


# ---------------------------------------------------------------- schema


def test_bad_dtype(sess):
    g = graph(sess, [(torch.float32, (2,))], [("aten.neg.default", [tin(0)])], [(torch.float32, (2,))])
    g.inputs[0].meta.dtype = 99
    expect(register(sess, g).error, E.ERROR_INVALID_GRAPH)


def test_numel_overflow(sess):
    g = graph(sess, [(torch.float32, (1 << 40, 1 << 40))], [("aten.neg.default", [tin(0)])],
              [(torch.float32, (1 << 40, 1 << 40))])
    expect(register(sess, g).error, E.ERROR_RESOURCE_LIMIT)


def test_negative_size(sess):
    g = graph(sess, [(torch.float32, (2,))], [("aten.neg.default", [tin(0)])], [(torch.float32, (2,))])
    g.inputs[0].meta.shape[0] = -3
    expect(register(sess, g).error, E.ERROR_RESOURCE_LIMIT)


def test_too_many_dims(sess):
    shape = (1,) * 40
    g = graph(sess, [(torch.float32, shape)], [("aten.neg.default", [tin(0)])], [(torch.float32, shape)])
    expect(register(sess, g).error, E.ERROR_RESOURCE_LIMIT)


def test_dim_out_of_range(sess):
    g = graph(sess, [(torch.float32, (2, 3))], [("aten._softmax.default", [tin(0), I(99), B(False)])],
              [(torch.float32, (2, 3))])
    err = register(sess, g).error
    assert err.code in (E.ERROR_SHAPE_MISMATCH, E.ERROR_INVALID_GRAPH)


def test_unknown_enum_code(sess):
    g = graph(sess, [(torch.float32, (2,))], [("aten.gelu.default", [tin(0), gpb.Arg(enum_code=7)])],
              [(torch.float32, (2,))])
    expect(register(sess, g).error, E.ERROR_INVALID_GRAPH, E.STAGE_V3_SCHEMA)


def test_string_like_payload_in_numeric_field(sess):
    g = graph(sess, [(torch.float32, (2,))], [("aten.leaky_relu.default", [tin(0), gpb.Arg(ints=gpb.Int64List(values=[1]))])],
              [(torch.float32, (2,))])
    expect(register(sess, g).error, E.ERROR_INVALID_GRAPH, E.STAGE_V3_SCHEMA)


def test_declared_output_mismatch(sess):
    g = graph(sess, [(torch.float32, (2,))], [("aten.neg.default", [tin(0)])], [(torch.float32, (3,))])
    expect(register(sess, g).error, E.ERROR_SHAPE_MISMATCH, E.STAGE_V4_META)


def test_generator_must_be_none(sess):
    if "aten.rand.default" not in NAME:
        pytest.skip()
    g = graph(sess, [], [("aten.rand.default", [INTS(2), NONE, NONE, gpb.Arg(device=sess.gdevice), NONE])],
              [(torch.float32, (2,))])
    r = register(sess, g)
    assert r.WhichOneof("body") == "graph_registered"


# ---------------------------------------------------------------- index (IDX)

BAD_INDEX = [-1, 3, (1 << 63) - 1, -(1 << 63)]


@pytest.mark.parametrize("bad", BAD_INDEX)
def test_index_select_oob(sess, bad):
    g = graph(sess, [(torch.float32, (3, 2)), (torch.int64, (1,))],
              [("aten.index_select.default", [tin(0), I(0), tin(1)])], [(torch.float32, (1, 2))])
    err = run(sess, g, [torch.ones(3, 2), torch.tensor([bad])])
    expect(err, E.ERROR_INDEX_OUT_OF_BOUNDS, E.STAGE_E2_RUNTIME)
    ok_after(sess)


@pytest.mark.parametrize("bad", BAD_INDEX)
def test_embedding_oob(sess, bad):
    g = graph(sess, [(torch.float32, (3, 4)), (torch.int64, (2,))],
              [("aten.embedding.default", [tin(0), tin(1), I(-1), B(False), B(False)])], [(torch.float32, (2, 4))])
    expect(run(sess, g, [torch.ones(3, 4), torch.tensor([0, bad])]), E.ERROR_INDEX_OUT_OF_BOUNDS)


@pytest.mark.parametrize("bad", BAD_INDEX)
def test_gather_oob(sess, bad):
    g = graph(sess, [(torch.float32, (3,)), (torch.int64, (2,))],
              [("aten.gather.default", [tin(0), I(0), tin(1), B(False)])], [(torch.float32, (2,))])
    expect(run(sess, g, [torch.ones(3), torch.tensor([0, bad])]), E.ERROR_INDEX_OUT_OF_BOUNDS)


@pytest.mark.parametrize("bad", BAD_INDEX)
def test_scatter_add_oob(sess, bad):
    g = graph(sess, [(torch.float32, (3,)), (torch.int64, (2,)), (torch.float32, (2,))],
              [("aten.scatter_add.default", [tin(0), I(0), tin(1), tin(2)])], [(torch.float32, (3,))])
    expect(run(sess, g, [torch.ones(3), torch.tensor([0, bad]), torch.ones(2)]), E.ERROR_INDEX_OUT_OF_BOUNDS)


@pytest.mark.parametrize("bad", [3, -4, (1 << 63) - 1])
def test_advanced_index_oob(sess, bad):
    g = graph(sess, [(torch.float32, (3,)), (torch.int64, (2,))],
              [("aten.index.Tensor", [tin(0), gpb.Arg(tensors=gpb.TensorList(items=[gpb.ValueRef(graph_input=1)]))])],
              [(torch.float32, (2,))])
    expect(run(sess, g, [torch.ones(3), torch.tensor([0, bad])]), E.ERROR_INDEX_OUT_OF_BOUNDS)


def test_advanced_index_negative_in_range_ok(sess):
    g = graph(sess, [(torch.float32, (3,)), (torch.int64, (1,))],
              [("aten.index.Tensor", [tin(0), gpb.Arg(tensors=gpb.TensorList(items=[gpb.ValueRef(graph_input=1)]))])],
              [(torch.float32, (1,))])
    r = run(sess, g, [torch.tensor([1.0, 2.0, 3.0]), torch.tensor([-1])])
    assert decode(r.returned[0]).tolist() == [3.0]


def test_bool_mask_index_rejected(sess):
    g = graph(sess, [(torch.float32, (3,)), (torch.bool, (3,))],
              [("aten.index.Tensor", [tin(0), gpb.Arg(tensors=gpb.TensorList(items=[gpb.ValueRef(graph_input=1)]))])],
              [(torch.float32, (2,))])
    err = register(sess, g).error
    assert err.code in (E.ERROR_INVALID_GRAPH, E.ERROR_SHAPE_MISMATCH)


def test_wrong_index_dtype(sess):
    g = graph(sess, [(torch.float32, (3, 2)), (torch.float32, (1,))],
              [("aten.index_select.default", [tin(0), I(0), tin(1)])], [(torch.float32, (1, 2))])
    err = register(sess, g).error
    assert err.code in (E.ERROR_INVALID_GRAPH, E.ERROR_SHAPE_MISMATCH)


def test_empty_index_ok(sess):
    g = graph(sess, [(torch.float32, (3, 2)), (torch.int64, (0,))],
              [("aten.index_select.default", [tin(0), I(0), tin(1)])], [(torch.float32, (0, 2))])
    assert isinstance(run(sess, g, [torch.ones(3, 2), torch.zeros(0, dtype=torch.int64)]), cpb.ExecuteResult)


@pytest.mark.parametrize("target,ok", [([0, 4], True), ([0, -100], True), ([0, 5], False), ([0, -1], False),
                                       ([0, -101], False)])
def test_nll_loss_sentinel(sess, target, ok):
    g = graph(sess, [(torch.float32, (2, 5)), (torch.int64, (2,))],
              [("aten.nll_loss_forward.default", [tin(0), tin(1), NONE, I(1), I(-100)])],
              [(torch.float32, ()), (torch.float32, ())], outputs=[(0, 0), (0, 1)])
    r = run(sess, g, [torch.randn(2, 5).log_softmax(-1), torch.tensor(target)])
    if ok:
        assert isinstance(r, cpb.ExecuteResult), r
    else:
        expect(r, E.ERROR_INDEX_OUT_OF_BOUNDS)


def test_embedding_padding_idx_does_not_widen_range(sess):
    g = graph(sess, [(torch.float32, (3, 4)), (torch.int64, (1,))],
              [("aten.embedding.default", [tin(0), tin(1), I(5), B(False), B(False)])], [(torch.float32, (1, 4))])
    expect(run(sess, g, [torch.ones(3, 4), torch.tensor([5])]), E.ERROR_INDEX_OUT_OF_BOUNDS)


def test_max_pool_backward_indices(sess):
    x = torch.randn(1, 1, 4, 4)
    out, idx = torch.ops.aten.max_pool2d_with_indices(x, [2, 2], [2, 2])
    g = graph(sess, [(torch.float32, (1, 1, 2, 2)), (torch.float32, (1, 1, 4, 4)), (torch.int64, (1, 1, 2, 2))],
              [("aten.max_pool2d_with_indices_backward.default",
                [tin(0), tin(1), INTS(2, 2), INTS(2, 2), INTS(0, 0), INTS(1, 1), B(False), tin(2)])],
              [(torch.float32, (1, 1, 4, 4))])
    assert isinstance(run(sess, g, [torch.ones_like(out), x, idx]), cpb.ExecuteResult)
    bad = idx.clone()
    bad[0, 0, 0, 0] = 16
    expect(run(sess, g, [torch.ones_like(out), x, bad]), E.ERROR_INDEX_OUT_OF_BOUNDS)


def test_take_oob(sess):
    g = graph(sess, [(torch.float32, (2, 2)), (torch.int64, (1,))], [("aten.take.default", [tin(0), tin(1)])],
              [(torch.float32, (1,))])
    expect(run(sess, g, [torch.ones(2, 2), torch.tensor([4])]), E.ERROR_INDEX_OUT_OF_BOUNDS)


def test_unsafe_index_is_checked(sess):
    g = graph(sess, [(torch.float32, (3,)), (torch.int64, (1,))],
              [("aten._unsafe_index.Tensor", [tin(0), gpb.Arg(tensors=gpb.TensorList(items=[gpb.ValueRef(graph_input=1)]))])],
              [(torch.float32, (1,))])
    expect(run(sess, g, [torch.ones(3), torch.tensor([3])]), E.ERROR_INDEX_OUT_OF_BOUNDS)


# ---------------------------------------------------------------- restricted


def test_as_strided_past_storage(sess):
    g = graph(sess, [(torch.float32, (4,))], [("aten.as_strided.default", [tin(0), INTS(2, 2), INTS(2, 1), I(1)])],
              [(torch.float32, (2, 2))])
    expect(register(sess, g).error, E.ERROR_INVALID_GRAPH)


def test_as_strided_negative_stride(sess):
    g = graph(sess, [(torch.float32, (4,))], [("aten.as_strided.default", [tin(0), INTS(2), INTS(-1), I(1)])],
              [(torch.float32, (2,))])
    expect(register(sess, g).error, E.ERROR_INVALID_GRAPH)


def test_as_strided_overflowing_stride_product(sess):
    g = graph(sess, [(torch.float32, (4,))],
              [("aten.as_strided.default", [tin(0), INTS(1 << 31, 1 << 31), INTS(1 << 40, 1 << 40), I(0)])],
              [(torch.float32, (1 << 31, 1 << 31))])
    err = register(sess, g).error
    assert err.code in (E.ERROR_INVALID_GRAPH, E.ERROR_RESOURCE_LIMIT)


def test_as_strided_in_bounds_ok(sess):
    g = graph(sess, [(torch.float32, (4,))], [("aten.as_strided.default", [tin(0), INTS(2), INTS(2), I(0)])],
              [(torch.float32, (2,))])
    r = run(sess, g, [torch.arange(4.0)])
    assert decode(r.returned[0]).tolist() == [0.0, 2.0]


def test_empty_strided_overlap(sess):
    g = graph(sess, [], [("aten.empty_strided.default", [INTS(2, 2), INTS(1, 1), NONE, NONE, gpb.Arg(device=sess.gdevice),
                                                         NONE])], [(torch.float32, (2, 2))])
    expect(register(sess, g).error, E.ERROR_INVALID_GRAPH)


def _empty_strided(sess, size, stride):
    return graph(sess, [], [("aten.empty_strided.default", [INTS(*size), INTS(*stride), NONE, NONE,
                                                            gpb.Arg(device=sess.gdevice), NONE])],
                 [(torch.float32, tuple(size))])


@pytest.mark.parametrize("size,stride", [((2, 0), (1, 1)), ((0, 3), (3, 1)), ((3, 0), (1, 3)), ((3, 0, 2), (2, 2, 1)),
                                         ((0, 0), (1, 1)), ((0,), (1,))])
def test_empty_strided_empty_tensor(sess, size, stride):
    # Strides PyTorch gives empty tensors (and their transposes) (#25 E).
    r = run(sess, _empty_strided(sess, size, stride), [])
    assert isinstance(r, cpb.ExecuteResult), r
    assert tuple(decode(r.returned[0]).shape) == size


@pytest.mark.parametrize("size,stride", [((2, 0), (-1, 1)), ((0, 3), (3, 2)), ((2, 0), (2**62, 1)),
                                         ((0, 3), (1, 2**62))])
def test_empty_strided_empty_tensor_bad_stride(sess, size, stride):
    # PyTorch takes any stride when a size is 0; views of the result then
    # start at unbounded offsets.
    expect(register(sess, _empty_strided(sess, size, stride)).error, E.ERROR_INVALID_GRAPH)
    ok_after(sess)


def test_embedding_bag_offsets(sess):
    def g_(n_off):
        return graph(sess, [(torch.float32, (5, 3)), (torch.int64, (4,)), (torch.int64, (n_off,))],
                     [("aten._embedding_bag.default", [tin(0), tin(1), tin(2), B(False), I(0), B(False), NONE, B(False),
                                                       I(-1)])],
                     [(torch.float32, (n_off, 3))])
    w, idx = torch.ones(5, 3), torch.tensor([0, 1, 2, 3])
    assert isinstance(run(sess, g_(2), [w, idx, torch.tensor([0, 2])]), cpb.ExecuteResult)
    expect(run(sess, g_(2), [w, idx, torch.tensor([2, 0])]), E.ERROR_INDEX_OUT_OF_BOUNDS)
    expect(run(sess, g_(2), [w, idx, torch.tensor([1, 2])]), E.ERROR_INDEX_OUT_OF_BOUNDS)
    expect(run(sess, g_(2), [w, idx, torch.tensor([0, 9])]), E.ERROR_INDEX_OUT_OF_BOUNDS)


def test_masked_scatter_short_source(sess):
    g = graph(sess, [(torch.float32, (4,)), (torch.bool, (4,)), (torch.float32, (1,))],
              [("aten.masked_scatter.default", [tin(0), tin(1), tin(2)])], [(torch.float32, (4,))])
    expect(run(sess, g, [torch.zeros(4), torch.tensor([True, True, False, True]), torch.ones(1)]), E.ERROR_RUNTIME_CHECK)


def test_masked_scatter_mask_broadcasts_self(sess):
    # self (1, 4) and mask (3, 1) broadcast to (3, 4); the mask selects 8.
    def g_(n):
        return graph(sess, [(torch.float32, (1, 4)), (torch.bool, (3, 1)), (torch.float32, (n,))],
                     [("aten.masked_scatter.default", [tin(0), tin(1), tin(2)])], [(torch.float32, (3, 4))])
    x, m = torch.ones(1, 4), torch.tensor([[True], [False], [True]])
    r = run(sess, g_(8), [x, m, torch.arange(8.0)])
    assert isinstance(r, cpb.ExecuteResult), r
    assert torch.equal(decode(r.returned[0]), x.masked_scatter(m, torch.arange(8.0)))
    expect(run(sess, g_(7), [x, m, torch.arange(7.0)]), E.ERROR_RUNTIME_CHECK)
    ok_after(sess)


@pytest.mark.parametrize("op", ["aten.remainder.Tensor", "aten.fmod.Tensor", "aten.floor_divide.default"])
def test_integer_division_by_zero(sess, op):
    g = graph(sess, [(torch.int64, (2,)), (torch.int64, (2,))], [(op, [tin(0), tin(1)])], [(torch.int64, (2,))])
    expect(run(sess, g, [torch.tensor([4, 5]), torch.tensor([2, 0])]), E.ERROR_RUNTIME_CHECK)


def test_div_mode_by_zero(sess):
    g = graph(sess, [(torch.int64, (2,)), (torch.int64, (2,))],
              [("aten.div.Tensor_mode", [tin(0), tin(1), gpb.Arg(enum_code=1)])], [(torch.int64, (2,))])
    expect(run(sess, g, [torch.tensor([4, 5]), torch.tensor([2, 0])]), E.ERROR_RUNTIME_CHECK)


TRUNC = gpb.Arg(enum_code=1)
FLOOR = gpb.Arg(enum_code=2)


def _div_trunc(sess, x, d, mode=TRUNC):
    """Runs aten.div.*_mode(x, d); x or d may be an Arg literal instead of a tensor."""
    ts = [v for v in (x, d) if isinstance(v, torch.Tensor)]
    args, k = [], 0
    for v in (x, d):
        if isinstance(v, torch.Tensor):
            args.append(tin(k))
            k += 1
        else:
            args.append(v)
    name = "aten.div.Scalar_mode" if not isinstance(d, torch.Tensor) else "aten.div.Tensor_mode"
    # Never divide here: on the CPU that is the trap under test.
    xs, ds = (v if isinstance(v, torch.Tensor) else v.i for v in (x, d))
    shape = torch.broadcast_shapes(*(tuple(t.shape) for t in ts))
    g = graph(sess, [(t.dtype, tuple(t.shape)) for t in ts], [(name, [*args, mode])], [(torch.result_type(xs, ds), shape)])
    return run(sess, g, ts)


I32, I64 = torch.iinfo(torch.int32).min, torch.iinfo(torch.int64).min


# On x86 the CPU trunc kernel divides with a machine division, and int32 or
# int64 MIN / -1 raises SIGFPE, killing the worker. CUDA wraps instead.
@pytest.mark.parametrize("case", ["int64", "int32", "vector", "broadcast", "scalar_mode", "wrapped_self"])
def test_div_trunc_overflow(sess, case):
    x, d = {
        "int64": (torch.tensor([I64]), torch.tensor([-1])),
        "int32": (torch.tensor([I32], dtype=torch.int32), torch.tensor([-1], dtype=torch.int32)),
        "vector": (torch.tensor([7] * 50 + [I64] + [9] * 49), torch.tensor([2] * 50 + [-1] + [3] * 49)),
        "broadcast": (torch.tensor([[5], [I32]], dtype=torch.int32), torch.tensor([[2, -1, 3]], dtype=torch.int32)),
        "scalar_mode": (torch.tensor([3, I64]), I(-1)),
        "wrapped_self": (I(I64), torch.tensor([2, -1])),
    }[case]
    r = _div_trunc(sess, x, d)
    if sess.device.type == "cuda":
        assert isinstance(r, cpb.ExecuteResult), r
        return
    expect(r, E.ERROR_RUNTIME_CHECK)
    assert "overflow" in r.message
    ok_after(sess)


# Only an INT_MIN dividend paired with a -1 divisor overflows: these run.
@pytest.mark.parametrize("case", ["apart", "broadcast_apart", "int16", "int8", "floor", "uint8_divisor"])
def test_div_trunc_near_overflow_runs(sess, case):
    x, d, mode = {
        "apart": (torch.tensor([I64, 4]), torch.tensor([2, -1]), TRUNC),
        "broadcast_apart": (torch.tensor([[I32, 6], [6, 6]], dtype=torch.int32), torch.tensor([2, -1], dtype=torch.int32),
                            TRUNC),
        "int16": (torch.tensor([-2**15], dtype=torch.int16), torch.tensor([-1], dtype=torch.int16), TRUNC),
        "int8": (torch.tensor([-128], dtype=torch.int8), I(-1), TRUNC),
        "floor": (torch.tensor([I64]), torch.tensor([-1]), FLOOR),
        "uint8_divisor": (torch.tensor([I32], dtype=torch.int32), torch.tensor([255], dtype=torch.uint8), TRUNC),
    }[case]
    r = _div_trunc(sess, x, d, mode)
    assert isinstance(r, cpb.ExecuteResult), r
    want = torch.div(x if isinstance(x, torch.Tensor) else torch.tensor(x.i), d if isinstance(d, torch.Tensor) else d.i,
                     rounding_mode="trunc" if mode is TRUNC else "floor")
    assert torch.equal(decode(r.returned[0]).cpu(), want)


def test_float_division_by_zero_is_fine(sess):
    g = graph(sess, [(torch.float32, (2,)), (torch.float32, (2,))], [("aten.div.Tensor", [tin(0), tin(1)])],
              [(torch.float32, (2,))])
    assert isinstance(run(sess, g, [torch.ones(2), torch.zeros(2)]), cpb.ExecuteResult)


@pytest.mark.parametrize("amount", [-1, 64, 1000])
def test_shift_amount(sess, amount):
    g = graph(sess, [(torch.int64, (1,)), (torch.int64, (1,))],
              [("aten.bitwise_left_shift.Tensor", [tin(0), tin(1)])], [(torch.int64, (1,))])
    expect(run(sess, g, [torch.tensor([1]), torch.tensor([amount])]), E.ERROR_RUNTIME_CHECK)


def test_multinomial_negative_probs(sess):
    g = graph(sess, [(torch.float32, (3,))], [("aten.multinomial.default", [tin(0), I(1), B(True), NONE])],
              [(torch.int64, (1,))])
    expect(run(sess, g, [torch.tensor([0.5, -1.0, 0.5])]), E.ERROR_RUNTIME_CHECK)


@pytest.mark.parametrize("p", [1.5, -0.25, float("nan")])
@pytest.mark.parametrize("op", ["aten.bernoulli.default", "aten.bernoulli.Tensor"])
def test_bernoulli_probability_out_of_range(sess, op, p):
    # The CUDA kernel asserts on the device and ends the CUDA context (#25 B,
    # found by the CUDA fuzz run); the CPU kernel raises after allocating.
    probs = torch.tensor([0.5, p, 0.0, 1.0])
    if op == "aten.bernoulli.default":
        g = graph(sess, [(torch.float32, (4,))], [(op, [tin(0), NONE])], [(torch.float32, (4,))])
        r = run(sess, g, [probs])
    else:
        g = graph(sess, [(torch.float32, (4,)), (torch.float32, (4,))], [(op, [tin(0), tin(1), NONE])],
                  [(torch.float32, (4,))])
        r = run(sess, g, [torch.zeros(4), probs])
    expect(r, E.ERROR_RUNTIME_CHECK, E.STAGE_E2_RUNTIME)
    ok_after(sess)


def test_bernoulli_in_range_ok(sess):
    g = graph(sess, [(torch.float32, (4,))], [("aten.bernoulli.default", [tin(0), NONE])], [(torch.float32, (4,))])
    r = run(sess, g, [torch.tensor([0.0, 1.0, 0.0, 1.0])])
    assert decode(r.returned[0]).tolist() == [0.0, 1.0, 0.0, 1.0]


def test_bernoulli_empty_self_skips_p(sess):
    # The kernels return an empty self without reading p.
    g = graph(sess, [(torch.float32, (0,)), (torch.float32, (1,))],
              [("aten.bernoulli.Tensor", [tin(0), tin(1), NONE])], [(torch.float32, (0,))])
    r = run(sess, g, [torch.zeros(0), torch.tensor([5.0])])
    assert decode(r.returned[0]).shape == (0,)


def _grid_sampler_backward(sess, grid, mode, padding, align=False):
    dt = grid.dtype
    g = graph(sess, [(dt, (1, 2, 3, 3)), (dt, (1, 2, 5, 5)), (dt, (1, 3, 3, 2))],
              [("aten.grid_sampler_2d_backward.default",
                [tin(0), tin(1), tin(2), I(mode), I(padding), B(align), gpb.Arg(bools=gpb.BoolList(values=[True, True]))])],
              [(dt, (1, 2, 5, 5)), (dt, (1, 3, 3, 2))], outputs=[(0, 0), (0, 1)])
    return run(sess, g, [torch.ones(1, 2, 3, 3, dtype=dt), torch.randn(1, 2, 5, 5, dtype=dt), grid])


def _grid(fill, where):
    g = torch.rand(1, 3, 3, 2) * 2 - 1
    if where == "y":
        g[..., 1] = fill
    elif where == "one":
        g.view(-1)[1] = fill
    else:
        g.fill_(fill)
    return g


NAN, INF = float("nan"), float("inf")


# The CPU bilinear backward keeps a NaN coordinate under border or reflection
# padding (reflection makes +-inf NaN) and adds into grad_input at the
# offset NaN converts to: an out-of-bounds write that killed the worker with
# SIGSEGV. An all-NaN grid wraps to an offset that did not fault. CUDA checks
# every write and runs these.
@pytest.mark.parametrize("mode,padding,fill,where", [
    (0, 1, NAN, "y"), (0, 1, NAN, "one"), (0, 1, NAN, "all"), (0, 2, NAN, "y"), (0, 2, INF, "y"),
    (0, 2, -INF, "one"), (1, 1, NAN, "y"), (2, 2, INF, "one"),
])
def test_grid_sampler_backward_non_finite_grid(sess, mode, padding, fill, where):
    r = _grid_sampler_backward(sess, _grid(fill, where), mode, padding)
    if sess.device.type == "cuda":
        assert isinstance(r, cpb.ExecuteResult), r
        return
    expect(r, E.ERROR_RUNTIME_CHECK, E.STAGE_E2_RUNTIME)
    assert "NaN or infinite" in r.message
    ok_after(sess)


# A finite float32 value of 3e38 overflows to inf when the kernel scales it
# to the input size, and reflection turns that into NaN as well.
@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("fill", [3e38, -3e38])
def test_grid_sampler_backward_reflection_overflow(sess, align, fill):
    r = _grid_sampler_backward(sess, _grid(fill, "one"), 0, 2, align)
    if sess.device.type == "cuda":
        assert isinstance(r, cpb.ExecuteResult), r
        return
    expect(r, E.ERROR_RUNTIME_CHECK, E.STAGE_E2_RUNTIME)
    assert "NaN or infinite" in r.message
    ok_after(sess)


# The float16 kernel unnormalizes in float16: 60000 scaled to a width of 5
# passes 65504 and becomes inf, though it fits in float32.
@pytest.mark.parametrize("align", [False, True])
def test_grid_sampler_backward_reflection_overflow_float16(sess, align):
    r = _grid_sampler_backward(sess, _grid(60000.0, "one").half(), 0, 2, align)
    if sess.device.type == "cuda":
        assert isinstance(r, cpb.ExecuteResult), r
        return
    expect(r, E.ERROR_RUNTIME_CHECK, E.STAGE_E2_RUNTIME)
    assert "NaN or infinite" in r.message
    ok_after(sess)


# Coordinates that stay finite once scaled are clipped safely, and border
# padding clips an overflowed coordinate.
@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("padding,fill,dtype", [(2, 1e37, torch.float32), (2, 3e38, torch.float64),
                                                (1, 3e38, torch.float32), (2, 2000.0, torch.float16)])
def test_grid_sampler_backward_large_finite_grid_runs(sess, align, padding, fill, dtype):
    r = _grid_sampler_backward(sess, _grid(fill, "one").to(dtype), 0, padding, align)
    assert isinstance(r, cpb.ExecuteResult), r


# Zeros padding masks every corner it cannot sample, so NaN runs there.
@pytest.mark.parametrize("padding,fill", [(0, NAN), (0, INF), (1, 0.5), (2, 3.0)])
def test_grid_sampler_backward_finite_or_zeros_padding_runs(sess, padding, fill):
    r = _grid_sampler_backward(sess, _grid(fill, "y"), 0, padding)
    assert isinstance(r, cpb.ExecuteResult), r


@pytest.mark.parametrize("std", [-1.0, float("nan")])
@pytest.mark.parametrize("op", ["aten.normal.float_Tensor", "aten.normal.Tensor_Tensor"])
def test_normal_negative_std(sess, op, std):
    # The CUDA kernels check std >= 0 with _assert_async, which ends the CUDA
    # context (#25 B).
    stds = torch.tensor([1.0, std, 0.0])
    if op == "aten.normal.float_Tensor":
        g = graph(sess, [(torch.float32, (3,))], [(op, [F(0.0), tin(0), NONE])], [(torch.float32, (3,))])
        r = run(sess, g, [stds])
    else:
        g = graph(sess, [(torch.float32, (3,)), (torch.float32, (3,))], [(op, [tin(0), tin(1), NONE])],
                  [(torch.float32, (3,))])
        r = run(sess, g, [torch.zeros(3), stds])
    expect(r, E.ERROR_RUNTIME_CHECK, E.STAGE_E2_RUNTIME)
    ok_after(sess)


def test_normal_zero_std_ok(sess):
    g = graph(sess, [(torch.float32, (3,))], [("aten.normal.float_Tensor", [F(2.0), tin(0), NONE])],
              [(torch.float32, (3,))])
    assert decode(run(sess, g, [torch.zeros(3)]).returned[0]).tolist() == [2.0, 2.0, 2.0]


def test_expand_to_negative_size(sess):
    # PyTorch's expand of a size-0 tensor returns shape [0, 4, -5] (CUDA fuzz
    # run, seed 17); the worker let the ValueError escape Session.handle.
    g = graph(sess, [(torch.float32, (1,))], [("aten.expand.default", [tin(0), INTS(0, 4, -5), B(True)])],
              [(torch.float32, (0, 4, 0))])
    expect(register(sess, g).error, E.ERROR_SHAPE_MISMATCH, E.STAGE_V4_META)
    ok_after(sess)


@pytest.mark.parametrize("op,shape,args,out", [
    # The CPU kernel sized its weights buffer from 1 / scale and overflowed
    # it (SIGSEGV, worker gone).
    ("aten._upsample_bilinear2d_aa.default", (1, 1, 3, 3), [tin(0), INTS(4, 4), B(False), F(1e-10), F(1e-10)],
     (1, 1, 4, 4)),
    ("aten._upsample_bilinear2d_aa_backward.default", (1, 1, 4, 4),
     [tin(0), INTS(4, 4), INTS(1, 1, 3, 3), B(False), F(1e-10), F(1e-10)], (1, 1, 3, 3)),
    # The nearest kernels clamp out / scale from above only.
    ("aten.upsample_nearest2d.default", (1, 1, 3, 3), [tin(0), INTS(4, 4), F(1e-30), F(1.0)], (1, 1, 4, 4)),
    ("aten.upsample_nearest1d_backward.default", (1, 1, 4), [tin(0), INTS(4), INTS(1, 1, 3), F(5e-324)],
     (1, 1, 3)),
    ("aten.upsample_trilinear3d.default", (1, 1, 3, 3, 3),
     [tin(0), INTS(4, 4, 4), B(False), F(1.0), F(1.0), F(0.1)], (1, 1, 4, 4, 4)),
])
def test_upsample_scale_out_of_range(sess, op, shape, args, out):
    g = graph(sess, [(torch.float32, shape)], [(op, args)], [(torch.float32, out)])
    err = register(sess, g).error
    expect(err, E.ERROR_SHAPE_MISMATCH, E.STAGE_V4_META)
    assert "out of range" in err.message
    ok_after(sess)


@pytest.mark.parametrize("mode,size,sf", [
    ("nearest", (3, 3), 1.7), ("bilinear", (5, 4), 0.6), ("bicubic", (3, 3), 2.0), ("nearest", (7, 20), 0.15),
])
def test_upsample_scales_from_interpolate_run(sess, mode, size, sf):
    # F.interpolate's own calls: scale s with out = floor(in * s).
    x = torch.randn(1, 2, *size)
    want = torch.nn.functional.interpolate(x, scale_factor=sf, mode=mode)
    op = {"nearest": "aten.upsample_nearest2d.default", "bilinear": "aten.upsample_bilinear2d.default",
          "bicubic": "aten.upsample_bicubic2d.default"}[mode]
    oh, ow = want.shape[2:]
    args = [tin(0), INTS(oh, ow)] + ([] if mode == "nearest" else [B(False)]) + [F(sf), F(sf)]
    g = graph(sess, [(torch.float32, x.shape)], [(op, args)], [(torch.float32, want.shape)])
    r = run(sess, g, [x])
    assert isinstance(r, cpb.ExecuteResult), r
    torch.testing.assert_close(decode(r.returned[0]), want)


def DT(dt):
    return gpb.Arg(dtype=dt)


@pytest.mark.parametrize("op,shape,args,out", [
    ("aten.full.default", None, lambda d: [INTS(4), F(3e39), NONE, NONE, gpb.Arg(device=d), NONE],
     (torch.float32, (4,))),
    ("aten.full.default", None, lambda d: [INTS(4), I(65505), DT(gpb.DTYPE_FLOAT16), NONE, gpb.Arg(device=d), NONE],
     (torch.float16, (4,))),
    ("aten.full_like.default", (torch.uint8, (4,)), lambda d: [tin(0), F(-0.5), NONE, NONE, NONE, NONE, NONE],
     (torch.uint8, (4,))),
    ("aten.fill.Scalar", (torch.int8, (4,)), lambda d: [tin(0), I(128)], (torch.int8, (4,))),
    ("aten.constant_pad_nd.default", (torch.float16, (4,)), lambda d: [tin(0), INTS(1, 1), F(1e5)],
     (torch.float16, (6,))),
])
def test_fill_value_overflow(sess, op, shape, args, out):
    # The kernels convert the value after allocating the output (I3).
    g = graph(sess, [shape] if shape else [], [(op, args(sess.gdevice))], [out])
    err = register(sess, g).error
    expect(err, E.ERROR_SHAPE_MISMATCH, E.STAGE_V4_META)
    assert "without overflow" in err.message
    ok_after(sess)


def test_fill_value_in_range_runs(sess):
    # uint8 takes a negative int down to -255 (two's complement), as PyTorch does.
    g = graph(sess, [], [("aten.full.default", [INTS(2), I(-255), DT(gpb.DTYPE_UINT8), NONE,
                                                gpb.Arg(device=sess.gdevice), NONE])], [(torch.uint8, (2,))])
    r = run(sess, g, [])
    assert decode(r.returned[0]).tolist() == [1, 1]


# ---------------------------------------------------------------- scalar graph inputs (ADR-011)


def _scalar_graph(sess, kinds, nodes, out_meta):
    g = gpb.Graph(opset_version=1, device=sess.gdevice)
    for k in kinds:
        if k in ("int", "float"):
            g.inputs.append(gpb.GraphInput(kind=gpb.GraphInput.KIND_SCALAR, meta=meta(
                torch.int64 if k == "int" else torch.float64, ())))
        else:
            g.inputs.append(gpb.GraphInput(kind=gpb.GraphInput.KIND_TENSOR, meta=meta(*k)))
    for name, args in nodes:
        g.nodes.append(gpb.Node(op_id=NAME[name], args=args))
    g.outputs.append(gpb.ValueRef(node_output=gpb.NodeOutput(node=len(nodes) - 1, output=0)))
    for dt, shape in out_meta:
        g.output_meta.append(meta(dt, shape))
    return g


@pytest.mark.parametrize("op,args", [
    ("aten.arange.default", [tin(0), NONE, NONE, NONE, NONE]),
    ("aten.arange.start", [I(0), tin(0), NONE, NONE, NONE, NONE]),
    ("aten.arange.start_step", [I(0), I(10), tin(0), NONE, NONE, NONE, NONE]),
    ("aten.full.default", [INTS(4), tin(0), NONE, NONE, NONE, NONE]),
])
def test_scalar_input_refused_for_allocating_op(sess, op, args):
    # Meta inference sees a placeholder (1) for a scalar input: arange's end
    # bound to 10**7 at execute allocated 10**7 elements where V5 had counted
    # one, and the shape check came only after the kernel.
    g = _scalar_graph(sess, ["int"], [(op, args)], [(torch.int64, (1,))])
    err = register(sess, g).error
    expect(err, E.ERROR_INVALID_GRAPH, E.STAGE_V3_SCHEMA)
    assert "literal values" in err.message
    ok_after(sess)


def test_scalar_input_still_binds_non_allocating_op(sess):
    # A lifted Python float (the client's weak-scalar path) keeps working and
    # uses the bound value, not the placeholder.
    g = _scalar_graph(sess, [(torch.float32, (3,)), "float"], [("aten.mul.Tensor", [tin(0), tin(1)])],
                      [(torch.float32, (3,))])
    r = register(sess, g)
    assert r.WhichOneof("body") == "graph_registered", r
    ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash)
    ex.bindings.append(tensor_binding(torch.tensor([1.0, 2.0, 3.0])))
    b = cpb.Binding()
    b.scalar.f = 2.5
    ex.bindings.append(b)
    ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
    e = call(sess, cpb.Envelope(request_id=2, execute=ex))[0]
    assert decode(e.execute_result.returned[0]).tolist() == [2.5, 5.0, 7.5]


def _execute_scalar(sess, g, tensors, value):
    r = register(sess, g)
    assert r.WhichOneof("body") == "graph_registered", r
    ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash)
    for t in tensors:
        ex.bindings.append(tensor_binding(t))
    b = cpb.Binding()
    b.scalar.f = value
    ex.bindings.append(b)
    for _ in g.outputs:
        ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
    e = call(sess, cpb.Envelope(request_id=2, execute=ex))[0]
    return e.error if e.WhichOneof("body") == "error" else e.execute_result


@pytest.mark.parametrize("p", [-1.0, float("nan"), float("-inf")])
def test_pdist_p_from_scalar_input_is_checked(sess, p):
    # V4 checked pdist's p against the placeholder 1.0 and nothing checked
    # the bound value: p = -1 returned zeros and NaN returned NaN (BUGS.md
    # #80). The value is now checked before any kernel runs.
    g = _scalar_graph(sess, [(torch.float32, (4, 3)), "float"], [("aten._pdist_forward.default", [tin(0), tin(1)])],
                      [(torch.float32, (6,))])
    x = torch.randn(4, 3)
    err = _execute_scalar(sess, g, [x], p)
    expect(err, E.ERROR_RUNTIME_CHECK, E.STAGE_E2_RUNTIME)
    assert "p must be non-negative" in err.message
    r = _execute_scalar(sess, g, [x], 3.0)
    assert torch.allclose(decode(r.returned[0]), torch.pdist(x, 3.0), atol=1e-5)


def _distance_backward_p(sess, op, p):
    """(graph, tensors) for op's backward with p a literal, or the last graph
    input when p is None."""
    f = torch.float32
    x1, x2 = torch.randn(4, 3), torch.randn(5, 3)
    if op == "cdist":
        ts = [torch.ones(4, 5), x1, x2, torch.cdist(x1, x2)]
        args = lambda q: [tin(0), tin(1), tin(2), q, tin(3)]  # noqa: E731
    else:
        ts = [torch.ones(6), x1, torch.pdist(x1)]
        args = lambda q: [tin(0), tin(1), q, tin(2)]  # noqa: E731
    kinds = [(f, tuple(t.shape)) for t in ts]
    nodes = [(f"aten._{op}_backward.default", args(F(p) if p is not None else tin(len(ts))))]
    if p is None:
        return _scalar_graph(sess, [*kinds, "float"], nodes, [(f, (4, 3))]), ts
    return graph(sess, kinds, nodes, [(f, (4, 3))]), ts


@pytest.mark.parametrize("op", ["cdist", "pdist"])
@pytest.mark.parametrize("p", [-1.0, -3.5, float("nan")])
def test_distance_backward_p_is_checked(sess, op, p):
    # GH#262: neither backward had a validator, so p = -1 or NaN computed
    # wrong or NaN gradients, as a literal (pdist) or a scalar input (both).
    g, _ = _distance_backward_p(sess, op, p)
    err = register(sess, g).error
    expect(err, E.ERROR_INVALID_GRAPH)
    assert "p must be non-negative" in err.message
    g, ts = _distance_backward_p(sess, op, None)
    err = _execute_scalar(sess, g, ts, p)
    expect(err, E.ERROR_RUNTIME_CHECK, E.STAGE_E2_RUNTIME)
    assert "p must be non-negative" in err.message
    r = _execute_scalar(sess, g, ts, 2.0)
    assert isinstance(r, cpb.ExecuteResult), r
    ok_after(sess)


@pytest.mark.parametrize("dt", [torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64])
@pytest.mark.parametrize("op", ["smooth_l1_loss", "huber_loss", "smooth_l1_loss_backward", "huber_loss_backward"])
def test_integer_losses_are_refused(sess, op, dt):
    # An integer beta below 1 truncates to 0 in the CPU kernels, and the
    # vectorized smooth_l1_loss_backward then divides by zero: SIGFPE, the
    # worker gone. The losses take floating-point inputs only.
    x = (torch.arange(64) % 7).to(dt)
    ins = [x, x.flip(0)] if op.endswith("loss") else [x, x, x.flip(0)]
    k = len(ins)
    nodes = [(f"aten.{op}.default", [tin(i) for i in range(k)] + [I(0), F(0.5)])]
    g = graph(sess, [(dt, (64,))] * k, nodes, [(dt, (64,))])
    err = register(sess, g).error
    expect(err, E.ERROR_SHAPE_MISMATCH, E.STAGE_V4_META)
    assert "floating-point" in err.message
    ok_after(sess)


def test_a_floating_loss_with_an_integer_target_still_runs(sess):
    x, t = torch.randn(64), torch.arange(64) % 3
    f = torch.float32
    g = graph(sess, [(f, (64,)), (torch.int64, (64,))],
              [("aten.smooth_l1_loss.default", [tin(0), tin(1), I(0), F(0.5)])], [(f, (64,))])
    r = run(sess, g, [x, t])
    assert torch.allclose(decode(r.returned[0]), torch.nn.functional.smooth_l1_loss(
        x, t.float(), beta=0.5, reduction="none"))


def test_fused_tensor_lr_refuses_a_scalar_input(sess):
    # GH#190: the .tensor_lr kernels read lr as one float32 tensor; a scalar
    # input reaches them as a Python number, so V4 refuses it.
    lst = [gpb.Arg(tensors=gpb.TensorList(items=[tin(i).tensor])) for i in (0, 1)]
    g = _scalar_graph(sess, [(torch.float32, (4,)), (torch.float32, (4,)), "float"],
                      [("reflop.fused_sgd.tensor_lr", [*lst, gpb.Arg(tensors=gpb.TensorList()), F(0.0), F(0.0),
                                                       tin(2), F(0.0), B(False), B(False), B(False), NONE, NONE])],
                      [(torch.float32, (4,))])
    err = register(sess, g).error
    expect(err, E.ERROR_SHAPE_MISMATCH, E.STAGE_V4_META)
    assert "lr must be a tensor" in err.message
    ok_after(sess)


@pytest.mark.parametrize("p", [5.0, -3.0, float("nan")])
def test_dropout_p_from_scalar_input_is_checked(sess, p):
    # The CPU kernel refused these only inside bernoulli_; the CUDA kernel
    # returned wrong values.
    g = _scalar_graph(sess, [(torch.float32, (8,)), "float"],
                      [("aten.native_dropout.default", [tin(0), tin(1), B(True)])], [(torch.float32, (8,))])
    err = _execute_scalar(sess, g, [torch.ones(8)], p)
    expect(err, E.ERROR_RUNTIME_CHECK, E.STAGE_E2_RUNTIME)
    assert "must be in [0, 1]" in err.message
    r = _execute_scalar(sess, g, [torch.ones(8)], 0.0)
    assert decode(r.returned[0]).tolist() == [1.0] * 8
    ok_after(sess)


@pytest.mark.parametrize("ord_", [-1.0, float("inf")])
def test_foreach_norm_ord_from_scalar_input_is_checked(sess, ord_):
    # The precheck refuses these norms of an empty tensor; V4 ran it with
    # the placeholder ord 1.
    xs = gpb.Arg(tensors=gpb.TensorList(items=[tin(0).tensor]))
    g = _scalar_graph(sess, [(torch.float32, (0,)), "float"], [("aten._foreach_norm.Scalar", [xs, tin(1), NONE])],
                      [(torch.float32, ())])
    err = _execute_scalar(sess, g, [torch.ones(0)], ord_)
    expect(err, E.ERROR_RUNTIME_CHECK, E.STAGE_E2_RUNTIME)
    assert "undefined" in err.message
    r = _execute_scalar(sess, g, [torch.ones(0)], 2.0)
    assert decode(r.returned[0]).item() == 0.0


def test_scalar_recheck_runs_before_any_kernel(sess):
    # The checks run once per execute, before node 0, and name the node.
    g = _scalar_graph(sess, [(torch.float32, (4, 3)), "float"],
                      [("aten.neg.default", [tin(0)]), ("aten._pdist_forward.default", [tnode(0), tin(1)])],
                      [(torch.float32, (6,))])
    err = _execute_scalar(sess, g, [torch.randn(4, 3)], -1.0)
    expect(err, E.ERROR_RUNTIME_CHECK, E.STAGE_E2_RUNTIME)
    assert err.has_node and err.node_index == 1
    ok_after(sess)


@pytest.mark.parametrize("which", ["floats", "ints"])
def test_scalar_list_literal_respects_max_list_length(which):
    # Scalar[] literals skipped the list cap every other list kind has
    # (BUGS.md #81): 10**6 floats reached the validators.
    sess = make_session("cpu", max_list_length=4)
    vals = [1] * 5
    lit = gpb.Arg(ints=gpb.Int64List(values=vals)) if which == "ints" else \
        gpb.Arg(floats=gpb.DoubleList(values=vals))
    xs = gpb.Arg(tensors=gpb.TensorList(items=[tin(0).tensor] * 2))
    g = graph(sess, [(torch.float32, (3,))], [("aten._foreach_mul.ScalarList", [xs, lit])], [(torch.float32, (3,))])
    r = register(sess, g)
    expect(r.error, E.ERROR_INVALID_GRAPH, E.STAGE_V3_SCHEMA)
    assert "list too long" in r.error.message
    lit = gpb.Arg(floats=gpb.DoubleList(values=[2.0, 3.0]))
    g = graph(sess, [(torch.float32, (3,))], [("aten._foreach_mul.ScalarList", [xs, lit])], [(torch.float32, (3,))])
    assert decode(run(sess, g, [torch.ones(3)]).returned[0]).tolist() == [2.0] * 3


# ---------------------------------------------------------------- uninitialized memory (I13)


@pytest.mark.parametrize("op,args,out", [
    ("aten.empty.memory_format", lambda d: [INTS(64, 64), NONE, NONE, gpb.Arg(device=d), NONE, NONE], (64, 64)),
    ("aten.empty_strided.default", lambda d: [INTS(64, 64), INTS(64, 1), NONE, NONE, gpb.Arg(device=d), NONE], (64, 64)),
])
def test_empty_is_zero(sess, op, args, out):
    # Dirty the allocator first so stale memory would show.
    junk = graph(sess, [(torch.float32, out)], [("aten.mul.Tensor", [tin(0), F(7.0)])], [(torch.float32, out)])
    run(sess, junk, [torch.full(out, 3.0)])
    g = graph(sess, [], [(op, args(sess.gdevice))], [(torch.float32, out)])
    r = run(sess, g, [])
    assert decode(r.returned[0]).abs().sum().item() == 0.0


@pytest.mark.parametrize("op,args", [
    ("aten.new_empty.default", [INTS(64, 64), NONE, NONE, NONE, NONE]),
    ("aten.new_empty_strided.default", [INTS(64, 64), INTS(64, 1), NONE, NONE, NONE, NONE]),
])
def test_new_empty_is_zero(sess, op, args):
    out = (64, 64)
    junk = graph(sess, [(torch.float32, out)], [("aten.mul.Tensor", [tin(0), F(7.0)])], [(torch.float32, out)])
    run(sess, junk, [torch.full(out, 3.0)])
    g = graph(sess, [(torch.float32, (2,))], [(op, [tin(0), *args])], [(torch.float32, out)])
    r = run(sess, g, [torch.full((2,), 5.0)])
    assert decode(r.returned[0]).abs().sum().item() == 0.0


def test_empty_like_is_zero(sess):
    g = graph(sess, [(torch.float32, (32,))], [("aten.empty_like.default", [tin(0), NONE, NONE, NONE, NONE, NONE])],
              [(torch.float32, (32,))])
    r = run(sess, g, [torch.full((32,), 5.0)])
    assert decode(r.returned[0]).abs().sum().item() == 0.0


def test_ctc_log_alpha_unwritten(sess):
    """_ctc_loss leaves log_alpha unwritten past each input length and past
    2 * target_length + 1 (#25 D); the worker fills it with -inf."""
    il, tl = [6, 3, 0], [2, 1, 0]
    shape = (3, 6, 5)
    junk = graph(sess, [(torch.float32, shape)], [("aten.mul.Tensor", [tin(0), F(7.0)])], [(torch.float32, shape)])
    run(sess, junk, [torch.full(shape, 3.0)])
    lp = torch.randn(6, 3, 5).log_softmax(2)
    tg = torch.tensor([[1, 2, 3], [4, 1, 1], [2, 2, 2]])
    g = graph(sess, [(torch.float32, (6, 3, 5)), (torch.int64, (3, 3))],
              [("aten._ctc_loss.default", [tin(0), tin(1), INTS(*il), INTS(*tl), I(0), B(False)])],
              [(torch.float32, (3,)), (torch.float32, shape)], outputs=[(0, 0), (0, 1)])
    r = run(sess, g, [lp, tg])
    assert isinstance(r, cpb.ExecuteResult), r
    nll, la = decode(r.returned[0]), decode(r.returned[1])
    want_nll, want_la = torch.ops.aten._ctc_loss.default(lp, tg, il, tl, 0, False)
    assert torch.allclose(nll, want_nll, atol=1e-5)
    for b in range(3):
        written = la[b, :il[b], :2 * tl[b] + 1]
        assert torch.allclose(written, want_la[b, :il[b], :2 * tl[b] + 1], atol=1e-5)
        rest = torch.ones(shape[1:], dtype=torch.bool)
        rest[:il[b], :2 * tl[b] + 1] = False
        assert (la[b][rest] == float("-inf")).all(), la[b]
    # The backward reads only the written region: the filled log_alpha gives
    # the same gradient.
    grad = torch.ones(3)
    bw = torch.ops.aten._ctc_loss_backward.default
    assert torch.allclose(bw(grad, lp, tg, il, tl, want_nll, want_la, 0, False),
                          bw(grad, lp, tg, il, tl, want_nll, la, 0, False), atol=1e-5)


# ---------------------------------------------------------------- resources


def test_peak_larger_than_device():
    """OUT_OF_MEMORY (so the client raises torch.OutOfMemoryError), but at a
    validation stage. reflopd ends another Guest's detached session only for an
    OOM raised while running (no stage or E1-E3); reported at E*, this graph
    would let any Guest end every detached session on the GPU (fixed in 0.1.8,
    see eviction_test.go)."""
    s = make_session("cpu")
    s.dev_info.total_memory_bytes = 1 << 20  # pretend the device has 1 MiB
    g = graph(s, [], [("aten.full.default", [INTS(1024, 1024), F(1.0), NONE, NONE, gpb.Arg(device=s.gdevice), NONE])],
              [(torch.float32, (1024, 1024))])
    err = register(s, g).error
    expect(err, E.ERROR_OUT_OF_MEMORY, E.STAGE_V5_SAFETY)
    assert err.stage not in (E.STAGE_NONE, E.STAGE_E1_BINDINGS, E.STAGE_E2_RUNTIME, E.STAGE_E3_EXECUTE)


def test_quota_exceeded_is_not_oom():
    """A graph over the identity's device-memory quota is QUOTA, which never
    evicts another Guest's session."""
    s = make_session("cpu")
    s.init.device_memory_quota_bytes = 1 << 20
    g = graph(s, [], [("aten.full.default", [INTS(1024, 1024), F(1.0), NONE, NONE, gpb.Arg(device=s.gdevice), NONE])],
              [(torch.float32, (1024, 1024))])
    expect(register(s, g).error, E.ERROR_QUOTA, E.STAGE_V5_SAFETY)


def test_empty_affine_grid_counts_its_linspaces():
    # The kernel builds a linspace per spatial size even for an empty grid,
    # so V5 counts it (cost.WORKSPACE): 4 MiB here, over the 1 MiB quota.
    s = make_session("cpu")
    s.init.device_memory_quota_bytes = 1 << 20

    def grid(size, out):
        return graph(s, [(torch.float32, (size[0], 2, 3))],
                     [("aten.affine_grid_generator.default", [tin(0), INTS(*size), B(False)])], [(torch.float32, out)])

    err = register(s, grid([2, 1, 0, 1 << 20], (2, 0, 1 << 20, 2))).error
    expect(err, E.ERROR_QUOTA, E.STAGE_V5_SAFETY)
    assert f"~{2 * 2 * 3 * 4 + 4 * (1 << 20)} bytes" in err.message  # theta, and the linspace
    r = run(s, grid([0, 1, 4, 4], (0, 4, 4, 2)), [torch.zeros(0, 2, 3)])
    assert decode(r.returned[0]).shape == (0, 4, 4, 2)


MiB = 1 << 20
ONE = (torch.float32, (1, 1))


def _expand(i, *shape):
    return ("aten.expand.default", [tin(i), INTS(*shape), B(False)])


def _expanded(n, d=1 << 16):
    """Graphs whose kernels copy an input expanded from one element to n x d
    float32 (n * d * 4 bytes, 256 MiB for n = 1024) and return a small output."""
    conv = [_expand(0, 1, n, 256, d // 256), _expand(1, 8, n, 1, 1),
            ("aten.convolution.default", [tnode(0), tnode(1), NONE, INTS(1, 1), INTS(0, 0), INTS(1, 1), B(False),
                                          INTS(0, 0), I(1)])]
    return {
        "mm": ([ONE, ONE], [_expand(0, n, d), _expand(1, d, n), ("aten.mm.default", [tnode(0), tnode(1)])], (n, n)),
        "addmm": ([ONE, ONE, (torch.float32, (n,))],
                  [_expand(0, n, d), _expand(1, d, n), ("aten.addmm.default", [tin(2), tnode(0), tnode(1), I(1), I(1)])],
                  (n, n)),
        "bmm": ([(torch.float32, (1, 1, 1))] * 2,
                [_expand(0, 4, n, d // 4), _expand(1, 4, d // 4, n), ("aten.bmm.default", [tnode(0), tnode(1)])],
                (4, n, n)),
        "cdist": ([ONE], [_expand(0, n, d), ("aten._cdist_forward.default", [tnode(0), tnode(0), F(2.0), NONE])],
                  (n, n)),
        "cdist_p1": ([ONE], [_expand(0, n, d), ("aten._cdist_forward.default", [tnode(0), tnode(0), F(1.0), NONE])],
                     (n, n)),
        "conv": ([(torch.float32, (1, 1, 1, 1))] * 2, conv, (1, 8, 256, d // 256)),
    }


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
@pytest.mark.parametrize("case", list(_expanded(1024)))
def test_expanded_inputs_count_their_copies(dev, case):
    """mm, conv, cdist and others copy a non-contiguous input before they
    run, at its full expanded size. V5 counted only the small output, so a
    graph it sized at a few MiB allocated gigabytes past the quota."""
    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    s = make_session(dev)
    s.init.device_memory_quota_bytes = 64 * MiB
    ins, nodes, out = _expanded(1024)[case]
    err = register(s, graph(s, ins, nodes, [(torch.float32, out)])).error
    expect(err, E.ERROR_QUOTA, E.STAGE_V5_SAFETY)
    # Contiguous inputs of the same sizes add nothing beyond themselves (and,
    # on CUDA, cuBLAS's workspace for the call: ADR-113).
    g = graph(s, [(torch.float32, (64, 256)), (torch.float32, (256, 64))], [("aten.mm.default", [tin(0), tin(1)])],
              [(torch.float32, (64, 64))])
    gemm = cost.GEMM_WORKSPACE if dev == "cuda" else 0
    assert register(s, g).graph_registered.peak_memory_bytes == (2 * 64 * 256 + 64 * 64) * 4 + gemm


_COPYING_VIEWS = {
    "reshape": ("aten.reshape.default", [INTS(-1)]),
    "flatten": ("aten.flatten.using_ints", [I(0), I(1)]),
    "contiguous": ("aten.contiguous.default", [gpb.Arg(memory_format=gpb.MEMORY_FORMAT_CONTIGUOUS)]),
}


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
@pytest.mark.parametrize("case", list(_COPYING_VIEWS))
def test_views_that_copy_count_their_output(dev, case):
    """reshape, flatten and contiguous are views by schema, and V5 charged
    them nothing, but they copy an input they cannot view: eight of them on
    one transposed 4 MiB input allocated 32 MiB more than V5 counted."""
    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    s = make_session(dev)
    s.init.device_memory_quota_bytes = 16 * MiB
    op, extra = _COPYING_VIEWS[case]
    shape = (1024, 1024) if case == "contiguous" else (1024 * 1024,)
    x = (torch.float32, (1024, 1024))
    nodes = [("aten.t.default", [tin(0)])] + [(op, [tnode(0), *extra])] * 8
    g = graph(s, [x], nodes, [(torch.float32, shape)] * 8, outputs=[(k, 0) for k in range(1, 9)])
    err = register(s, g).error
    expect(err, E.ERROR_QUOTA, E.STAGE_V5_SAFETY)
    # Of a contiguous input they are views and cost nothing.
    g = graph(s, [x], [(op, [tin(0), *extra])] * 8, [(torch.float32, shape)] * 8,
              outputs=[(k, 0) for k in range(8)])
    assert register(s, g).graph_registered.peak_memory_bytes == 4 * MiB


def _distance_backward(r1, r2, m):
    f = torch.float32
    return {
        "cdist_backward": ([(f, (r1, r2)), (f, (r1, m)), (f, (r2, m)), (f, (r1, r2))],
                           [("aten._cdist_backward.default", [tin(0), tin(1), tin(2), F(2.0), tin(3)])], (r1, m)),
        "pdist_backward": ([(f, (r1 * (r1 - 1) // 2,)), (f, (r1, m)), (f, (r1 * (r1 - 1) // 2,))],
                           [("aten._pdist_backward.default", [tin(0), tin(1), F(2.0), tin(2)])], (r1, m)),
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("case", list(_expanded(1024)) + list(_distance_backward(256, 256, 1024)))
def test_kernel_copies_fit_the_estimate_cuda(case):
    """Measured: what the kernel allocates while it runs stays within V5's
    estimate. The CUDA cdist and pdist backward kernels fill an
    (r2, r1, m) buffer (256 MiB here, from 1 MiB inputs)."""
    s = make_session("cuda")
    cases = {**_expanded(1024), **_distance_backward(256, 256, 1024)}
    ins, nodes, out = cases[case]
    g = graph(s, ins, nodes, [(torch.float32, out)])
    est = register(s, g).graph_registered.peak_memory_bytes
    xs = [torch.rand(*shape) for _, shape in ins]
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    r = run(s, g, xs, ret=False)
    assert isinstance(r, cpb.ExecuteResult), r
    torch.cuda.synchronize()
    used = torch.cuda.max_memory_allocated() - base
    assert used > 200 * MiB  # the case exercises a large copy or buffer
    # cuBLAS's GEMM workspace and the allocator's rounding are not counted.
    assert used <= est + (32 + 4) * MiB, (used // MiB, est // MiB)


def test_alloc_beyond_numel_limit(sess):
    g = graph(sess, [], [("aten.full.default", [INTS(1 << 21, 1 << 21), F(1.0), NONE, NONE, gpb.Arg(device=sess.gdevice),
                                               NONE])], [(torch.float32, (1 << 21, 1 << 21))])
    err = register(sess, g).error
    assert err.code == E.ERROR_RESOURCE_LIMIT


def test_inline_tensor_limit():
    s = make_session("cpu", max_inline_tensor_bytes=16)
    g = graph(s, [(torch.float32, (8,))], [("aten.neg.default", [tin(0)])], [(torch.float32, (8,))])
    expect(run(s, g, [torch.ones(8)]), E.ERROR_RESOURCE_LIMIT)


# ---------------------------------------------------------------- handles (I8)


def test_unknown_and_freed_handles(sess):
    g = graph(sess, [(torch.float32, (2,))], [("aten.neg.default", [tin(0)])], [(torch.float32, (2,))])
    r = register(sess, g)
    h = b"\x01" * 16
    ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash, bindings=[cpb.Binding(handle=h)],
                     outputs=[cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN)])
    expect(call(sess, cpb.Envelope(request_id=3, execute=ex))[0].error, E.ERROR_UNKNOWN_HANDLE)
    up = cpb.UploadTensor(handle=h, meta=meta(torch.float32, (2,)), data=b"\0" * 8, final=True)
    assert call(sess, cpb.Envelope(request_id=4, upload_tensor=up))[0].WhichOneof("body") == "uploaded"
    assert call(sess, cpb.Envelope(request_id=5, execute=ex))[0].WhichOneof("body") == "execute_result"
    call(sess, cpb.Envelope(request_id=6, free=cpb.Free(handles=[h])))
    expect(call(sess, cpb.Envelope(request_id=7, execute=ex))[0].error, E.ERROR_UNKNOWN_HANDLE)


@pytest.mark.parametrize("h", [bytes(16), b"\xff" + bytes(15), b"short"])
def test_reserved_handles(sess, h):
    up = cpb.UploadTensor(handle=h, meta=meta(torch.float32, (1,)), data=b"\0" * 4, final=True)
    assert call(sess, cpb.Envelope(request_id=8, upload_tensor=up))[0].WhichOneof("body") == "error"


def test_cross_session_handles_do_not_exist():
    a, b = make_session("cpu"), make_session("cpu")
    h = b"\x02" * 16
    up = cpb.UploadTensor(handle=h, meta=meta(torch.float32, (1,)), data=b"\0" * 4, final=True)
    call(a, cpb.Envelope(request_id=1, upload_tensor=up))
    f = call(b, cpb.Envelope(request_id=2, fetch=cpb.Fetch(handles=[h])))
    expect(f[0].error, E.ERROR_UNKNOWN_HANDLE)


def test_rebind_cannot_change_meta(sess):
    h = b"\x03" * 16
    up = cpb.UploadTensor(handle=h, meta=meta(torch.float32, (2,)), data=b"\0" * 8, final=True)
    call(sess, cpb.Envelope(request_id=1, upload_tensor=up))
    g = graph(sess, [(torch.float32, (3,))], [("aten.neg.default", [tin(0)])], [(torch.float32, (3,))])
    r = register(sess, g)
    ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash, bindings=[tensor_binding(torch.ones(3))],
                     outputs=[cpb.OutputSpec(kind=cpb.OutputSpec.KIND_REBIND, handle=h)])
    expect(call(sess, cpb.Envelope(request_id=2, execute=ex))[0].error, E.ERROR_BINDING)


def test_upload_checksum_and_order(sess):
    h = b"\x04" * 16
    m = meta(torch.float32, (4,))
    e = call(sess, cpb.Envelope(request_id=9, upload_tensor=cpb.UploadTensor(handle=h, meta=m, offset=8, data=b"\0" * 8)))
    assert e[0].WhichOneof("body") == "error"
    e = call(sess, cpb.Envelope(request_id=10, upload_tensor=cpb.UploadTensor(handle=h, meta=m, data=b"\0" * 16,
                                                                            final=True, sha256=b"\0" * 32)))
    assert e[0].WhichOneof("body") == "error"


def test_unknown_graph_hash(sess):
    ex = cpb.Execute(graph_hash=b"\x00" * 32)
    expect(call(sess, cpb.Envelope(request_id=1, execute=ex))[0].error, E.ERROR_UNKNOWN_GRAPH)


# ---------------------------------------------------------------- decode


def test_unknown_fields_rejected():
    from reflop_worker.wire import ProtocolError, check_no_unknown

    env = cpb.Envelope(request_id=1)
    raw = env.SerializeToString() + b"\xa8\x1f\x01"  # field 501, varint 1
    parsed = cpb.Envelope()
    parsed.ParseFromString(raw)
    with pytest.raises(ProtocolError):
        check_no_unknown(parsed)


def test_unknown_enum_rejected():
    from reflop_worker.wire import ProtocolError, check_enums

    g = gpb.Graph(device=gpb.Device(kind=77))
    with pytest.raises(ProtocolError):
        check_enums(g)


def test_server_hash_is_recomputed(sess):
    g = graph(sess, [(torch.float32, (2,))], [("aten.neg.default", [tin(0)])], [(torch.float32, (2,))])
    r = register(sess, g)
    from reflop_worker.execute import graph_hash

    assert r.graph_registered.graph_hash == graph_hash(g)[0]


# ---------------------------------------------------------------- ctc backward
# _ctc_loss_backward's kernels read grad, neg_log_likelihood and log_alpha
# without checking their shapes (a short log_alpha crashes the CPU kernel).
# PyTorch has no meta kernel for it; the worker's own checks every shape.

CTC_T, CTC_N, CTC_C = 6, 2, 4


def _ctc_inputs(tl=(2, 2), concat=False):
    g = torch.Generator().manual_seed(0)
    lp = torch.randn(CTC_T, CTC_N, CTC_C, generator=g, dtype=torch.float64).log_softmax(2)
    tg = torch.tensor([[1, 2], [3, 1]])
    if concat:
        tg = torch.cat([tg[i, :n] for i, n in enumerate(tl)])
    il = [CTC_T, CTC_T - 1]
    nll, la = torch.ops.aten._ctc_loss(lp, tg, il, list(tl), 0, False)
    return [torch.ones(CTC_N, dtype=lp.dtype), lp, tg, nll, la], il, list(tl)


def _ctc_backward_graph(sess, ts, il, tl, op="aten._ctc_loss_backward.default"):
    lengths = [INTS(*il), INTS(*tl)]
    return graph(sess, [(t.dtype, tuple(t.shape)) for t in ts],
                 [(op, [tin(0), tin(1), tin(2), *lengths, tin(3), tin(4), I(0), B(False)])],
                 [(torch.float64, (CTC_T, CTC_N, CTC_C))])


@pytest.mark.parametrize("concat", [False, True])
def test_ctc_backward_well_formed_runs(sess, concat):
    ts, il, tl = _ctc_inputs(concat=concat)
    r = run(sess, _ctc_backward_graph(sess, ts, il, tl), ts)
    assert isinstance(r, cpb.ExecuteResult), r
    want = torch.ops.aten._ctc_loss_backward(ts[0], ts[1], ts[2], il, tl, ts[3], ts[4], 0, False)
    torch.testing.assert_close(decode(r.returned[0]).cpu(), want)


def _bad_ctc(name):
    ts, il, tl = _ctc_inputs()
    grad, lp, tg, nll, la = ts
    if name == "short_log_alpha":
        la = la[:, :, :2].contiguous()
    elif name == "short_log_alpha_time":
        la = la[:, :2].contiguous()
    elif name == "log_alpha_dtype":
        la = la.float()
    elif name == "short_grad":
        grad = grad[:1]
    elif name == "short_nll":
        nll = nll[:1]
    elif name == "few_input_lengths":
        il = il[:1]
    elif name == "input_length_past_T":
        il = [CTC_T + 1, CTC_T]
    elif name == "target_length_past_S":
        tl = [3, 2]
        la = torch.zeros(CTC_N, CTC_T, 7, dtype=lp.dtype)
    elif name == "concat_lengths_past_targets":
        tg = torch.tensor([1, 2, 3])
        tl = [2, 2]
    elif name == "targets_3d":
        tg = tg.reshape(2, 2, 1)
    elif name == "log_probs_float16":
        grad, lp, nll, la = (x.half() for x in (grad, lp, nll, la))
    return [grad, lp, tg, nll, la], il, tl


BAD_CTC = ["short_log_alpha", "short_log_alpha_time", "log_alpha_dtype", "short_grad", "short_nll",
           "few_input_lengths", "input_length_past_T", "target_length_past_S", "concat_lengths_past_targets",
           "targets_3d", "log_probs_float16"]


@pytest.mark.parametrize("name", BAD_CTC)
def test_ctc_backward_bad_shapes_rejected_before_running(sess, name):
    ts, il, tl = _bad_ctc(name)
    g = _ctc_backward_graph(sess, ts, il, tl)
    g.output_meta[0].CopyFrom(meta(ts[1].dtype, ts[1].shape))
    r = register(sess, g)
    assert r.WhichOneof("body") == "error", f"{name}: accepted"
    expect(r.error, E.ERROR_INVALID_GRAPH, E.STAGE_V4_META)
    ok_after(sess)


def test_ctc_backward_with_tensor_lengths_rejected(sess):
    ts, il, tl = _ctc_inputs()
    ins = [*ts[:3], torch.tensor(il), torch.tensor(tl), *ts[3:]]
    g = graph(sess, [(t.dtype, tuple(t.shape)) for t in ins],
              [("aten._ctc_loss_backward.Tensor", [tin(0), tin(1), tin(2), tin(3), tin(4), tin(5), tin(6), I(0),
                                                   B(False)])],
              [(torch.float64, (CTC_T, CTC_N, CTC_C))])
    r = register(sess, g)
    assert r.WhichOneof("body") == "error"
    expect(r.error, E.ERROR_INVALID_GRAPH, E.STAGE_V4_META)
    ok_after(sess)


def _cat_graph(sess, shapes, dim, out_shape):
    lst = gpb.Arg(tensors=gpb.TensorList(items=[tin(i).tensor for i in range(len(shapes))]))
    return graph(sess, [(torch.float32, s) for s in shapes], [("aten.cat.default", [lst, I(dim)])],
                 [(torch.float32, out_shape)])


def test_cat_takes_its_rank_from_inputs_that_are_not_legacy_empty(sess):
    """cat skips legacy empty tensors (shape [0]) when it wraps dim, as
    PyTorch does; Hugging Face's KV cache starts as one and grows along
    dim=-2 (BUGS #134). V3 used to take the rank from the first input."""
    x = torch.randn(1, 2, 3, 4)
    r = run(sess, _cat_graph(sess, [(0,), (1, 2, 3, 4)], -2, (1, 2, 3, 4)), [torch.tensor([]), x])
    assert isinstance(r, cpb.ExecuteResult), r
    assert torch.equal(decode(r.returned[0]), x)
    # A dim outside the real input's rank is still refused.
    expect(register(sess, _cat_graph(sess, [(0,), (1, 2, 3, 4)], 4, (1, 2, 3, 4))).error,
           E.ERROR_INVALID_GRAPH, E.STAGE_V3_SCHEMA)
    # With only legacy empty inputs, the rank stays 1.
    expect(register(sess, _cat_graph(sess, [(0,), (0,)], 1, (0,))).error, E.ERROR_INVALID_GRAPH, E.STAGE_V3_SCHEMA)
    ok_after(sess)


def test_quota_change_reaches_a_running_session():
    """reflopd sends a running worker the Owner's quotas when they change
    (OwnerAllowed, ADR-183): a device-memory quota set after the session
    opened binds its next graph; a field reflopd did not send keeps the
    quota the session has."""
    s = make_session("cpu")
    g = graph(s, [], [("aten.full.default", [INTS(1024, 1024), F(1.0), NONE, NONE, gpb.Arg(device=s.gdevice), NONE])],
              [(torch.float32, (1024, 1024))])
    h = register(s, g).graph_registered.graph_hash
    s.set_quotas(wpb.OwnerAllowed(device_memory_quota_bytes=1 << 20))
    # The graph registered under no quota is checked again before it runs:
    # an Execute straight away, not a new registration.
    ex = cpb.Execute(graph_hash=h, outputs=[cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN)])
    expect(call(s, cpb.Envelope(request_id=3, execute=ex))[0].error, E.ERROR_QUOTA, E.STAGE_V5_SAFETY)
    s.set_quotas(wpb.OwnerAllowed(execute_flops_quota=7))
    assert s.executor.device_memory_quota == 1 << 20 and s.executor.flops_quota == 7
    g2 = graph(s, [], [("aten.full.default", [INTS(1024, 1025), F(1.0), NONE, NONE, gpb.Arg(device=s.gdevice), NONE])],
               [(torch.float32, (1024, 1025))])
    expect(register(s, g2).error, E.ERROR_QUOTA, E.STAGE_V5_SAFETY)
    s.set_quotas(wpb.OwnerAllowed())  # nothing sent: unchanged
    assert s.init.device_memory_quota_bytes == 1 << 20 and s.executor.flops_quota == 7
    s.set_quotas(wpb.OwnerAllowed(device_memory_quota_bytes=0, execute_flops_quota=0))  # lifted
    assert register(s, g2).HasField("graph_registered")
    assert isinstance(run(s, g, []), cpb.ExecuteResult)
