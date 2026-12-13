# SPDX-License-Identifier: Apache-2.0
"""histc and bincount (GH#240, ADR-135). PyTorch's CPU histc bins in the
input dtype: bfloat16 or float16 with more than 256 bins, and ranges too
wide or too narrow for the dtype, give a bin past the histogram and write
outside it. The worker bins float16 and bfloat16 in float32 and refuses the
ranges it cannot bin exactly. bincount's output length is the largest value
plus one, so the worker sizes it with reflop.bincount_size first and bounds
every value before reflop.bincount_static writes."""

from __future__ import annotations

import pytest
import torch
from helpers import make_session
from parity import Call, infer_outputs, worker
from reflop_worker._pb import compute_pb2 as cpb
from test_corpus import ok_after

H, SIZE, STATIC = "aten.histc.default", "reflop.bincount_size.default", "reflop.bincount_static.default"
I64_MAX = 2**63 - 1


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def sess(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    return make_session(request.param)


def _run(sess, call):
    outs, err = infer_outputs(sess, call)
    if err is not None:
        return "rejected", err
    return worker(sess, call, outs)


def _refused(sess, call, stages):
    kind, err = _run(sess, call)
    assert kind in ("rejected", "failed"), (kind, err)
    assert err.stage in stages, cpb.ValidationStage.Name(err.stage)
    ok_after(sess)


STATIC_STAGES = (cpb.STAGE_V3_SCHEMA, cpb.STAGE_V4_META)
RUNTIME = (cpb.STAGE_E2_RUNTIME,)
x = torch.linspace(-1, 1, 64)

REFUSED_STATIC = [
    ("float32 range wider than float32", Call(H, [x, 4, -3e38, 3e38])),
    ("range equal after rounding to float32", Call(H, [x, 4, 1.0, 1.0 + 1e-9])),
    ("float64 range whose width overflows", Call(H, [x.double(), 4, -1e308, 1e308])),
    ("width times bins overflows", Call(H, [x, 2**20, -1e33, 1e33])),
    ("subnormal width", Call(H, [x, 4, 0.0, 1e-40])),
    ("infinite range", Call(H, [x, 4, 0.0, float("inf")])),
    ("float32 bins above 2**20", Call(H, [x, 2**20 + 1, -1.0, 1.0])),
    ("float64 bins above 2**40", Call(H, [x.double(), 2**40 + 1, -1.0, 1.0])),
    ("integer input", Call(H, [torch.arange(8), 4, 0.0, 8.0])),
    ("bool input", Call(H, [torch.ones(8, dtype=torch.bool), 4, 0.0, 1.0])),
    ("negative minlength", Call(SIZE, [torch.tensor([1, 2]), -1])),
    ("negative size", Call(STATIC, [torch.tensor([1, 2]), None, -1])),
    ("weights of another length", Call(STATIC, [torch.tensor([1, 2]), torch.ones(3), 3])),
    ("complex weights", Call(STATIC, [torch.tensor([1, 2]), torch.ones(2, dtype=torch.complex64), 3])),
    ("bool values", Call(STATIC, [torch.tensor([True, False]), None, 2])),
    ("float values", Call(STATIC, [torch.tensor([1.0, 2.0]), None, 3])),
    ("2-D values", Call(STATIC, [torch.tensor([[1, 2]]), None, 3])),
]

REFUSED_RUNTIME = [
    ("NaN in the data sets a NaN range", Call(H, [torch.tensor([0.5, float("nan")]), 4, 0.0, 0.0])),
    ("infinite data sets an infinite range", Call(H, [torch.tensor([0.5, float("inf")]), 4, 0.0, 0.0])),
    ("data range too wide for float32", Call(H, [torch.tensor([-3e38, 3e38]), 4, 0.0, 0.0])),
    ("negative value sizes nothing", Call(SIZE, [torch.tensor([3, -1]), 0])),
    ("int64 max would overflow the size", Call(SIZE, [torch.tensor([I64_MAX]), 0])),
    ("value equal to size", Call(STATIC, [torch.tensor([0, 4]), None, 4])),
    ("negative value", Call(STATIC, [torch.tensor([-1, 0]), torch.ones(2), 4])),
    ("uint8 value past size", Call(STATIC, [torch.tensor([255], dtype=torch.uint8), None, 4])),
]


@pytest.mark.parametrize("case", REFUSED_STATIC, ids=[c[0] for c in REFUSED_STATIC])
def test_refused_at_registration(sess, case):
    _refused(sess, case[1], STATIC_STAGES)


@pytest.mark.parametrize("case", REFUSED_RUNTIME, ids=[c[0] for c in REFUSED_RUNTIME])
def test_refused_before_the_kernel(sess, case):
    _refused(sess, case[1], RUNTIME)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rng", [(0.0, 0.0), (-1.0, 1.0)])
def test_low_precision_bins_past_256_stay_in_bounds(sess, dtype, rng):
    # The CPU kernel run on this input writes up to 1024 bins past the end.
    a = torch.linspace(-1, 1, 4096).to(dtype)
    kind, got = _run(sess, Call(H, [a, 1024, *rng]))
    assert kind == "ran", got
    assert torch.equal(got[0], torch.histc(a.float(), 1024, *rng).to(dtype))


def test_constant_input_past_2_24_gets_two_distinct_edges(sess):
    # CUDA widens a constant input's range by 1 in float32, which rounds back
    # to the value past 2**24; the worker widens it by one ulp on every device.
    a = torch.full((5,), 2.0**25)
    kind, got = _run(sess, Call(H, [a, 4, 0.0, 0.0]))
    assert kind == "ran", got
    assert torch.equal(got[0], torch.histc(a, 4))


def test_largest_safe_values_run(sess):
    kind, got = _run(sess, Call(H, [x, 2**20, -1.0, 1.0]))
    assert kind == "ran" and got[0].sum() == 64, got
    v = torch.tensor([0, 9, 9])
    kind, got = _run(sess, Call(SIZE, [v, 0]))
    assert kind == "ran" and int(got[0]) == 10, got
    kind, got = _run(sess, Call(STATIC, [v, None, 10]))
    assert kind == "ran" and torch.equal(got[0], torch.bincount(v)), got


@pytest.mark.parametrize("w", [None, torch.tensor([0.5, 1.0, 2.0, -1.0]), torch.tensor([1, 2, 3, 4])])
def test_large_cuda_bincount_does_not_use_the_kernel(sess, monkeypatch, w):
    # Past 2**31 bins PyTorch's CUDA kernel overflows value * size in int64
    # and writes before its output; the worker counts with scatter_add_ there.
    from reflop_worker import natives

    if sess.device.type != "cuda":
        pytest.skip("CUDA only")
    monkeypatch.setattr(natives, "CUDA_BINCOUNT_MAX", 4)
    monkeypatch.setattr(torch, "bincount", lambda *a, **k: pytest.fail("the bincount kernel ran"))
    v = torch.tensor([7, 0, 7, 5])
    kind, got = _run(sess, Call(STATIC, [v, w, 9]))
    assert kind == "ran", got
    want = torch.ops.aten.bincount.default(v, w, 9)
    assert got[0].dtype == want.dtype and torch.equal(got[0], want)
