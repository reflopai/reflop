# SPDX-License-Identifier: Apache-2.0
"""PyTorch 2.15's CPU flash attention kernels
(`_scaled_dot_product_flash_attention_for_cpu` and its backward) trust
their inputs' shapes, and their meta kernels check none of them. A raw
graph could make the forward read past a smaller key or value and return
it, make the backward write past a smaller out, grad_out or logsumexp
(heap corruption), or divide by an empty head count or sequence (SIGFPE).
The worker now requires the shapes the forward produces
(prechecks._cpu_flash).

The ops are STRICT in the parity test, so it never runs the kernel on a
call the worker refuses, and so cannot see a false rejection. Here every
accepted family runs on the worker and matches PyTorch, and every refused
one is refused before a kernel runs."""

from __future__ import annotations

import pytest
import torch
from helpers import make_session
from parity import Call, check, infer_outputs
from test_corpus import ok_after

A = torch.ops.aten
FWD = "aten._scaled_dot_product_flash_attention_for_cpu.default"
BWD = "aten._scaled_dot_product_flash_attention_for_cpu_backward.default"


@pytest.fixture(scope="module")
def sess():
    return make_session("cpu")


def _t(*shape, dtype=torch.float32, seed=0):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(dtype)


def _calls(b, h, n, s, e, dtype, causal, mask, scale):
    q, k, v = _t(b, h, n, e, dtype=dtype), _t(b, h, s, e, dtype=dtype, seed=1), _t(b, h, s, e, dtype=dtype, seed=2)
    m = None if mask is None else _t(*mask, dtype=dtype, seed=3)
    out, lse = A._scaled_dot_product_flash_attention_for_cpu.default(q, k, v, 0.0, causal, attn_mask=m, scale=scale)
    return [Call(FWD, [q, k, v, 0.0, causal, m, scale]),
            Call(BWD, [torch.ones_like(out), q, k, v, out, lse, 0.0, causal, m, scale])]


ACCEPTED = [
    (2, 3, 4, 6, 8, torch.float32, False, None, None),
    (2, 3, 4, 6, 8, torch.float32, True, None, 0.5),
    (0, 3, 4, 6, 8, torch.float32, False, None, None),   # an empty batch runs
    (2, 3, 4, 6, 0, torch.float32, False, None, None),   # so does an empty head dim
    (1, 2, 5, 5, 16, torch.float64, True, None, None),
    (2, 3, 4, 6, 8, torch.bfloat16, False, None, None),
    (2, 3, 4, 6, 8, torch.float16, False, None, None),
    (2, 3, 4, 6, 8, torch.float32, False, (2, 3, 4, 6), None),
    (2, 3, 4, 6, 8, torch.float32, False, (2, 1, 4, 6), None),
    (2, 3, 4, 6, 8, torch.float32, False, (1, 3, 1, 6), None),
    (2, 3, 4, 6, 8, torch.float32, False, (4, 6), None),
]


@pytest.mark.parametrize("case", ACCEPTED)
def test_the_shapes_the_forward_produces_run_like_pytorch(sess, case):
    for call in _calls(*case):
        outs, err = infer_outputs(sess, call)
        assert err is None, f"{call.op} {case}: {err.message}"
        assert check(sess, call) is None, (call.op, case)
    ok_after(sess)


o = torch.ones
REFUSED = [
    # forward: SIGFPE
    ("empty heads", Call(FWD, [o(2, 0, 4, 8), o(2, 0, 6, 8), o(2, 0, 6, 8), 0.0, False, None, None])),
    ("empty query sequence", Call(FWD, [o(2, 3, 0, 8), o(2, 3, 6, 8), o(2, 3, 6, 8), 0.0, False, None, None])),
    ("empty key sequence", Call(FWD, [o(2, 3, 4, 8), o(2, 3, 0, 8), o(2, 3, 0, 8), 0.0, False, None, None])),
    # forward: reads past key or value
    ("key batch 1", Call(FWD, [o(2, 3, 4, 8), o(1, 3, 6, 8), o(1, 3, 6, 8), 0.0, False, None, None])),
    ("key heads 1", Call(FWD, [o(2, 3, 4, 8), o(2, 1, 6, 8), o(2, 1, 6, 8), 0.0, False, None, None])),
    ("value shorter than key", Call(FWD, [o(2, 3, 4, 8), o(2, 3, 6, 8), o(2, 3, 5, 8), 0.0, False, None, None])),
    # backward: SIGFPE, writes past grad_q's inputs
    ("backward empty heads", Call(BWD, [o(2, 0, 4, 8), o(2, 0, 4, 8), o(2, 0, 6, 8), o(2, 0, 6, 8), o(2, 0, 4, 8),
                                        o(2, 0, 4), 0.0, False, None, None])),
    ("backward query batch 3", Call(BWD, [o(2, 3, 4, 8), o(3, 3, 4, 8), o(2, 3, 6, 8), o(2, 3, 6, 8), o(2, 3, 4, 8),
                                          o(3, 3, 4), 0.0, False, None, None])),
    ("backward empty grad_out", Call(BWD, [o(2, 3, 4, 0), o(2, 3, 4, 8), o(2, 3, 6, 8), o(2, 3, 6, 8),
                                           o(2, 3, 4, 8), o(2, 3, 4), 0.0, False, None, None])),
    ("backward empty out", Call(BWD, [o(2, 3, 4, 8), o(2, 3, 4, 8), o(2, 3, 6, 8), o(2, 3, 6, 8), o(2, 3, 4, 0),
                                      o(2, 3, 4), 0.0, False, None, None])),
    ("backward empty logsumexp", Call(BWD, [o(2, 3, 4, 8), o(2, 3, 4, 8), o(2, 3, 6, 8), o(2, 3, 6, 8),
                                            o(2, 3, 4, 8), o(2, 3, 0), 0.0, False, None, None])),
    ("backward float16 logsumexp", Call(BWD, [o(2, 3, 4, 8).half(), o(2, 3, 4, 8).half(), o(2, 3, 6, 8).half(),
                                              o(2, 3, 6, 8).half(), o(2, 3, 4, 8).half(), o(2, 3, 4).half(), 0.0,
                                              False, None, None])),
    # what the kernels refuse after allocating (I3)
    ("3-D query", Call(FWD, [o(3, 4, 8), o(3, 6, 8), o(3, 6, 8), 0.0, False, None, None])),
    ("value head dim 4", Call(FWD, [o(2, 3, 4, 8), o(2, 3, 6, 8), o(2, 3, 6, 4), 0.0, False, None, None])),
    ("float64 value", Call(FWD, [o(2, 3, 4, 8), o(2, 3, 6, 8), o(2, 3, 6, 8).double(), 0.0, False, None, None])),
    ("bool mask", Call(FWD, [o(2, 3, 4, 8), o(2, 3, 6, 8), o(2, 3, 6, 8), 0.0, False, o(2, 3, 4, 6).bool(), None])),
    ("3-D mask", Call(FWD, [o(2, 3, 4, 8), o(2, 3, 6, 8), o(2, 3, 6, 8), 0.0, False, o(3, 4, 6), None])),
    ("mask past S", Call(FWD, [o(2, 3, 4, 8), o(2, 3, 6, 8), o(2, 3, 6, 8), 0.0, False, o(2, 3, 4, 7), None])),
]


@pytest.mark.parametrize("label,call", REFUSED, ids=[r[0] for r in REFUSED])
def test_shapes_the_kernels_trust_are_refused_at_registration(sess, label, call):
    outs, err = infer_outputs(sess, call)
    assert err is not None, f"{label}: the worker accepted {outs}"
    ok_after(sess)


def test_a_cuda_session_refuses_them():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    cuda = make_session("cuda")
    for call in _calls(2, 3, 4, 6, 8, torch.float32, False, None, None):
        outs, err = infer_outputs(cuda, call)
        # The session does not enable them (before the precheck, which
        # refuses them on CUDA too).
        assert err is not None, call.op
