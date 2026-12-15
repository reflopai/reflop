# SPDX-License-Identifier: Apache-2.0
"""SessionRuntime (ADR-158) is a Guest-chosen request: an RNG state from the
Guest is checked on a scratch generator before the session's generator
takes it, an oversized one is refused before any tensor is made, and the
allocator ops need the session's own CUDA device."""

from __future__ import annotations

import pytest
import torch
from helpers import call, make_session
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker.core import RNG_STATE_MAX

S = cpb.SessionRuntime


def _rt(sess, op, rng_state=b""):
    out = call(sess, cpb.Envelope(request_id=1, session_runtime=S(op=op, rng_state=rng_state)))
    assert len(out) == 1
    return out[0]


def _devices():
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@pytest.mark.parametrize("device", _devices())
def test_a_bad_rng_state_leaves_the_generator_alone(device):
    sess = make_session(device)
    before = _rt(sess, S.OP_GET_RNG_STATE).session_runtime_reply.rng_state
    assert before
    bad = bytearray(before)
    if device == "cuda":
        bad[8:16] = (5).to_bytes(8, "little")  # a Philox offset not a multiple of 4
    else:
        bad[-1:] = b""  # one byte short
    for state in (bytes(bad), b"", b"\x00" * (RNG_STATE_MAX + 1)):
        r = _rt(sess, S.OP_SET_RNG_STATE, state)
        assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_BINDING
        assert _rt(sess, S.OP_GET_RNG_STATE).session_runtime_reply.rng_state == before
    good = _rt(sess, S.OP_SET_RNG_STATE, before)
    assert good.WhichOneof("body") == "session_runtime_reply"


def test_allocator_ops_need_a_cuda_device():
    sess = make_session("cpu")
    for op in (S.OP_RESET_PEAK_MEMORY, S.OP_RESET_ACCUMULATED_MEMORY, S.OP_RESET_PEAK_HOST_MEMORY,
               S.OP_RESET_ACCUMULATED_HOST_MEMORY, S.OP_EMPTY_CACHE):
        r = _rt(sess, op)
        assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_BINDING


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_allocator_ops_act_on_the_worker_allocator():
    sess = make_session("cuda")
    t = torch.empty(1 << 22, device="cuda")
    del t
    for op in (S.OP_RESET_PEAK_MEMORY, S.OP_RESET_ACCUMULATED_MEMORY, S.OP_RESET_PEAK_HOST_MEMORY,
               S.OP_RESET_ACCUMULATED_HOST_MEMORY, S.OP_EMPTY_CACHE):
        r = _rt(sess, op)
        assert r.WhichOneof("body") == "session_runtime_reply" and not r.session_runtime_reply.rng_state
    assert torch.cuda.memory_stats()["allocated_bytes.all.freed"] == 0
    assert torch.cuda.memory_reserved() - torch.cuda.memory_allocated() < 1 << 22


def test_an_unknown_op_is_a_protocol_error():
    from reflop_worker.wire import ProtocolError, check_frame

    env = cpb.Envelope(request_id=1, session_runtime=S(op=99))
    with pytest.raises(ProtocolError, match="unknown enum value"):
        check_frame(env)
