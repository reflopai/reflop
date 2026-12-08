# SPDX-License-Identifier: Apache-2.0
"""Returned outputs must fit the one frame that carries them back (sweep F-7).

E1 checked each KIND_RETURN output alone against max_fetch_bytes (16 GiB),
not their total against max_frame_bytes (64 MiB). A larger result passed
E1, the graph ran, the execute committed (handles rebound, RNG advanced),
and only then did sending the ExecuteResult fail, as ERROR_INTERNAL. The
Guest saw a failed execute whose side effects had happened. The Python
client splits large returns into stored handles, so only a raw-protocol
Guest could do this. Now E1 refuses the execute before anything runs.
"""

from __future__ import annotations

import pytest
import torch
from helpers import INTS, B, call, graph, make_session, register, tin
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb
from reflop_worker._pb import worker_pb2 as wpb
from test_corpus import expect, ok_after

F32 = torch.float32
FRAME = 1 << 20
H = b"\x01" * 16
K = cpb.OutputSpec


def _execute(sess, g, outputs):
    r = register(sess, g)
    assert r.WhichOneof("body") == "graph_registered", r
    ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash)
    ex.bindings.append(cpb.Binding(handle=H))
    for kind, h in outputs:
        ex.outputs.append(K(kind=kind, handle=h))
    return call(sess, cpb.Envelope(request_id=2, execute=ex))[0]


def _frame(env: cpb.Envelope) -> int:
    """Size of the frame the worker would send for this reply, with every
    counter at its widest."""
    env = cpb.Envelope.FromString(env.SerializeToString())
    env.request_id, env.end = (1 << 64) - 1, True
    r = env.execute_result
    r.duration_us = r.flops = r.peak_memory_bytes = (1 << 64) - 1
    return len(wpb.WorkerEnvelope(client=env).SerializeToString())


def test_a_result_larger_than_a_frame_is_refused_before_the_commit():
    sess = make_session("cpu", max_frame_bytes=FRAME)
    sess.handles.put_new(H, torch.ones(4))
    old = sess.handles.get(H)
    rows = FRAME // 16 + 1  # (rows, 4) float32: just over one frame
    g = graph(sess, [(F32, (4,))],
              [("aten.mul.Scalar", [tin(0), gpb.Arg(f=2.0)]),
               ("aten.expand.default", [tin(0), INTS(rows, 4), B(False)])],
              [(F32, (4,)), (F32, (rows, 4))], outputs=[(0, 0), (1, 0)])
    e = _execute(sess, g, [(K.KIND_REBIND, H), (K.KIND_RETURN, b"")])
    assert e.WhichOneof("body") == "error", "the execute ran and committed"
    expect(e.error, cpb.ERROR_RESOURCE_LIMIT, cpb.STAGE_E1_BINDINGS)
    assert sess.handles.get(H) is old and torch.equal(old, torch.ones(4))
    ok_after(sess)


@pytest.mark.parametrize("shape", [(1,), (1,) * 15])
@pytest.mark.parametrize("n", [1, 64])
def test_every_accepted_result_fits_in_a_frame(shape, n):
    # Around the limit, with one return or many, and with the widest shapes:
    # whatever E1 accepts must be sendable, and results close to a frame
    # are still accepted.
    sess = make_session("cpu", max_frame_bytes=FRAME)
    sess.handles.put_new(H, torch.ones(shape))
    accepted = refused = 0
    for slack in range(-32768, 8192, 1024):
        m = max(1, (FRAME + slack) // (4 * n))
        out = (*shape[:-1], m)
        g = graph(sess, [(F32, shape)], [("aten.expand.default", [tin(0), INTS(*out), B(False)])] * n,
                  [(F32, out)] * n, outputs=[(k, 0) for k in range(n)])
        e = _execute(sess, g, [(K.KIND_RETURN, b"")] * n)
        if e.WhichOneof("body") == "error":
            expect(e.error, cpb.ERROR_RESOURCE_LIMIT, cpb.STAGE_E1_BINDINGS)
            refused += 1
        else:
            assert _frame(e) <= FRAME, (n, out)
            accepted += 1
    assert accepted and refused
