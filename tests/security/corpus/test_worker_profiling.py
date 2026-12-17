# SPDX-License-Identifier: Apache-2.0
"""The session worker's kernels for the Guest's profiler (ADR-173): only
names, relative times, durations and numbered streams, bounded in number;
a CPU worker records nothing; a second start is refused."""

from __future__ import annotations

import pytest
import torch
from helpers import call, make_session
from reflop_worker import profiling
from reflop_worker._pb import compute_pb2 as cpb

S = cpb.SessionRuntime


def _rt(sess, op):
    out = call(sess, cpb.Envelope(request_id=1, session_runtime=S(op=op)))
    return out[0]


def test_a_cpu_worker_records_no_kernels():
    sess = make_session("cpu")
    assert _rt(sess, S.OP_PROFILE_START).WhichOneof("body") == "session_runtime_reply"
    r = _rt(sess, S.OP_PROFILE_STOP)
    assert r.WhichOneof("body") == "session_runtime_reply" and not r.session_runtime_reply.kernels


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_cuda_worker_returns_its_kernels():
    """In a process of its own, as a worker is: once the reFLOP client has
    registered its device in a process (other tests here do), PyTorch's
    profiler there records no CUDA kernels."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    here = Path(__file__).resolve().parent
    root = here.parents[2]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(here), str(root / "server/worker"),
                                                        str(root / "client/python")]))
    r = subprocess.run([sys.executable, "-c", f"import {Path(__file__).stem} as t; t._cuda_worker_kernels(); "
                        "print('ok')"], env=env, capture_output=True, text=True, timeout=300, cwd=here)
    assert r.returncode == 0 and "ok" in r.stdout, r.stdout + r.stderr


def _cuda_worker_kernels():
    sess = make_session("cuda")
    assert _rt(sess, S.OP_PROFILE_START).WhichOneof("body") == "session_runtime_reply"
    r = _rt(sess, S.OP_PROFILE_START)
    assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_BINDING  # already recording
    a = torch.randn(256, 256, device="cuda")
    for _ in range(3):
        a = torch.relu(a @ a)
    rep = _rt(sess, S.OP_PROFILE_STOP).session_runtime_reply
    assert rep.kernels and all(k.name and len(k.name.encode()) <= profiling.NAME_MAX for k in rep.kernels)
    assert all(k.duration_ns > 0 for k in rep.kernels)
    assert {k.stream for k in rep.kernels} <= set(range(len(rep.kernels)))
    assert _rt(sess, S.OP_PROFILE_STOP).session_runtime_reply.kernels == []  # stopped
    profiling.KERNELS_MAX = 2
    _rt(sess, S.OP_PROFILE_START)
    for _ in range(3):
        a = torch.relu(a @ a)
    rep = _rt(sess, S.OP_PROFILE_STOP).session_runtime_reply
    assert len(rep.kernels) == 2 and rep.kernels_dropped > 0
