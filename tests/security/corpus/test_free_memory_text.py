# SPDX-License-Identifier: Apache-2.0
"""How much of the whole GPU is free says what its other users do: a message
holds the figure only for a Guest with gpu-info (ADR-167, ADR-196)."""

import os
import types

import pytest
import torch
from reflop.connection import default_limits
from reflop_worker import checkpoint
from reflop_worker._pb import capabilities_pb2 as kpb
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb
from reflop_worker._pb import worker_pb2 as wpb
from reflop_worker.core import Session
from reflop_worker.errors import ReflopError

FREE = 123  # MiB
H = b"\x01" * 16


@pytest.fixture(params=[False, True], ids=["without gpu-info", "gpu-info"])
def session(request, monkeypatch):
    init = wpb.WorkerInit(seed=0, owner_allowed=["gpu-info"] if request.param else [])
    init.device.kind = gpb.DEVICE_CPU
    init.limits.CopyFrom(default_limits(kpb))
    s = Session(init)
    monkeypatch.setattr(checkpoint, "free_device_bytes", lambda _d: FREE << 20)
    return s


def _figure(s, text):
    assert (f"{FREE} MiB" in text) == ("gpu-info" in s.owner_allowed), text


def test_a_skipped_checkpoint(session):
    session.device = torch.device("cuda")
    big = types.SimpleNamespace(numel=lambda: 512 << 20, element_size=lambda: 1, device=torch.device("cuda"))
    text = session.writer.copy_room([("k", big)])
    assert "background copy of 512 MiB" in text
    _figure(session, text)
    # The Owner changes the allowance while the session runs.
    session.owner_allowed = frozenset({"gpu-info"}) - session.owner_allowed
    _figure(session, session.writer.copy_room([("k", big)]))


def test_a_restore_that_does_not_fit(session, tmp_path):
    session.handles.put_new(H, torch.ones(200 << 20, dtype=torch.uint8))
    p, out = tmp_path / "s", []
    fd = os.open(p, os.O_WRONLY | os.O_CREAT, 0o600)
    session.snapshot_write(wpb.SnapshotWrite(request_id=3, handles=[H], keys=["k"]), fd,
                           lambda rid, _n, _stall=False: session.writer.on_go(wpb.SnapshotGo(request_id=rid, proceed=True)),
                           out.append)
    session.writer.thread.join()
    assert out[0].WhichOneof("body") != "error", out
    session.device = torch.device("cuda")
    with open(p, "rb") as f, pytest.raises(ReflopError, match="restoring needs 200 MiB") as e:
        session._snapshot_read(wpb.SnapshotRead(request_id=4, handles=[b"\x02" * 16], keys=["k"]), os.dup(f.fileno()))
    assert e.value.code == cpb.ERROR_OUT_OF_MEMORY
    _figure(session, str(e.value))
