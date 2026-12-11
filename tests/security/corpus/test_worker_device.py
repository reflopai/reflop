# SPDX-License-Identifier: Apache-2.0
"""A worker for an Owner's second card (GH#234).

reflopd shows each worker only its own card (CUDA_VISIBLE_DEVICES is that
card's UUID), and CUDA numbers that card 0. The worker was told the card's
index on the Owner's machine and opened cuda:<index>, so on an Owner with two
GPUs the worker for card 1 failed with "invalid device ordinal" and reflopd
did not start. The worker now opens the one card it sees and keeps the index
for what the Guest names.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch


def test_a_worker_opens_ordinal_0_whatever_the_index():
    from reflop_worker._pb import graph_pb2 as gpb
    from reflop_worker.core import sandboxed_device

    assert sandboxed_device(gpb.Device(kind=gpb.DEVICE_CUDA, index=3)) == torch.device("cuda", 0)
    assert sandboxed_device(gpb.Device(kind=gpb.DEVICE_CPU)) == torch.device("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_worker_for_the_second_card_opens_the_card_it_sees():
    from reflop.connection import default_limits
    from reflop_worker._pb import capabilities_pb2 as kpb
    from reflop_worker._pb import graph_pb2 as gpb
    from reflop_worker._pb import worker_pb2 as wpb
    from reflop_worker.wire import Channel

    ctrl, ctrl_w = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    fdp, fdp_w = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    a, b = ctrl_w.fileno(), fdp_w.fileno()
    launch = ("import os, runpy, sys; os.dup2(int(sys.argv[1]), 3); os.dup2(int(sys.argv[2]), 4); "
              "runpy.run_module('reflop_worker', run_name='__main__')")
    root = Path(__file__).resolve().parents[3]
    # One visible card, as reflopd sets it up for a worker.
    visible = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
    env = dict(os.environ, PYTHONPATH=str(root / "server/worker"), CUDA_VISIBLE_DEVICES=visible)
    p = subprocess.Popen([sys.executable, "-c", launch, str(a), str(b)], env=env, pass_fds=(a, b),
                         stderr=subprocess.PIPE)
    ctrl_w.close()
    fdp_w.close()
    ch = Channel(ctrl, 64 << 20)
    ctrl.settimeout(180)
    try:
        init = wpb.WorkerInit(seed=0)
        init.device.kind = gpb.DEVICE_CUDA
        init.device.index = 1
        init.limits.CopyFrom(default_limits(kpb))
        ch.send(wpb.WorkerEnvelope(init=init))
        got = ch.recv()
        assert got.WhichOneof("body") == "ready", got
        dev = got.ready.devices[0]
        assert (dev.device.kind, dev.device.index) == (gpb.DEVICE_CUDA, 1)
        assert dev.name == torch.cuda.get_device_properties(0).name
    finally:
        p.kill()
        p.communicate(timeout=30)
        ctrl.close()
        fdp.close()
