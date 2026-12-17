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


def test_device_info_reports_static_cuda_properties_without_identifiers():
    """torch.cuda.get_device_properties under reflop run reads these fields
    (ADR-156). The worker reports static hardware properties only: no UUID,
    PCI ids or live telemetry, and none at all for a CPU."""
    from reflop_worker._pb import graph_pb2 as gpb
    from reflop_worker.core import device_info

    fields = {f.name for f in device_info(torch.device("cpu"), gpb.Device(kind=gpb.DEVICE_CPU)).DESCRIPTOR.fields}
    assert not fields & {"uuid", "pci_bus_id", "pci_device_id", "pci_domain_id"}
    cpu = device_info(torch.device("cpu"), gpb.Device(kind=gpb.DEVICE_CPU))
    assert not cpu.HasField("multi_processor_count") and not cpu.HasField("is_integrated")
    if not torch.cuda.is_available():
        return
    info = device_info(torch.device("cuda", 0), gpb.Device(kind=gpb.DEVICE_CUDA))
    p = torch.cuda.get_device_properties(0)
    assert (info.multi_processor_count, info.warp_size, info.l2_cache_size, info.clock_rate_khz) == (
        p.multi_processor_count, p.warp_size, p.L2_cache_size, p.clock_rate)
    assert (info.shared_memory_per_block_optin, info.memory_bus_width) == (
        p.shared_memory_per_block_optin, p.memory_bus_width)
    assert info.HasField("is_integrated") and info.is_integrated == bool(p.is_integrated)


def test_device_info_reports_the_cuda_build_without_paths():
    """The CUDA build probes under reflop run read cuda_build (ADR-157):
    versions and target architectures only, and none for a CPU."""
    from reflop_worker._pb import graph_pb2 as gpb
    from reflop_worker.core import device_info

    assert not device_info(torch.device("cpu"), gpb.Device(kind=gpb.DEVICE_CPU)).HasField("cuda_build")
    if not torch.cuda.is_available():
        return
    build = device_info(torch.device("cuda", 0), gpb.Device(kind=gpb.DEVICE_CUDA)).cuda_build
    assert build.compiled_cuda_version == torch._C._cuda_getCompiledVersion()
    assert build.arch_flags.split() == torch.cuda.get_arch_list()
    cudnn = torch.backends.cudnn.version()
    assert (build.cudnn_version if build.HasField("cudnn_version") else None) == cudnn
    assert build.flash_attention == torch.backends.cuda.is_flash_attention_available()
    if hasattr(torch._C, "_nccl_version"):
        assert build.nccl_version == torch._C._nccl_version()
    else:
        assert not build.HasField("nccl_version")
    assert "/" not in build.arch_flags and "/" not in build.nccl_version_suffix


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_capabilities_report_the_fused_attention_reflop_sdpa_runs():
    """can_use_*_attention reads the worker's probe from the capabilities
    (ADR-172): strings, which older clients ignore."""
    from reflop_worker import core, natives

    caps = set(core.detect_capabilities(torch.device("cuda", 0), None))
    fused = natives.CUDA_FUSED
    assert ("sdpa_flash" in caps) == bool(fused.get("flash"))
    assert {c for c in caps if c.startswith("sdpa_efficient_")} == {
        "sdpa_efficient_" + str(dt).removeprefix("torch.") for dt in fused.get("efficient", ())}
    assert "sdpa_flash" not in core.detect_capabilities(torch.device("cuda", 0), set())  # fused_attention off
