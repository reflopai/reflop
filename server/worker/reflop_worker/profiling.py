# SPDX-License-Identifier: Apache-2.0
"""The session worker's kernels for the Guest's profiler (ADR-173).

Under reflop run, torch.profiler.profile with CUDA activity records the
Guest's own CPU activity on the Guest, and the kernels of the session's
worker here: PyTorch's profiler with CUDA activity only, between
OP_PROFILE_START and OP_PROFILE_STOP. One worker serves one session, so the
kernels are the session's own (and the worker's own work for it). Only
their names, start times relative to the start, durations and numbered
streams go back: no stacks, addresses or Owner paths.
"""

from __future__ import annotations

import time

import torch

from ._pb import compute_pb2 as cpb
from .errors import ReflopError

KERNELS_MAX = 200_000  # kernels one stop returns (about 100 bytes each)
NAME_MAX = 1024


class Profiling:
    """A CUDA worker's profiler, while the Guest profiles."""

    def __init__(self, device: torch.device, frame_bytes: int) -> None:
        self.device = device
        self.prof = None
        self.budget = max(0, frame_bytes - (64 << 10))  # one reply, as a memory snapshot

    def start(self, r: cpb.SessionRuntimeReply) -> None:
        if self.prof is not None:
            raise ReflopError(cpb.ERROR_BINDING, "the session's profiler is already recording")
        if self.device.type != "cuda":
            return  # a CPU device records no kernels: the Guest's CPU activity is all there is
        t0 = time.perf_counter_ns()
        torch.cuda.synchronize(self.device)  # earlier work stays out of the record
        prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
        prof.__enter__()
        self.prof = prof
        # The Guest places the start on its clock: how long it took here.
        r.profile_wait_ns = time.perf_counter_ns() - t0

    def stop(self, r: cpb.SessionRuntimeReply) -> None:
        prof, self.prof = self.prof, None
        if prof is None:
            return
        torch.cuda.synchronize(self.device)  # the work sent before the stop finishes inside the record
        prof.__exit__(None, None, None)
        streams: dict = {}
        n = size = 0
        for e in prof.events():
            if e.device_type != torch.autograd.DeviceType.CUDA:
                continue
            name = e.name.encode()[:NAME_MAX].decode(errors="ignore")  # NAME_MAX bytes of UTF-8
            cost = len(name.encode()) + 40  # the record's other fields and framing, at most
            if n >= KERNELS_MAX or size + cost > self.budget:
                r.kernels_dropped += 1
                continue
            n += 1
            size += cost
            k = r.kernels.add()
            k.name = name
            k.start_ns = max(0, int(e.time_range.start * 1000))
            k.duration_ns = max(0, int((e.time_range.end - e.time_range.start) * 1000))
            sid = e.device_resource_id
            k.stream = streams.setdefault(sid, len(streams))
