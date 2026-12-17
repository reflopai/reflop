# SPDX-License-Identifier: Apache-2.0
"""The worker allocator's settings a Guest may change under reflop run (ADR-167).

A Guest may lower its worker's memory fraction and turn the caching
allocator off, as a native CUDA process can for itself. The worker's own
decisions about free memory (CUDA graphs, checkpoints, dataset copies) and
its graph captures follow them here.
"""

from __future__ import annotations

import torch


def caching_enabled() -> bool:
    """Whether the CUDA caching allocator caches. With caching off, a CUDA
    graph capture fails (each allocation calls cudaMalloc), so the worker
    records none meanwhile."""
    return bool(torch._C._cuda_cudaCachingAllocator_is_enabled())


def free_bytes(device: torch.device, *, reclaim: bool = False) -> int:
    """Device memory a new reservation can get: free on the device, but no
    more than the memory fraction leaves above what the allocator reserves.
    With reclaim, for a caller that empties the cache before allocating, the
    fraction counts only what is allocated: the unused cache goes first."""
    free, total = torch.cuda.mem_get_info(device)
    fraction = torch.cuda.get_per_process_memory_fraction(device.index or 0)
    if fraction < 1.0:
        held = torch.cuda.memory_allocated(device) if reclaim else torch.cuda.memory_reserved(device)
        free = min(free, max(0, int(total * fraction) - held))
    return free
