# SPDX-License-Identifier: Apache-2.0
"""The DataParallel fast path for reflop run's single logical CUDA device."""

from __future__ import annotations

import torch


def _move_chunk(obj, device, dim):
    if isinstance(obj, torch.Tensor):
        return obj.chunk(1, dim=dim)[0].to(device)
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return type(obj)(*(_move_chunk(v, device, dim) for v in obj))
    if isinstance(obj, (tuple, list)) and obj:
        return type(obj)(_move_chunk(v, device, dim) for v in obj)
    if isinstance(obj, dict) and obj:
        return type(obj)((k, _move_chunk(v, device, dim)) for k, v in obj.items())
    return obj


def install(ordinal, target) -> None:
    from .errors import ReflopError

    parallel = torch.nn.DataParallel

    def __init__(self, module, device_ids=None, output_device=None, dim=0):
        torch.nn.Module.__init__(self)
        self.module = module
        self.dim = dim
        if device_ids is not None and len(device_ids) != 1:
            raise ReflopError("torch.nn.DataParallel under reFLOP requires a single device, cuda:0")
        self.device_ids = [0 if device_ids is None else ordinal(device_ids[0])]
        self.output_device = ordinal(output_device)
        self.src_device_obj = target()
        self.module.to(self.src_device_obj)

    def scatter(self, inputs, kwargs, device_ids):
        return (_move_chunk(inputs, self.src_device_obj, self.dim),), (
            _move_chunk(kwargs, self.src_device_obj, self.dim),
        )

    # Reuse PyTorch's forward, including its parameter checks, profiler scope,
    # forward hooks, and one-device path. No replicas or CUDA streams are needed.
    parallel.__init__ = __init__
    parallel.scatter = scatter
