# SPDX-License-Identifier: Apache-2.0
"""DataParallel and the parallel data movement helpers for reflop run's
single logical CUDA device (ADR-153, ADR-157)."""

from __future__ import annotations

import torch

from .device import BACKEND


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
    _install_comm(ordinal, target)


def _install_comm(ordinal, target) -> None:
    """torch.nn.parallel.comm (and torch.cuda.comm) call these bindings. On one
    device they keep PyTorch's results: a broadcast to the tensor's own device
    returns the tensor, scatter chunks are views of it, gather makes a new
    tensor. A CPU source is copied to the device. Any other device ordinal
    raises the shim's ordinal error."""
    from torch.nn.parallel import _functions, comm

    def place(t):
        return t if t.device.type == BACKEND else t.to(target())

    def check(devices):
        for d in devices:
            ordinal(d, optional=False)

    def broadcast(tensor, devices):
        check(devices)
        return [place(tensor) for _ in devices]

    def broadcast_out(tensor, out):
        for o in out:
            o.copy_(tensor)
        return list(out)

    def broadcast_coalesced(tensors, devices, buffer_size=10485760):
        check(devices)
        return [[place(t) for t in tensors] for _ in devices]

    def scatter(tensor, devices, chunk_sizes=None, dim=0, streams=None):
        check(devices)
        if chunk_sizes is None:
            chunks = tensor.chunk(len(devices), dim)
        else:
            chunk_sizes = list(chunk_sizes)
            if len(chunk_sizes) != len(devices):
                raise RuntimeError(f"Expected devices and chunk_sizes to be of same length, but got "
                                   f"len(devices) = {len(devices)} and len(chunk_sizes) = {len(chunk_sizes)}")
            chunks = tensor.split_with_sizes(chunk_sizes, dim)
        return [place(c) for c in chunks]

    def scatter_out(tensor, out, dim=0, streams=None):
        chunks = tensor.split_with_sizes([o.size(dim) for o in out], dim)
        for o, c in zip(out, chunks, strict=True):
            o.copy_(c, non_blocking=True)
        return list(out)

    def gather(tensors, dim=0, destination=None):
        if destination is None:
            destination = 0
        if destination != -1:
            ordinal(destination, optional=False)
        result = torch.cat([place(t) for t in tensors], dim)
        return result.cpu() if destination == -1 else result

    def gather_out(tensors, out, dim=0):
        out.copy_(torch.cat([place(t) for t in tensors], dim))
        return out

    for name, fn in (("_broadcast", broadcast), ("_broadcast_out", broadcast_out),
                     ("_broadcast_coalesced", broadcast_coalesced), ("_scatter", scatter),
                     ("_scatter_out", scatter_out), ("_gather", gather), ("_gather_out", gather_out)):
        fn.__name__ = fn.__qualname__ = name
        setattr(torch._C, name, fn)

    # PyTorch's Scatter copies a CPU input on background accelerator streams.
    # The reflop device has none: copy on the session's order instead.
    def scatter_forward(ctx, target_gpus, chunk_sizes, dim, input):
        from torch._utils import _get_device_index

        target_gpus = [_get_device_index(x, True) for x in target_gpus]
        ctx.dim = dim
        ctx.input_device = input.get_device() if input.device.type != "cpu" else -1
        outputs = comm.scatter(input, target_gpus, chunk_sizes, ctx.dim)
        if input.is_complex():
            outputs = tuple(torch.view_as_complex(o) for o in outputs)
        return outputs

    _functions.Scatter.forward = staticmethod(scatter_forward)
