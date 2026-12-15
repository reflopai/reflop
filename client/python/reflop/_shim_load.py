# SPDX-License-Identifier: Apache-2.0
"""CUDA checkpoint placement and DataLoader pinning under reflop run (ADR-156).

torch.load deserializes on the Guest as always. Storages bound for CUDA stay
in Guest memory until the load returns; each is then uploaded once, and
tensors that shared it come back as views of the uploaded storage, so tied
weights stay tied. A checkpoint whose CUDA tensors cannot all be placed that
way raises before anything is uploaded.

A CUDA-less Guest cannot pin pages for the Owner's GPU. Inside a DataLoader's
pinning step, Tensor.pin_memory() returns the batch tensor unchanged, so the
loader yields the same data in pageable memory and custom pin hooks still run.
"""

from __future__ import annotations

import gc
import threading
from collections.abc import Callable
from functools import wraps

import torch
from torch.serialization import default_restore_location

from .errors import ReflopError

_pinning = threading.local()
_UNPLACEABLE = (
    'torch.load cannot place every CUDA tensor of this checkpoint on reFLOP: {why}. '
    'Load it with map_location="cpu" and move the tensors to the reFLOP device.'
)


def _destination(map_location, location: str):
    """Where PyTorch would restore a storage saved at location."""
    if map_location is None:
        return location
    if isinstance(map_location, dict):
        return map_location.get(location, location)
    return map_location


class _Placement:
    def __init__(self, ordinal: Callable, target: Callable, is_cuda: Callable):
        self.ordinal, self.target, self.is_cuda = ordinal, target, is_cuda
        self.storages: dict[int, torch.UntypedStorage] = {}

    def restore(self, map_location):
        def restore_location(storage, location):
            dest = _destination(map_location, location)
            if self.is_cuda(dest):
                self.ordinal(dest)
                # Keep the storage alive so its address stays a unique key.
                self.storages[storage._cdata] = storage
                return storage
            return default_restore_location(storage, str(dest) if isinstance(dest, torch.device) else dest)

        return restore_location

    def place(self, obj):
        if not self.storages:
            return obj
        groups: dict[int, list[torch.Tensor]] = {}
        self._collect(obj, groups, set())
        if self._unreached(groups):
            gc.collect()  # garbage from unpickling can still hold a tensor
            if self._unreached(groups):
                raise ReflopError(_UNPLACEABLE.format(
                    why="some are sparse, quantized or held inside objects other than dicts, lists and tuples"))
        for tensors in groups.values():
            if len({t.dtype for t in tensors}) > 1:
                raise ReflopError(_UNPLACEABLE.format(why="tensors of different dtypes share one storage"))
            if len(tensors) > 1 and any(t.is_conj() or t.is_neg() for t in tensors):
                raise ReflopError(_UNPLACEABLE.format(
                    why="a view with the conjugate or negative bit shares storage with other tensors"))
        target = self.target()
        placed: dict[int, torch.Tensor] = {}
        for tensors in groups.values():
            if len(tensors) == 1:
                t = tensors[0]
                placed[id(t)] = self._like(t, t.detach().to(target))
                continue
            first = tensors[0]
            base = torch.empty(0, dtype=first.dtype, device="cpu").set_(first.untyped_storage()).to(target)
            for t in tensors:
                view = base.as_strided(t.size(), t.stride(), t.storage_offset())
                placed[id(t)] = self._like(t, view)
        return self._replace(obj, placed, {})

    def _unreached(self, groups) -> bool:
        """Whether a CUDA-bound storage has a tensor that place() cannot replace.

        Each storage is referenced once by self.storages and once by every
        tensor on it; a tensor _collect did not reach would stay on the CPU.
        """
        return any(torch._C._storage_Use_Count(key) != 1 + len(groups.get(key, ()))
                   for key in self.storages)

    @staticmethod
    def _like(t: torch.Tensor, remote: torch.Tensor) -> torch.Tensor:
        if isinstance(t, torch.nn.Parameter):
            return torch.nn.Parameter(remote, requires_grad=t.requires_grad)
        return remote.requires_grad_() if t.requires_grad else remote

    def _collect(self, x, groups, seen):
        if id(x) in seen:
            return
        seen.add(id(x))
        if isinstance(x, torch.Tensor):
            if (type(x) in (torch.Tensor, torch.nn.Parameter) and x.device.type == "cpu"
                    and x.layout == torch.strided):
                key = x.untyped_storage()._cdata
                if key in self.storages:
                    groups.setdefault(key, []).append(x)
        elif isinstance(x, dict):
            for v in x.values():
                self._collect(v, groups, seen)
        elif isinstance(x, (list, tuple)):
            for v in x:
                self._collect(v, groups, seen)

    def _replace(self, x, placed, memo):
        if id(x) in memo:
            return memo[id(x)]
        if isinstance(x, torch.Tensor):
            out = placed.get(id(x), x)
        elif isinstance(x, dict):
            # The load just built this dict: update it in place to keep its
            # type and attributes (a state dict's _metadata).
            memo[id(x)] = x
            for k, v in x.items():
                x[k] = self._replace(v, placed, memo)
            return x
        elif isinstance(x, list):
            memo[id(x)] = x
            for i, v in enumerate(x):
                x[i] = self._replace(v, placed, memo)
            return x
        elif isinstance(x, tuple):
            items = [self._replace(v, placed, memo) for v in x]
            out = type(x)(*items) if hasattr(x, "_fields") else type(x)(items)
        else:
            out = x
        memo[id(x)] = out
        return out


def install(ordinal: Callable, target: Callable, is_cuda: Callable) -> None:
    from torch.utils.data._utils import pin_memory as pin_module

    load = torch.load

    @wraps(load)
    def load_checkpoint(f, map_location=None, *args, **kwargs):
        if callable(map_location):
            return load(f, map_location, *args, **kwargs)
        if not isinstance(map_location, dict) and is_cuda(map_location):
            ordinal(map_location)  # reject cuda:1 before reading the file
        placement = _Placement(ordinal, target, is_cuda)
        return placement.place(load(f, placement.restore(map_location), *args, **kwargs))

    torch.load = torch.serialization.load = load_checkpoint

    pin_batch = pin_module.pin_memory

    @wraps(pin_batch)
    def pin_loader_batch(data, device=None):
        previous = getattr(_pinning, "active", False)
        _pinning.active = True
        try:
            return pin_batch(data, device)
        finally:
            _pinning.active = previous

    # Both the single-process iterator and the pinning thread look this up
    # in the module at call time.
    pin_module.pin_memory = pin_loader_batch

    tensor_pin = torch.Tensor.pin_memory

    @wraps(tensor_pin)
    def pin_memory(self, device=None):
        if self.device.type == "cpu" and getattr(_pinning, "active", False):
            # Older PyTorch passes the loader's pin_memory_device here.
            if device is None or device == "":
                return self
            if is_cuda(device):
                ordinal(device)
                return self
        return tensor_pin(self, device)

    torch.Tensor.pin_memory = pin_memory
