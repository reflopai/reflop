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
import os
import sys
import threading
from collections import Counter
from collections.abc import Callable
from functools import wraps

import torch
from torch.overrides import TorchFunctionMode
from torch.serialization import default_restore_location

from .device import BACKEND
from .errors import ReflopError

_pinning = threading.local()
_UNPLACEABLE = (
    'torch.load cannot place every CUDA tensor of this checkpoint on reFLOP: {why}. '
    'Load it with map_location="cpu" and move the tensors to the reFLOP device.'
)


# PyTorch rebuilds every serialized tensor from one of these factories, then
# sets its storage.
_REBUILD_FACTORIES = (torch.empty, torch._empty_affine_quantized, torch._empty_per_channel_affine_quantized)


class _Rebuilds(TorchFunctionMode):
    """Records the tensors torch.load rebuilds, on this thread only."""

    def __init__(self):
        super().__init__()
        self.tensors: list[torch.Tensor] = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func in _REBUILD_FACTORIES:
            self.tensors.append(out)
        return out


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
        self.rebuilds = _Rebuilds()

    def restore(self, map_location):
        def restore_location(storage, location):
            dest = _destination(map_location, location)
            if self.is_cuda(dest):
                self.ordinal(dest)
                # Keep the storage alive so its address stays a unique key.
                self.storages[storage._cdata] = storage
                return storage
            return default_restore_location(storage, str(dest) if isinstance(dest, torch.device) else dest)

        # torch.load hands map_location to torch.jit.load for TorchScript
        # archives; install() gives it back the caller's value.
        restore_location._reflop_map_location = map_location
        return restore_location

    def place(self, obj):
        if not self.storages:
            return obj
        groups: dict[int, list[torch.Tensor]] = {}
        held: Counter[int] = Counter()
        self._collect(obj, groups, set(), held)
        if self._unreached(groups) or self._escaped(groups, held, obj):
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
            if len(tensors) == 1 and (tensors[0].is_conj() or tensors[0].is_neg()):
                t = tensors[0]
                placed[id(t)] = self._like(t, t.detach().to(target))
                continue
            # Upload the storage, not the tensor: an expanded (stride 0) view
            # would otherwise copy its full logical size.
            first = tensors[0]
            base = torch.empty(0, dtype=first.dtype, device="cpu").set_(first.untyped_storage()).to(target)
            for t in tensors:
                view = base.as_strided(t.size(), t.stride(), t.storage_offset())
                placed[id(t)] = self._like(t, view)
        return self._replace(obj, placed, {})

    def _unreached(self, groups) -> bool:
        """Whether a CUDA-bound storage has a tensor that place() cannot replace.

        Every tensor the load rebuilt on such a storage must be one that
        _collect reached; any other would stay on the CPU.
        """
        rebuilt: Counter[int] = Counter()
        for t in {id(t): t for t in self.rebuilds.tensors}.values():
            try:
                rebuilt[t.untyped_storage()._cdata] += 1
            except (RuntimeError, NotImplementedError):
                continue  # no plain storage; its storage has no collected tensor
        return any(key not in groups or rebuilt[key] != len(groups[key]) for key in self.storages)

    def _escaped(self, groups, held, root) -> bool:
        """Whether an object place() does not walk also holds a collected tensor.

        place() replaces references only in the dicts, lists and tuples it
        walked; another holder would keep the CPU tensor. Each tensor's
        reference count must match the holders this module knows: the walked
        containers, the rebuild record and its group list. The root is held
        by the callers' frames, and nothing else can hold it but code that
        ran during the load.
        """
        rebuilt = Counter(id(t) for t in self.rebuilds.tensors)
        tensors = tuple(t for ts in groups.values() for t in ts if t is not root)
        for _ in range(2):
            # A fresh object read in the same loop gives the count the loop
            # itself adds, on every interpreter version.
            counts = [sys.getrefcount(x) for x in (object(), *tensors)]
            if all(c - counts[0] == held[id(t)] + rebuilt[id(t)] + 2
                   for t, c in zip(tensors, counts[1:], strict=True)):
                return False
            gc.collect()  # garbage from unpickling can still hold a tensor
        return True

    @staticmethod
    def _like(t: torch.Tensor, remote: torch.Tensor) -> torch.Tensor:
        if isinstance(t, torch.nn.Parameter):
            out = torch.nn.Parameter(remote, requires_grad=t.requires_grad)
        else:
            out = remote.requires_grad_() if t.requires_grad else remote
        # torch.load restores Python attributes set on a saved tensor.
        out.__dict__.update(t.__dict__)
        return out

    def _collect(self, x, groups, seen, held):
        if id(x) in seen:
            return
        seen.add(id(x))
        if isinstance(x, torch.Tensor):
            if (type(x) in (torch.Tensor, torch.nn.Parameter) and x.device.type == "cpu"
                    and x.layout == torch.strided and not x.is_quantized):
                key = x.untyped_storage()._cdata
                if key in self.storages:
                    groups.setdefault(key, []).append(x)
        elif isinstance(x, (dict, list, tuple)):
            for v in x.values() if isinstance(x, dict) else x:
                held[id(v)] += 1
                self._collect(v, groups, seen, held)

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
        # A dict can leave a saved CUDA location unmapped, so it is staged
        # like None.
        staged = map_location is None or isinstance(map_location, dict)
        if not staged:
            if not is_cuda(map_location):
                return load(f, map_location, *args, **kwargs)  # callables too
            ordinal(map_location)  # reject cuda:1 before reading the file
        start = f.tell() if staged and hasattr(f, "seek") else None
        placement = _Placement(ordinal, target, is_cuda)
        try:
            with placement.rebuilds:
                loaded = load(f, placement.restore(map_location), *args, **kwargs)
        except RuntimeError as exc:
            # Wrapper-subclass and NumPy-backed device tensors refuse a
            # callable map_location. Without one, load as PyTorch would.
            if not staged or "Callable map_location" not in str(exc):
                raise
            if start is not None:
                f.seek(start)
            elif not isinstance(f, (str, os.PathLike)):
                raise
            return load(f, map_location, *args, **kwargs)
        return placement.place(loaded)

    torch.load = torch.serialization.load = load_checkpoint

    # PyTorch 2.16 removed torch.jit.load (GH#343).
    jit_load = getattr(torch.jit, "load", None)
    if jit_load is not None:
        @wraps(jit_load)
        def load_script(f, map_location=None, *args, **kwargs):
            if hasattr(map_location, "_reflop_map_location"):
                map_location = map_location._reflop_map_location
            return jit_load(f, map_location, *args, **kwargs)

        torch.jit.load = load_script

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
            # PyTorch 2.10 pins for the current accelerator, which is reflop
            # under the shim (GH#337).
            if device == BACKEND:
                return self
        return tensor_pin(self, device)

    torch.Tensor.pin_memory = pin_memory
