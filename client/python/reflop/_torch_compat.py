# SPDX-License-Identifier: Apache-2.0
"""Generic PyTorch APIs that a Python backend cannot serve by itself.

Once reflop is PyTorch's current accelerator (no CUDA or MPS device on the
Guest), libraries call `torch.accelerator` on it: accelerate's
`free_memory()` (which `Trainer.train()` runs) calls `empty_cache()`, and
other code calls `synchronize()`. Those reach C++ allocator and stream
hooks that a Python backend cannot register, and fail with an internal
assert. `torch.Generator(device=<reflop device>)` fails the same way: in
PyTorch 2.15 only C++ can give a backend its generators, so torch.Generator
makes a generator of the session's worker instead (_generators, ADR-171).

install() wraps these functions. Each wrapper acts only when reflop is the
device addressed and otherwise calls PyTorch's own function.

install() also adds RemoteTensor to PyTorch's lists of tensor types that
take the foreach path (GH#109, ADR-118). Optimizers with foreach=None and
clip_grad_norm_/clip_grad_value_ check `type(p)` against those lists, and a
reflop parameter is a RemoteTensor, so they ran one op per parameter where
native CUDA runs one op for all of them. PyTorch adds its own DTensor to the
same two lists the same way.
"""

from __future__ import annotations

import torch

from .device import BACKEND, _BackendModule
from .errors import ReflopError

_installed = False
_cuda_target = None  # reflop run: the logical CUDA device's session (enable_cuda_generators)


class DeviceGeneratorError(ReflopError, NotImplementedError):
    """torch.Generator(device=<reflop device>) for a device that is not open."""


def _reflop_is_current() -> bool:
    acc = torch.accelerator.current_accelerator(check_available=False)
    return acc is not None and acc.type == BACKEND


def _no_op(name):
    orig = getattr(torch.accelerator, name)

    def wrapper(*args, **kwargs):
        if _reflop_is_current():
            return None
        return orig(*args, **kwargs)

    return _like(wrapper, orig)


def _synchronize():
    orig = torch.accelerator.synchronize

    def synchronize(device_index=None, /):
        if _reflop_is_current():
            _BackendModule.synchronize()
            return None
        return orig(device_index)

    return _like(synchronize, orig)


def _no_stats(name):
    orig = getattr(torch.accelerator, name)

    def wrapper(*args, **kwargs):
        if _reflop_is_current():
            raise ReflopError(
                f"torch.accelerator.{name}() is not available on the reflop device: its memory lives on the "
                "Owner's server, and reFLOP reports no allocator statistics. reflop.usage() gives your peak "
                "server memory.")
        return orig(*args, **kwargs)

    return _like(wrapper, orig)


def _like(wrapper, orig):
    wrapper.__name__, wrapper.__qualname__ = orig.__name__, orig.__qualname__
    wrapper.__doc__, wrapper.__module__ = orig.__doc__, orig.__module__
    wrapper.__wrapped__ = orig
    return wrapper


NO_OPS = ("empty_cache", "reset_peak_memory_stats", "reset_accumulated_memory_stats")
NO_STATS = ("memory_allocated", "max_memory_allocated", "memory_reserved", "max_memory_reserved",
            "memory_stats", "get_memory_info")


def _install_accelerator() -> None:
    memory = getattr(torch.accelerator, "memory", None)
    wrapped = {name: _no_op(name) for name in NO_OPS if hasattr(torch.accelerator, name)}
    wrapped.update({name: _no_stats(name) for name in NO_STATS if hasattr(torch.accelerator, name)})
    wrapped["synchronize"] = _synchronize()
    for name, fn in wrapped.items():
        setattr(torch.accelerator, name, fn)
        if memory is not None and hasattr(memory, name):
            setattr(memory, name, fn)
    _install_rng_state()


def _install_rng_state() -> None:
    """torch.accelerator.random.get_rng_state for the reflop device: the
    state of its session worker's generator (ADR-158)."""
    rnd = getattr(torch.accelerator, "random", None)
    orig = getattr(rnd, "get_rng_state", None)
    if orig is None:
        return  # earlier PyTorch

    def get_rng_state(device=None, /):
        named = torch.device(device) if isinstance(device, (str, torch.device)) else None
        if not _reflop_is_current() or (named is not None and named.type != BACKEND):
            return orig(device)  # another device: PyTorch answers
        from torch.accelerator._utils import _get_device_index

        from . import _session_state as state
        from . import session

        index = _get_device_index(device, optional=True)
        try:
            sess = session.of_device(index)
        except ValueError:
            raise ReflopError(f"reflop:{index} is not open: reflop.device() opens it") from None
        return state.get_rng_state(sess, "torch.accelerator.random.get_rng_state")

    # get_rng_state_all calls it through the module.
    rnd.get_rng_state = _like(get_rng_state, orig)


def _install_grouping() -> None:
    """clip_grad_norm_, GradScaler and the optimizers' foreach paths group
    tensors by device in C++, which calls every session reflop:0, and then
    send values to the group's device. Name each tensor's own session instead
    (ADR-197)."""
    orig = getattr(torch._C, "_group_tensors_by_device_and_dtype", None)
    if orig is None:
        return
    from . import session

    def group(tensorlistlist, with_indices=False):
        groups = orig(tensorlistlist, with_indices)
        if session._sessions.keys() <= {0}:
            return groups
        return _by_session(groups)

    torch._C._group_tensors_by_device_and_dtype = _like(group, orig)


def _by_session(groups: dict) -> dict:
    from .tensor import RemoteTensor

    out: dict = {}
    for (device, dtype), (lists, indices) in groups.items():
        if device.type != BACKEND:
            out[device, dtype] = lists, indices
            continue
        for i in range(max(map(len, lists), default=0)):
            # A list may be empty: an optimizer's state that is not in use.
            row = [ts[i] if ts else None for ts in lists]
            # The group's device is that of a row's first tensor, as in C++.
            first = next((t for t in row if isinstance(t, RemoteTensor)), None)
            key = (device if first is None else first.device), dtype
            mine, at = out.setdefault(key, ([[] for _ in lists], []))
            for column, ts in zip(mine, lists):
                if ts:
                    column.append(ts[i])
            if indices:
                at.append(indices[i])
    return out


class _GeneratorMeta(type(torch._C.Generator)):
    # Generators PyTorch makes itself (torch.default_generator, CUDA's) are
    # torch._C.Generator instances: they stay instances of torch.Generator.
    def __instancecheck__(cls, obj):
        return isinstance(obj, torch._C.Generator)

    def __subclasscheck__(cls, sub):
        return issubclass(sub, torch._C.Generator)


def _install_generator() -> None:
    base = torch._C.Generator

    class Generator(base, metaclass=_GeneratorMeta):
        def __new__(cls, device=None):
            dev = torch.device("cpu") if device is None else torch.device(device)
            from . import _generators

            if dev.type == "cuda" and _cuda_target is not None:
                # A generator of the logical CUDA device's session worker (ADR-171).
                if dev.index not in (None, 0):
                    raise ReflopError(f"reFLOP exposes only cuda:0, got CUDA device index {dev.index}")
                return _generators.make(_cuda_target(), torch.device("cuda", 0), "torch.Generator(device='cuda')")
            if dev.type == BACKEND:
                from . import session

                try:
                    sess = session.of_device(dev)
                except ValueError:
                    raise DeviceGeneratorError(f"{dev} is not open: reflop.device() opens it") from None
                return _generators.make(sess, torch.device(BACKEND, dev.index or 0),
                                        "torch.Generator(device=<reflop device>)")
            return base(device=dev)

    Generator.__module__, Generator.__qualname__, Generator.__name__ = "torch", "Generator", "Generator"
    Generator.__doc__ = base.__doc__
    torch.Generator = Generator


def enable_cuda_generators(target_session) -> None:
    """Under reflop run, torch.Generator(device="cuda") makes a generator of
    the session target_session() opens (ADR-171)."""
    global _cuda_target
    _cuda_target = target_session


def _install_foreach() -> None:
    """Let foreach=None pick the foreach path for reflop tensors, as it does
    for CUDA tensors. A list missing in some PyTorch version is skipped: the
    optimizer then keeps its per-parameter loop, which is correct, only slower."""
    import torch.optim.optimizer as optim_mod
    import torch.utils._foreach_utils as foreach_utils

    from .tensor import RemoteTensor

    for mod in (optim_mod, foreach_utils):
        types = getattr(mod, "_foreach_supported_types", None)
        if isinstance(types, list) and RemoteTensor not in types:
            types.append(RemoteTensor)


def install() -> None:
    """Install the wrappers once (device.register calls it)."""
    global _installed
    if _installed:
        return
    _installed = True
    _install_foreach()
    _install_grouping()
    _install_accelerator()
    if torch.Generator is torch._C.Generator:
        _install_generator()
