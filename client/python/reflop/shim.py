# SPDX-License-Identifier: Apache-2.0
"""Compatibility for Python scripts that use one CUDA device under reflop run."""

from __future__ import annotations

import secrets
import sys
import threading
import weakref
from functools import wraps
from operator import index

import torch
from torch.overrides import TorchFunctionMode

from . import _generators, session
from . import _shim_green as _green
from . import _shim_memory as _memory
from . import _shim_runtime as _runtime
from . import _shim_tuning as _tuning
from ._pb import graph_pb2 as gpb
from .device import BACKEND
from .errors import ReflopError, sanitize
from .trace import PB_TO_DTYPE

_installed = False
_state_lock = threading.RLock()
_pending_seed: int | None = None
_ready_session: weakref.ReferenceType[session.Session] | None = None
_logical_device: torch.device

# What install() replaced in torch's modules and classes, and PyTorch's own
# values: [(a module's namespace or a class, {name: value, or _ABSENT})].
_natives: list[tuple[dict | type, dict]] = []
_ABSENT = object()
_native_lock = threading.Lock()
_native_depth = 0
_shimmed: list[tuple[dict | type, dict]] = []


def _namespaces() -> list[dict | type]:
    """Where an in-process worker finds PyTorch's CUDA functions: modules, and
    the class it uses that install() changes instead of replacing."""
    return [*(vars(m) for n, m in list(sys.modules.items())
              if n in ("torch", "torch._C", "torch.backends.cuda", "torch.backends.cudnn")
              or n.startswith(("torch.cuda", "torch.accelerator"))),
            torch.cuda.streams.ExternalStream]


def _names(ns: dict | type):
    return vars(ns) if isinstance(ns, type) else ns


def _put(values: list[tuple[dict | type, dict]]) -> list[tuple[dict | type, dict]]:
    """Write values into their namespaces and return what they replaced."""
    old = []
    for ns, new in values:
        had = _names(ns)
        old.append((ns, {k: had.get(k, _ABSENT) for k in new}))
        for k, v in new.items():
            if isinstance(ns, type):
                if v is not _ABSENT:
                    setattr(ns, k, v)
                elif k in had:
                    delattr(ns, k)
            elif v is not _ABSENT:
                ns[k] = v
            else:
                ns.pop(k, None)
    return old


class native:
    """PyTorch's own functions in place of the shim's, for the time an
    in-process worker runs (GH#422).

    A worker calls torch.cuda.empty_cache() and the like for a request. With
    the shim's in their place it would send a request of its own, to the
    session that waits for it. PyTorch's functions call each other through
    their modules, so the modules are changed, for every thread: as with the
    numerics switches (LocalConnection._worker_turn), another thread that
    calls torch.cuda during a request reaches this machine's GPU."""

    def __enter__(self):
        global _native_depth, _shimmed
        with _native_lock:
            if _native_depth == 0:
                _shimmed = _put(_natives)
            _native_depth += 1

    def __exit__(self, *exc):
        global _native_depth, _natives, _shimmed
        with _native_lock:
            _native_depth -= 1
            if _native_depth == 0:
                # Kept as they are now: PyTorch's CUDA init adds to its module.
                _natives, _shimmed = _put(_shimmed), []
        return False


def _session0() -> session.Session | None:
    try:
        return session.by_index(0)
    except KeyError:
        return None


def _open_session() -> session.Session | None:
    if _runtime.in_bad_fork():
        return None  # the parent's session: a forked child must not use it
    return _session0()


def _reset_ready() -> None:
    """After a fork: send the next _target_session() through its slow path,
    which refuses the parent's session."""
    global _ready_session
    _ready_session = None


def _target_session() -> session.Session:
    global _pending_seed, _ready_session
    # Fast path, unchanged by fork handling: a fork clears _ready_session.
    sess = _session0()
    if _ready_session is not None and sess is not None and _ready_session() is sess:
        return sess

    from .api import device

    if _runtime.in_bad_fork():
        raise RuntimeError(_runtime._FORK_ERROR)
    with _state_lock:
        sess = _open_session()
        if sess is None:
            device()
            sess = session.by_index(0)
        if _pending_seed is not None:
            sess.set_seed(_pending_seed)
            _pending_seed = None
        # The tuning settings this process made before (ADR-168).
        _tuning.ready(sess)
        _ready_session = weakref.ref(sess)
        return sess


def _target() -> torch.device:
    _target_session()
    return _logical_device


def _current_device() -> int:
    return 0


def _ordinal(device, *, optional=True, negative_noop=False) -> int:
    if device is None:
        if optional:
            return 0
        raise ValueError("a CUDA device is required")
    if isinstance(device, str) and device.startswith("cuda:"):
        # Validate the integer before torch.device stores it in a signed byte.
        suffix = device.removeprefix("cuda:")
        if suffix == "0":
            return 0
        if suffix.isascii() and suffix.isdecimal():
            raise ReflopError(f"reFLOP exposes only cuda:0, got {device!r}")
    if isinstance(device, (str, torch.device)):
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError(f"expected a CUDA device, got {device}")
        ordinal = device.index if device.index is not None else 0
    else:
        ordinal = index(device)
    if ordinal != 0 and not (negative_noop and ordinal < 0):
        raise ReflopError(f"reFLOP exposes only cuda:0, got CUDA device index {ordinal}")
    return ordinal


def _set_device(device) -> None:
    _ordinal(device, optional=False, negative_noop=True)


class _Device:
    def __init__(self, device):
        self.device = device

    def __enter__(self):
        _ordinal(self.device, negative_noop=True)

    def __exit__(self, *exc):
        return False


class _DeviceOf(_Device):
    def __init__(self, obj):
        dev = obj.device
        if dev.type == BACKEND:
            if dev.index != 0:
                raise ReflopError(f"the reFLOP CUDA shim exposes only reflop:0, got {dev}")
            dev = 0
        super().__init__(dev if obj.device.type in (BACKEND, "cuda") else None)


def _is_cuda_device(device) -> bool:
    if isinstance(device, str):
        return device == "cuda" or device.startswith("cuda:")
    return isinstance(device, torch.device) and device.type == "cuda"


def _map(device):
    if _is_cuda_device(device):
        _ordinal(device)
        return _target()
    return device


def _tensor_cuda(self, device=None, non_blocking=False, *, memory_format=torch.preserve_format):
    _ordinal(device)
    return self.to(_target(), non_blocking=non_blocking, memory_format=memory_format)


def _module_cuda(self, device=None):
    _ordinal(device)
    return self.to(_target())


def _synchronize(device=None) -> None:
    _ordinal(device)
    if _runtime.in_bad_fork():
        raise RuntimeError(_runtime._FORK_ERROR)
    sess = _open_session()
    if sess is not None:
        sess.synchronize()


def _device_info(sess):
    for info in sess.caps.devices:
        if info.device == sess.gdevice:
            return info
    raise ReflopError("reFLOP did not receive metadata for the selected device")


def _get_device_name(device=None) -> str:
    _ordinal(device)
    return sanitize(_device_info(_target_session()).name)


def _get_device_capability(device=None) -> tuple[int, int]:
    _ordinal(device)
    sess = _target_session()
    if sess.gdevice.kind != gpb.DEVICE_CUDA:
        raise ReflopError("torch.cuda.get_device_capability requires a CUDA Owner device")
    info = _device_info(sess)
    if not info.compute_capability_major:
        raise ReflopError("the reFLOP Owner did not report its CUDA compute capability")
    return info.compute_capability_major, info.compute_capability_minor


_PROPERTY_FIELDS = (
    ("multi_processor_count", "multi_processor_count"),
    ("max_threads_per_block", "max_threads_per_block"),
    ("max_threads_per_multi_processor", "max_threads_per_multi_processor"),
    ("warp_size", "warp_size"),
    ("regs_per_multiprocessor", "regs_per_multiprocessor"),
    ("shared_memory_per_block", "shared_memory_per_block"),
    ("shared_memory_per_block_optin", "shared_memory_per_block_optin"),
    ("shared_memory_per_multiprocessor", "shared_memory_per_multiprocessor"),
    ("L2_cache_size", "l2_cache_size"),
    ("clock_rate", "clock_rate_khz"),
    ("memory_clock_rate", "memory_clock_rate_khz"),
    ("memory_bus_width", "memory_bus_width"),
    ("is_integrated", "is_integrated"),
    ("is_multi_gpu_board", "is_multi_gpu_board"),
)
_WITHHELD_PROPERTIES = {"uuid", "pci_bus_id", "pci_device_id", "pci_domain_id", "luid", "node_mask"}


class MissingDevicePropertyError(ReflopError, AttributeError):
    """A CUDA device property the Owner does not report. It is also an
    AttributeError, so hasattr() and getattr() with a default keep working."""


class _DeviceProperties:
    """The Owner device's properties in place of torch's native
    _CudaDeviceProperties, which Python cannot construct."""

    __slots__ = ("_fields",)

    def __init__(self, fields: dict):
        object.__setattr__(self, "_fields", fields)

    def __getattr__(self, name):
        fields = object.__getattribute__(self, "_fields")
        if name in fields:
            return fields[name]
        if name in _WITHHELD_PROPERTIES:
            why = "reFLOP does not share identifiers of the Owner's GPU."
        elif name.startswith("_"):
            raise AttributeError(name)
        else:
            why = "the reFLOP Owner did not report it."
        raise MissingDevicePropertyError(f"torch.cuda.get_device_properties().{name} is unavailable: {why}")

    def __setattr__(self, name, value):
        raise AttributeError(f"torch.cuda.get_device_properties().{name} is read-only")

    def __dir__(self):
        return sorted(object.__getattribute__(self, "_fields"))

    def __repr__(self):
        f = object.__getattribute__(self, "_fields")
        parts = [f"name={f['name']!r}"]
        if "major" in f:
            parts += [f"major={f['major']}", f"minor={f['minor']}"]
        parts.append(f"total_memory={f['total_memory'] // (1024 * 1024)}MB")
        if "multi_processor_count" in f:
            parts.append(f"multi_processor_count={f['multi_processor_count']}")
        if "L2_cache_size" in f:
            parts.append(f"L2_cache_size={f['L2_cache_size'] // (1024 * 1024)}MB")
        return f"_CudaDeviceProperties({', '.join(parts)})"


def _get_device_properties(device=None):
    _ordinal(device)
    sess = _target_session()
    if sess.gdevice.kind != gpb.DEVICE_CUDA:
        raise ReflopError("torch.cuda.get_device_properties requires a CUDA Owner device")
    info = _device_info(sess)
    fields = {"name": sanitize(info.name), "total_memory": info.total_memory_bytes}
    if info.compute_capability_major:
        fields["major"], fields["minor"] = info.compute_capability_major, info.compute_capability_minor
    for attr, pb_field in _PROPERTY_FIELDS:
        if info.HasField(pb_field):
            fields[attr] = getattr(info, pb_field)
    return _DeviceProperties(fields)


def _bf16_supported(including_emulation: bool = True) -> bool:
    return gpb.DTYPE_BFLOAT16 in _device_info(_target_session()).dtypes


def _can_access_peer(device, peer_device) -> bool:
    _ordinal(device)
    _ordinal(peer_device, optional=False)
    return False  # CUDA peer access is between distinct devices.


def _seed(seed: int) -> None:
    global _pending_seed
    if getattr(session._seeding, "active", False):
        # An in-process worker also seeds its torch. Do not reseed recursively.
        return
    seed = session.pytorch_seed(seed)
    with _state_lock:
        sess = _open_session()
        if sess is None:
            _pending_seed = seed
        else:
            sess.set_seed(seed)
            _pending_seed = None


def _fresh_seed() -> None:
    _seed(secrets.randbits(64))


def _session_seed(sess: session.Session) -> int:
    with sess.lock:
        seed = sess.conn.effective_seed
    if seed is None:
        raise ReflopError("the reFLOP worker did not report the initial seed of the restored RNG state")
    return seed


def _initial_seed() -> int:
    return _session_seed(_target_session())


def _accelerator_session(device) -> session.Session | None:
    if isinstance(device, str) and not _is_cuda_device(device):
        device = torch.device(device)
    if isinstance(device, torch.device) and device.type == BACKEND:
        if device.index is not None and device.index != 0:
            return session.of_device(device)
    elif isinstance(device, torch.device) and device.type != "cuda":
        return None
    else:
        _ordinal(device)
    return _target_session()


def _install_accelerator() -> None:
    accelerator = torch.accelerator
    acc_random = getattr(accelerator, "random", None)
    get_capability = getattr(accelerator, "get_device_capability", None)
    initial_seed = getattr(acc_random, "initial_seed", None)

    def capability(device=None, /):
        sess = _accelerator_session(device)
        if sess is None:
            return get_capability(device)
        dtypes = {PB_TO_DTYPE[d] for d in _device_info(sess).dtypes if d in PB_TO_DTYPE}
        if not dtypes:
            raise ReflopError("the reFLOP Owner did not report supported dtypes for the selected device")
        return {"supported_dtypes": dtypes}

    def accelerator_seed(device=None, /):
        sess = _accelerator_session(device)
        if sess is None:
            return initial_seed(device)
        return _session_seed(sess)

    # Earlier PyTorch versions expose only part of the accelerator API.
    if get_capability is not None:
        accelerator.get_device_capability = wraps(get_capability)(capability)
    if initial_seed is not None:
        acc_random.initial_seed = wraps(initial_seed)(accelerator_seed)


def _amp_device(device_type):
    return BACKEND if device_type == "cuda" else device_type


def _install_amp() -> None:
    from torch.amp.autocast_mode import autocast

    init = autocast.__init__
    enabled, get_dtype = torch.is_autocast_enabled, torch.get_autocast_dtype
    set_enabled, set_dtype = torch.set_autocast_enabled, torch.set_autocast_dtype

    # wraps: Dynamo binds autocast's arguments by its signature (ADR-164).
    @wraps(init)
    def __init__(self, device_type, *args, **kwargs):
        init(self, _amp_device(device_type), *args, **kwargs)

    @wraps(set_enabled)
    def set_autocast_enabled(*args, **kwargs):
        # PyTorch accepts both (enabled) and (device_type, enabled).
        if args and isinstance(args[0], str):
            args = (_amp_device(args[0]), *args[1:])
        elif "device_type" in kwargs:
            kwargs["device_type"] = _amp_device(kwargs["device_type"])
        elif len(args) == 1 and isinstance(args[0], bool) and not kwargs:
            args = (BACKEND, args[0])
        elif not args and set(kwargs) == {"enabled"}:
            kwargs["device_type"] = BACKEND
        return set_enabled(*args, **kwargs)

    autocast.__init__ = __init__
    torch.is_autocast_enabled = lambda device_type="cuda": enabled(_amp_device(device_type))
    torch.get_autocast_dtype = lambda device_type: get_dtype(_amp_device(device_type))
    torch.set_autocast_dtype = lambda device_type, dtype: set_dtype(_amp_device(device_type), dtype)
    torch.set_autocast_enabled = set_autocast_enabled
    torch.get_autocast_gpu_dtype = lambda: get_dtype(BACKEND)
    torch.set_autocast_gpu_dtype = lambda dtype: set_dtype(BACKEND, dtype)
    torch.cuda.is_bf16_supported = _bf16_supported


def _install_default_device() -> None:
    from torch.utils._device import DeviceContext, _device_constructors

    original = torch.set_default_device
    from_file = torch.from_file
    apply_default = DeviceContext.__torch_function__

    @wraps(original)
    def set_default_device(device):
        if _is_cuda_device(device):
            _ordinal(device)
            device = _logical_device
        return original(device)

    @wraps(from_file)
    def file_tensor(*args, **kwargs):
        device = kwargs.get("device")
        if _is_cuda_device(device):
            _ordinal(device)
        if _is_cuda_device(device) or (isinstance(device, (str, torch.device)) and torch.device(device).type == BACKEND):
            raise ReflopError("torch.from_file can only map a file into a local CPU tensor")
        return from_file(*args, **kwargs)

    @wraps(apply_default)
    def apply_device_context(self, func, types, args=(), kwargs=None):
        if (self.device == _logical_device and func in _device_constructors()
                and (kwargs is None or kwargs.get("device") is None)):
            _target_session()
        return apply_default(self, func, types, args, kwargs)

    DeviceContext.__torch_function__ = apply_device_context
    torch.set_default_device = set_default_device
    torch.from_file = file_tensor


class _CudaToReflop(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if kwargs.get("pin_memory") is True:
            raise ReflopError(
                f"torch.{func.__name__} does not support pin_memory=True under reflop run. "
                "Keep the batch in pageable Guest memory."
            )
        if "device" in kwargs:
            kwargs["device"] = _map(kwargs["device"])
        if func in (torch.Tensor.to, torch.nn.Module.to) or getattr(func, "__name__", "") == "to":
            if args:
                args = (args[0], *(_map(a) for a in args[1:]))
        gen = kwargs.get("generator")  # keyword-only in PyTorch's signatures
        if gen is not None and _generators.is_remote(gen) and not _runs_remote(args, kwargs):
            # Natively a CPU op refuses a CUDA generator; its stand-in's
            # CPU state is not the worker's (ADR-171).
            raise RuntimeError(f"Expected a 'cpu' device type for generator but found '{gen.device.type}'")
        return func(*args, **kwargs)


def _runs_remote(args, kwargs) -> bool:
    """Whether a call with these arguments runs on a reFLOP device: it takes
    one of its tensors; or, with no tensor, it names one or the default
    device is one (a factory)."""
    from torch.overrides import _get_current_function_mode_stack
    from torch.utils._device import DeviceContext

    tensors = [a for a in (*args, *kwargs.values()) if isinstance(a, torch.Tensor)]
    if tensors:
        return any(t.device.type == BACKEND for t in tensors)
    device = kwargs.get("device")
    if device is None:
        device = next((m.device for m in _get_current_function_mode_stack() if isinstance(m, DeviceContext)), None)
    return device is not None and torch.device(device).type == BACKEND


def _install_thread_mode() -> None:
    bootstrap = threading.Thread._bootstrap_inner

    @wraps(bootstrap)
    def bootstrap_with_shim(self):
        with _CudaToReflop():
            bootstrap(self)

    # Thread.run may be overridden. Install on the new thread before invoking
    # any user code, with an independent mode stack for that thread.
    threading.Thread._bootstrap_inner = bootstrap_with_shim
    _CudaToReflop().__enter__()


def install() -> None:
    global _installed, _logical_device
    if _installed:
        return

    from torch.cuda import gds
    from torch.cuda import random as cuda_random

    from ._shim_compile import install as install_compile
    from ._shim_graphs import install as install_graphs
    from ._shim_legacy import install as install_legacy
    from ._shim_load import install as install_load
    from ._shim_parallel import install as install_parallel
    from ._shim_session import install as install_session
    from ._shim_streams import install as install_streams
    from ._shim_unsupported import install as install_unsupported
    from ._torch_compat import enable_cuda_generators
    from .device import register

    register()
    before = [(ns, dict(_names(ns))) for ns in _namespaces()]
    enable_cuda_generators(_target_session)
    _logical_device = torch.device(BACKEND, 0)
    torch.Tensor.cuda = _tensor_cuda
    torch.nn.Module.cuda = _module_cuda
    torch.cuda.is_available = lambda: True
    torch.cuda.device_count = lambda: 1
    torch.cuda.current_device = _current_device
    torch.cuda.set_device = _set_device
    torch.cuda.device = _Device
    torch.cuda.device_of = _DeviceOf
    torch.cuda.get_device_name = _get_device_name
    torch.cuda.get_device_capability = _get_device_capability
    torch.cuda.get_device_properties = _get_device_properties
    # Native PyTorch defines it in its first CUDA init, which the shim's
    # replaces (found by the GH#330 benchmark).
    torch.cuda._get_device_properties = _get_device_properties
    torch.cuda.synchronize = _synchronize
    torch.cuda.can_device_access_peer = _can_access_peer
    torch._C._cuda_canDeviceAccessPeer = _can_access_peer
    torch.distributed.is_nccl_available = lambda: False
    gds.is_available = lambda: False
    for mod in (torch.cuda, cuda_random):
        mod.manual_seed = mod.manual_seed_all = _seed
        mod.seed = mod.seed_all = _fresh_seed
        mod.initial_seed = _initial_seed
    _install_amp()
    _install_accelerator()
    _install_default_device()
    install_unsupported()
    install_legacy(_ordinal, _target, _is_cuda_device)
    _runtime.install(_ordinal, _target_session, _open_session, _reset_ready, _device_info)
    install_session(_ordinal, _target_session, _open_session, _device_info, _accelerator_session)
    install_load(_ordinal, _target, _is_cuda_device)
    install_parallel(_ordinal, _target)
    install_streams(_ordinal, _target_session, _open_session, _synchronize, _runtime.in_bad_fork,
                    _runtime._FORK_ERROR)
    install_graphs(_target_session, _open_session, _runtime.in_bad_fork, _runtime._FORK_ERROR)
    install_compile(_target_session, _CudaToReflop, _logical_device)
    _tuning.install(_target_session, _open_session)
    from ._shim_graphs import _pool_ids

    _memory.install(_target_session, _open_session, _ordinal, _pool_ids)
    _green.install(_target_session, _open_session, _ordinal)
    from ._shim_profiler import install as install_profiler

    install_profiler(_target_session, _open_session)
    # register() has replaced this one already, with one that asks the session.
    _natives.append((vars(torch), {"Generator": torch._C.Generator}))
    for ns, had in before:
        changed = {k: had.get(k, _ABSENT) for k, v in _names(ns).items() if had.get(k, _ABSENT) is not v}
        if changed:
            _natives.append((ns, changed))
    _install_thread_mode()
    _installed = True
