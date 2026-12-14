# SPDX-License-Identifier: Apache-2.0
"""Compatibility for Python scripts that use one CUDA device under reflop run."""

from __future__ import annotations

import secrets
import threading
import weakref
from functools import wraps
from operator import index

import torch
from torch.overrides import TorchFunctionMode

from . import session
from ._pb import graph_pb2 as gpb
from .device import BACKEND
from .errors import ReflopError, sanitize
from .trace import PB_TO_DTYPE

_installed = False
_state_lock = threading.RLock()
_pending_seed: int | None = None
_ready_session: weakref.ReferenceType[session.Session] | None = None
_logical_device: torch.device


def _open_session() -> session.Session | None:
    try:
        return session.by_index(0)
    except KeyError:
        return None


def _target_session() -> session.Session:
    global _pending_seed, _ready_session
    sess = _open_session()
    if _ready_session is not None and sess is not None and _ready_session() is sess:
        return sess

    from .api import device

    with _state_lock:
        sess = _open_session()
        if sess is None:
            device()
            sess = session.by_index(0)
        if _pending_seed is not None:
            sess.set_seed(_pending_seed)
            _pending_seed = None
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


def _get_device_properties(device=None):
    _ordinal(device)
    raise ReflopError(
        "torch.cuda.get_device_properties needs a native CUDA device. "
        "Under reflop run, use torch.cuda.get_device_name() and torch.cuda.get_device_capability()."
    )


def _check_checkpoint_destination(device) -> None:
    if _is_cuda_device(device):
        _ordinal(device)
        raise ReflopError(
            'torch.load cannot place checkpoint storage on reFLOP. '
            'Load with map_location="cpu", then move the model or tensors to the reFLOP device.'
        )


class _CheckpointDeviceMap(dict):
    def __init__(self, locations):
        super().__init__(locations)
        self._locations = locations

    def get(self, location, default=None):
        destination = self._locations.get(location, default)
        # PyTorch uses the original saved location as the default.
        if destination is not default or location in self._locations:
            _check_checkpoint_destination(destination)
        return destination


def _install_checkpoint_and_loader_errors() -> None:
    from torch.utils.data import DataLoader

    load = torch.load
    iter_loader = DataLoader.__iter__

    @wraps(load)
    def load_checkpoint(f, map_location=None, *args, **kwargs):
        if isinstance(map_location, dict):
            # Keep PyTorch's dictionary path so only tags in the checkpoint are resolved.
            map_location = _CheckpointDeviceMap(map_location)
        else:
            _check_checkpoint_destination(map_location)
        return load(f, map_location, *args, **kwargs)

    @wraps(iter_loader)
    def iter_batches(self):
        if self.pin_memory:
            raise ReflopError(
                "DataLoader pin_memory=True is unsupported under reflop run. Set pin_memory=False."
            )
        return iter_loader(self)

    torch.load = torch.serialization.load = load_checkpoint
    DataLoader.__iter__ = iter_batches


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
        return func(*args, **kwargs)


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

    from ._shim_parallel import install as install_parallel
    from ._shim_unsupported import install as install_unsupported
    from ._torch_compat import enable_cuda_generator_error
    from .device import register

    register()
    enable_cuda_generator_error()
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
    if hasattr(torch.cuda, "_get_device_properties"):
        torch.cuda._get_device_properties = _get_device_properties

    def init():
        _target_session()

    torch.cuda.init = init
    torch.cuda.is_initialized = lambda: _open_session() is not None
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
    _install_checkpoint_and_loader_errors()
    install_unsupported()
    install_parallel(_ordinal, _target)
    _install_thread_mode()
    _installed = True
