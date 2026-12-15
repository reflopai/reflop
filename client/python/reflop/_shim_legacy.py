# SPDX-License-Identifier: Apache-2.0
"""torch.cuda's legacy tensor types under reflop run (ADR-157).

torch.cuda.FloatTensor and the other dtype classes construct tensors on the
logical CUDA device, which is the reflop device. isinstance() matches a
reflop tensor of the class's dtype. Tensor.type() and
torch.set_default_tensor_type() accept the classes and their names, as
PyTorch does on a machine with one CUDA device. The legacy storage classes
stay unsupported (_shim_unsupported).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from functools import wraps
from operator import index

import torch
from torch.overrides import _get_current_function_mode_stack
from torch.utils._device import DeviceContext

from .device import BACKEND
from .errors import ReflopError

_DTYPES = {
    "BFloat16": torch.bfloat16, "Bool": torch.bool, "Byte": torch.uint8, "Char": torch.int8,
    "ComplexDouble": torch.complex128, "ComplexFloat": torch.complex64, "Double": torch.float64,
    "Float": torch.float32, "Half": torch.float16, "Int": torch.int32, "Long": torch.int64, "Short": torch.int16,
}
_warned = False


def _warn_once() -> None:
    global _warned
    if not _warned:
        _warned = True
        warnings.warn("The torch.cuda.*DtypeTensor constructors are no longer recommended. It's best to use "
                      "methods such as torch.tensor(data, dtype=*, device='cuda') to create tensors.",
                      UserWarning, stacklevel=3)


def _sizes(args) -> tuple[int, ...] | None:
    if len(args) == 1 and isinstance(args[0], torch.Size):
        return tuple(args[0])
    try:
        return tuple(index(a) for a in args)
    except TypeError:
        return None


class _LegacyType(type):
    """A torch.cuda.<Dtype>Tensor class for the reflop device."""

    dtype: torch.dtype
    is_cuda = True
    is_sparse = False
    layout = torch.strided

    def __instancecheck__(cls, obj) -> bool:
        return (isinstance(obj, torch.Tensor) and obj.device.type == BACKEND and obj.dtype == cls.dtype
                and obj.layout == torch.strided)

    def __subclasscheck__(cls, sub) -> bool:
        return sub is cls

    def __call__(cls, *args, device=None):
        _warn_once()
        return cls._new(args, device)

    def _new(cls, args, device):
        target = cls._check_device(device)
        dtype = cls.dtype
        if not args:
            return torch.empty(0, dtype=dtype, device=target)
        if len(args) == 1 and isinstance(args[0], torch.Tensor):
            other = args[0]
            if not isinstance(other, cls):
                raise TypeError(f"expected {cls.__module__}.{cls.__name__} (got {other.type()})")
            return other.view_as(other)  # an alias of the same storage, as PyTorch's constructor returns
        if len(args) == 1 and isinstance(args[0], (torch.TypedStorage, torch.UntypedStorage)):
            raise ReflopError(f"{cls.__module__}.{cls.__name__} cannot wrap a storage under reflop run. "
                              "Legacy CUDA storage requires local CUDA memory.")
        sizes = None if any(isinstance(a, bool) for a in args) else _sizes(args)
        if sizes is not None:
            return torch.empty(sizes, dtype=dtype, device=target)
        if len(args) == 1:
            data = args[0]
            if isinstance(data, (str, bytes)) or not isinstance(data, Sequence) and not hasattr(data, "__array__"):
                raise TypeError(f"new(): data must be a sequence (got {type(data).__name__})")
            return torch.tensor(data, dtype=dtype, device=target)
        raise TypeError(f"new() received an invalid combination of arguments - got "
                        f"({', '.join(type(a).__name__ for a in args)})")

    def _check_device(cls, device):
        if device is None:
            return cls._target()
        if isinstance(device, int):
            cls._ordinal(device, optional=False)
            return cls._target()
        dev = torch.device(device)
        if dev.type == BACKEND:
            if dev.index not in (None, 0):
                raise ReflopError(f"the reFLOP CUDA shim exposes only reflop:0, got {dev}")
            return cls._target()
        if dev.type != "cuda":
            raise RuntimeError(f"legacy constructor expects device type: cuda but device type: {dev.type} was passed")
        cls._ordinal(device)
        return cls._target()


def install(ordinal, target, is_cuda_device) -> None:
    cuda = torch.cuda
    classes: dict[str, _LegacyType] = {}
    for name, dtype in _DTYPES.items():
        cls_name = f"{name}Tensor"
        if getattr(cuda, cls_name, None) is None:
            continue
        cls = _LegacyType(cls_name, (), {"dtype": dtype, "__module__": "torch.cuda", "__qualname__": cls_name,
                                          "_ordinal": staticmethod(ordinal), "_target": staticmethod(target)})
        classes[f"torch.cuda.{cls_name}"] = cls
        setattr(cuda, cls_name, cls)

    def legacy(t):
        if isinstance(t, _LegacyType):
            return t
        return classes.get(t) if isinstance(t, str) else None

    tensor_type = torch.Tensor.type

    @wraps(tensor_type)
    def type_(self, dtype=None, non_blocking=False, **kwargs):
        cls = legacy(dtype)
        if cls is None:
            return tensor_type(self, dtype, non_blocking, **kwargs)
        if isinstance(self, cls):
            return self
        return self.to(target(), dtype=cls.dtype, non_blocking=non_blocking)

    torch.Tensor.type = type_

    set_type = torch.set_default_tensor_type
    set_device = torch.set_default_device
    default_type: _LegacyType | None = None  # the legacy CUDA default type, if one is set
    owns_device = False  # the default device came from that call, not from set_default_device

    @wraps(set_device)
    def set_default_device(device):
        nonlocal owns_device
        owns_device = False  # an explicit default device: a later default type keeps it
        return set_device(device)

    def explicit_device() -> bool:
        return any(isinstance(m, DeviceContext) for m in _get_current_function_mode_stack())

    @wraps(set_type)
    def set_default_tensor_type(t):
        nonlocal default_type, owns_device
        cls = legacy(t)
        if cls is None:
            set_type(t)
            default_type = None
            if owns_device:
                owns_device = False
                set_device(None)
            return
        # PyTorch's own call checks the type, sets the default dtype and warns
        # that the function is deprecated. Factories go to the logical CUDA
        # device, unless the program chose a default device itself.
        set_type(f"torch.{cls.__name__}")
        if not explicit_device():
            set_device("cuda")
            owns_device = True
        default_type = cls
        install_tensor_new()

    # torch.Tensor(...) takes its device from the default tensor type, which
    # PyTorch keeps apart from the default device. Wrapped on first use only.
    installed_new = False

    def install_tensor_new():
        nonlocal installed_new
        if installed_new:
            return
        installed_new = True
        base_new = torch._C.TensorBase.__new__

        def tensor_new(cls, *args, device=None, **kwargs):
            if cls is torch.Tensor and default_type is not None and not kwargs:
                return default_type._new(args, device)
            if device is not None:
                kwargs["device"] = device
            return base_new(cls, *args, **kwargs)

        torch.Tensor.__new__ = staticmethod(tensor_new)

    torch.set_default_device = set_default_device
    torch.set_default_tensor_type = set_default_tensor_type
