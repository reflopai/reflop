# SPDX-License-Identifier: Apache-2.0
"""PyTorch's deterministic Python decompositions on deterministic sessions.

With torch.use_deterministic_algorithms(True) on, a few torch.nn.functional
calls on a CUDA tensor do not call their fused kernel, whose backward adds
with atomics, but a slower decomposition whose backward uses index_put:
F.interpolate in the bilinear, trilinear and bicubic modes,
F.pad(mode="replicate") and F.max_pool3d(return_indices=True) (PyTorch 2.13
and newer; before, its fused kernel runs, here too). PyTorch picks
the branch in Python, on the Guest. A session opened with
numerics={"deterministic": True} switches the flag on the worker only, so
the Guest would record the fused kernel and the backward would not repeat.

On such a session with a CUDA device, call() takes the decomposition where
PyTorch's own branch would, so the recorded graph is the one native CUDA
records (ADR-090); a CPU session keeps the fused kernel, as native CPU does.
The process-wide deterministic flag stays untouched. F.pad and F.max_pool3d
mirror PyTorch's branch directly. F.interpolate first runs on a meta tensor
of the same shape: the one aten op that probe reaches carries the output
size and scales the decomposition needs, and any other op (nearest, linear,
antialias, ...) keeps the normal path, as it does natively.
"""

from __future__ import annotations

import importlib
import inspect

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes

from ._pb import graph_pb2 as gpb

# The calls RemoteTensor.__torch_function__ sees for the three functions.
FUNCS = frozenset({F.interpolate, F.pad, F.max_pool3d_with_indices})
_SIG = {f: inspect.signature(f) for f in FUNCS}
_aten = torch.ops.aten


def _d():
    return importlib.import_module("torch._decomp.decompositions")


def wanted(sess) -> bool:
    """Whether calls in this session take the deterministic decompositions."""
    n = getattr(sess.conn, "numerics", None)
    return bool(n is not None and n.deterministic) and sess.gdevice.kind == gpb.DEVICE_CUDA


class _Probe(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append((func, args, kwargs or {}))
        return func(*args, **(kwargs or {}))


def _linear(x, output_size, align_corners, *scales):
    n = len(output_size)
    return _d()._upsample_linear(x, output_size, align_corners, (list(scales) + [None] * n)[:n])


def _bicubic(x, *args, **kwargs):
    return _d().upsample_bicubic2d_default(x, *args, **kwargs)


_UPSAMPLE = {
    _aten.upsample_bilinear2d.default: _linear,
    _aten.upsample_trilinear3d.default: _linear,
    _aten.upsample_bicubic2d.default: _bicubic,
}


def _interpolate(b):
    x = b.arguments["input"]
    if any(isinstance(v, torch.Tensor) for k, v in b.arguments.items() if k != "input"):
        return NotImplemented
    probe = _Probe()
    try:
        meta = torch.empty(x.shape, dtype=x.dtype, device="meta")
        # Away from every other mode (the shim's, a user's FlopCounterMode, ...).
        with _disable_current_modes(), torch._C.DisableTorchFunction(), probe:
            F.interpolate(meta, **{k: v for k, v in b.arguments.items() if k != "input"})
    except Exception:  # noqa: BLE001 - the normal path reports the call's own error
        return NotImplemented
    ops = [o for o in probe.ops if o[0] in _UPSAMPLE]
    if len(ops) != 1 or len(probe.ops) != 1:
        return NotImplemented
    func, args, kwargs = ops[0]
    return _UPSAMPLE[func](x, *args[1:], **kwargs)


def _pad(b):
    if b.arguments.get("mode", "constant") != "replicate":
        return NotImplemented
    return _d()._replication_pad(b.arguments["input"], b.arguments["pad"])


def _max_pool3d(b):
    # PyTorch 2.10-2.12 have neither the decomposition nor the branch that
    # takes it: native CUDA runs the fused kernel there, and so does reFLOP.
    if not hasattr(_d(), "max_pool3d_with_indices"):
        return NotImplemented
    a = b.arguments
    stride = a.get("stride")
    return _d().max_pool3d_with_indices(a["input"], a["kernel_size"], [] if stride is None else stride,
                                        a.get("padding", 0), a.get("dilation", 1), a.get("ceil_mode", False))


_CALLS = {F.interpolate: _interpolate, F.pad: _pad, F.max_pool3d_with_indices: _max_pool3d}


def call(func, args, kwargs):
    """func (one of FUNCS) on a deterministic CUDA session as native runs it,
    or NotImplemented where native keeps the fused kernel."""
    try:
        b = _SIG[func].bind(*args, **kwargs)
    except TypeError:
        return NotImplemented
    b.apply_defaults()
    return _CALLS[func](b)
