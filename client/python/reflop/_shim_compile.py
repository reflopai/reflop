# SPDX-License-Identifier: Apache-2.0
"""torch.compile under reflop run (ADR-164).

Dynamo traces a reFLOP tensor as a plain tensor on the reflop device: it
records the user's torch calls into an FX graph with fake tensors and keeps
its guards, graph breaks, fullgraph errors and recompiles. A graph that holds
reFLOP tensors then runs through reFLOP's ordinary dispatch, which records it
and sends it to the Owner as any eager code does. Inductor cannot generate
code for the reflop device, and the Owner never runs code the Guest
generated (I1), so Inductor's graphs on reFLOP tensors run the same way.
A CPU-only graph keeps the requested backend and compiles as on a Guest
without CUDA.

Nothing here runs until the first enabled torch.compile call: importing
Dynamo takes about a second, and most programs never compile.
"""

from __future__ import annotations

import contextlib
import sys
import threading
from functools import wraps

import torch

from .device import BACKEND
from .errors import ReflopError
from .tensor import RemoteTensor

_lock = threading.Lock()
_local = threading.local()
_enabled = False


def install(target_session, mode, logical_device) -> None:
    original = torch.compile

    @wraps(original)
    def compile(model=None, **kwargs):
        if not kwargs.get("disable", False):
            _enable(target_session, mode, logical_device)
        return original(model, **kwargs)

    torch.compile = compile
    if getattr(torch.compiler, "compile", None) is original:
        torch.compiler.compile = compile


def _enable(target_session, mode, logical_device) -> None:
    global _enabled
    if _enabled:
        return
    with _lock:
        if _enabled:
            return
        import torch._dynamo  # noqa: F401 - loads the modules below
        from torch._dynamo import trace_rules
        from torch._dynamo.variables import builder

        if not (hasattr(builder, "infer_subclass_type") and hasattr(builder.VariableBuilder, "_wrap")
                and hasattr(torch, "_TorchCompileInductorWrapper") and hasattr(torch, "_TorchCompileWrapper")):
            raise ReflopError(
                f"torch.compile under reflop run does not support PyTorch {torch.__version__}. "
                "Run the model eagerly or use reflop.capture() for repeated steps."
            )
        _no_guest_triton()
        _trace_remote_tensors(builder)
        # Dynamo compiles every Python frame that a compiled function calls,
        # also in the eager parts between graph breaks. reFLOP's own code (the
        # dispatch behind each op, the shim) must run as written.
        trace_rules.add("reflop")
        trace_rules.add("reflop_worker")  # the in-process worker of REFLOP_LOCAL
        _logical_streams()
        _traceable_device_mode(mode, logical_device)
        _native_cuda_answer()
        _run_on_reflop(target_session)
        _enabled = True


def _trace_remote_tensors(builder) -> None:
    """Let Dynamo wrap a RemoteTensor as a plain tensor. By default it
    traces any tensor subclass with its own __torch_dispatch__ as a Python
    object, inlining reFLOP's whole dispatch path."""
    native_wrap = builder.VariableBuilder._wrap
    native_infer = builder.infer_subclass_type

    @wraps(native_wrap)
    def _wrap(self, value):
        if isinstance(value, RemoteTensor):
            return self.wrap_tensor(value)
        return native_wrap(self, value)

    @wraps(native_infer)
    def infer_subclass_type(value):
        return None if isinstance(value, RemoteTensor) else native_infer(value)

    builder.VariableBuilder._wrap = _wrap
    builder.infer_subclass_type = infer_subclass_type

    # AOTAutograd checks each tangent's type against the plain tensor it
    # traced (backend="aot_eager" and custom AOT backends).
    def coerce_tangent(self, expected_metadata, expected_type=torch.Tensor):
        if expected_metadata is None and expected_type is torch.Tensor:
            return self
        return None

    RemoteTensor.__coerce_same_metadata_as_tangent__ = coerce_tangent


def _traceable_device_mode(mode, logical_device) -> None:
    """Dynamo inlines every function named __torch_function__, even from the
    files it skips, so it traces the shim's cuda-to-reflop mode. The mode's
    mapping calls helpers Dynamo skips (and opens the session): while
    compiling, map with constants in the method itself. The compiled graph
    opens the session when it runs (_bind). Installed with the first compile,
    so programs that never compile keep the plain mode."""
    native = mode.__torch_function__

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        to = func in (torch.Tensor.to, torch.nn.Module.to) or getattr(func, "__name__", "") == "to"
        if not (("device" in kwargs or (to and args)) and torch.compiler.is_compiling()):
            return native(self, func, types, args, kwargs)
        if kwargs.get("pin_memory") is True:
            raise ReflopError(
                f"torch.{func.__name__} does not support pin_memory=True under reflop run. "
                "Keep the batch in pageable Guest memory."
            )
        mapped = []
        for value in (*args[1:], kwargs.get("device")) if to else (kwargs.get("device"),):
            device = value
            if isinstance(device, str) and (device == "cuda" or device.startswith("cuda:")):
                # Check the digits first: torch.device keeps the index in a
                # signed byte, so "cuda:256" would become cuda:0 (as _ordinal).
                suffix = device.removeprefix("cuda:")
                if suffix != "0" and suffix.isascii() and suffix.isdecimal():
                    raise ReflopError(f"reFLOP exposes only cuda:0, got {value!r}")
                device = torch.device(device)
            if isinstance(device, torch.device) and device.type == "cuda":
                if device.index not in (None, 0):
                    raise ReflopError(f"reFLOP exposes only cuda:0, got {value!r}")
                device = logical_device
            mapped.append(device)
        if "device" in kwargs:
            kwargs["device"] = mapped.pop()
        if to:
            args = (args[0], *mapped[:len(args) - 1])
        return func(*args, **kwargs)

    mode.__torch_function__ = __torch_function__


def _logical_streams() -> None:
    """Dynamo saves the current stream of the current accelerator (the shim
    reports cuda) through a C++ helper that asks native CUDA. Ask the shim's
    logical stream instead (ADR-160)."""
    import torch._dynamo.guards as guards
    import torch._dynamo.utils as utils

    native = getattr(utils, "get_current_stream", None)
    if native is None:
        return

    def get_current_stream(device):
        if torch.device(device).type == "cuda":
            return torch.cuda.current_stream(device)
        return native(device)

    utils.get_current_stream = get_current_stream
    if getattr(guards, "get_current_stream", None) is native:
        guards.get_current_stream = get_current_stream


def _no_guest_triton() -> None:
    """Under reflop run the Guest has no CUDA device for Triton kernels, even
    when the triton package is installed. Without this, Dynamo's Triton
    probes ask the shim for the device's capability (which a CPU Owner does
    not have) while wrapping any value."""
    import torch.utils._triton as triton_utils

    native = triton_utils.has_triton_package

    @wraps(native)
    def has_triton_package():
        return False

    for module in list(sys.modules.values()):
        if getattr(module, "__name__", "").startswith("torch") and getattr(module, "has_triton_package", None) is native:
            module.has_triton_package = has_triton_package
    for fn in list(vars(triton_utils).values()):
        if callable(getattr(fn, "cache_clear", None)):
            fn.cache_clear()  # the probes cache their answers


def _native_cuda_answer() -> None:
    """While a CPU-only graph compiles with the requested backend,
    torch.cuda.is_available() gives the Guest's own answer on that thread:
    Inductor otherwise sets up CUDA patterns on a Guest without CUDA."""
    shim_available = torch.cuda.is_available

    @wraps(shim_available)
    def is_available():
        return not getattr(_local, "native", False) and shim_available()

    torch.cuda.is_available = is_available


@contextlib.contextmanager
def _native_cuda():
    previous = getattr(_local, "native", False)
    _local.native = True
    try:
        yield
    finally:
        _local.native = previous


def _holds_reflop(gm, inputs) -> bool:
    leaves = torch.utils._pytree.tree_leaves
    for x in inputs:
        if isinstance(x, torch.Tensor) and x.device.type == BACKEND:
            return True
    for node in gm.graph.nodes:
        for x in leaves(node.meta.get("example_value")):
            if isinstance(x, torch.Tensor) and x.device.type == BACKEND:
                return True
    return False


def _bind(compiled, target_session):
    """Run a compiled graph in the shim's session. Every reFLOP tensor is
    reflop:0 to Dynamo's guards, so a tensor from another session would reuse
    a graph traced for session 0."""

    # Dynamo calls what a backend returns with the graph's inputs as
    # positional arguments (only AOTAutograd's inner compilers box them).
    def run(*args):
        sess = target_session()  # a graph of factories alone opens the session too
        for a in args:
            if isinstance(a, RemoteTensor) and a._rf_storage.session is not sess:
                raise ReflopError(
                    f"torch.compile under reflop run supports tensors on the CUDA device only, got one on {a.device}"
                )
        return compiled(*args)

    return run


def _run_on_reflop(target_session) -> None:
    inductor = torch._TorchCompileInductorWrapper
    native_inductor = inductor.__call__

    @wraps(native_inductor)
    def inductor_call(self, model_, inputs_, **kwargs):
        if _holds_reflop(model_, inputs_):
            # Dynamo's graph through reFLOP (the user's decision A, ADR-164).
            return _bind(model_.forward, target_session)
        with _native_cuda():
            return native_inductor(self, model_, inputs_, **kwargs)

    inductor.__call__ = inductor_call

    generic = torch._TorchCompileWrapper
    native_generic = generic.__call__

    @wraps(native_generic)
    def generic_call(self, model_, inputs_, **kwargs):
        if _holds_reflop(model_, inputs_):
            return _bind(native_generic(self, model_, inputs_, **kwargs), target_session)
        with _native_cuda():
            return native_generic(self, model_, inputs_, **kwargs)

    generic.__call__ = generic_call
