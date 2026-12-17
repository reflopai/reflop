# SPDX-License-Identifier: Apache-2.0
"""Errors at Python entry points for CUDA features outside the run shim."""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
import warnings
from functools import wraps
from numbers import Integral

import torch
from torch.overrides import _get_current_function_mode_stack
from torch.utils._device import DeviceContext

from .device import BACKEND
from .errors import ReflopError

_STREAM = "Use torch.cuda.Stream() for a stream of the reFLOP device."
_MEMORY = "Use reflop.usage() for the server's recorded peak memory for your identity."
_PROFILE = ("Use torch.profiler.profile(activities=[..., ProfilerActivity.CUDA]): it records the Owner worker's "
            "kernels.")


def _unavailable(api, feature, hint=""):
    message = f"{api} is unsupported under reflop run. {feature}"
    if hint:
        message += f" {hint}"

    def reject(*args, **kwargs):
        raise ReflopError(message)

    return reject


def _reject_calls(namespaces, names, feature, hint="", *, accelerator_only=False):
    names = names.split()
    for namespace in namespaces:
        for name in names:
            original = getattr(namespace, name, None)
            if callable(original):
                api = f"{namespace.__name__}.{name}"
                reject = _unavailable(api, feature, hint)
                guard = _accelerator_guard(original, reject) if accelerator_only else wraps(original)(reject)
                setattr(namespace, name, guard)


def _reject_constructor(namespace, name, method, feature, hint=""):
    cls = getattr(namespace, name, None)
    if cls is None:
        return
    reject = _unavailable(f"{namespace.__name__}.{name}", feature, hint)
    # Keep the class and its aliases available for type checks and imports.
    setattr(cls, method, wraps(getattr(cls, method))(reject))


def _accelerator_guard(original, reject):
    @wraps(original)
    def call(*args, **kwargs):
        device = args[0] if args else kwargs.get("device", kwargs.get("device_index", kwargs.get("stream")))
        if device is None or isinstance(device, Integral):
            device = torch.accelerator.current_accelerator(check_available=False)
        if _remote_device(getattr(device, "device", device)):
            reject()
        return original(*args, **kwargs)

    return call


def _install_memory(cuda, accelerator):
    feature = "The CUDA allocator state belongs to the Owner."
    # Resets, the cache and the allocator backend work (_shim_session,
    # ADR-158). Statistics stay: each read would be a round trip. The memory
    # fraction, the caching switch, mem_get_info (with the Owner's gpu-info
    # allowance) and the NVML telemetry calls work too (ADR-167), and so do
    # the allocator history, snapshots and memory pools (_shim_memory, ADR-169).
    _reject_calls(
        (cuda, cuda.memory),
        """
        memory_allocated memory_reserved max_memory_allocated max_memory_reserved
        memory_cached max_memory_cached memory_stats memory_stats_as_nested_dict memory_summary
        host_memory_stats host_memory_stats_as_nested_dict
        """,
        feature, _MEMORY,
    )
    # The generic API's existing cache/reset no-ops support libraries that
    # use them for optional cleanup. Explicit CUDA allocator calls above
    # request an operation on the logical CUDA device.
    _reject_calls(
        (accelerator, getattr(accelerator, "memory", None)),
        """
        memory_allocated memory_reserved max_memory_allocated max_memory_reserved memory_stats
        """,
        feature, _MEMORY, accelerator_only=True,
    )
    _reject_calls(
        (cuda, cuda.memory),
        "caching_allocator_alloc caching_allocator_delete change_current_allocator _get_current_allocator",
        "Native allocator pointers and libraries are local to a CUDA process.",
    )
    _install_allocator_state(cuda.memory)
    _reject_constructor(
        cuda.memory, "CUDAPluggableAllocator", "__init__",
        "Native allocator pointers and libraries are local to a CUDA process.",
    )


def _install_allocator_state(memory):
    """The allocator calls that take native pointers or restore the
    allocator's internal pool state stay unsupported by policy (ADR-169,
    issue #327). Torch.compile's CUDA graph trees use them, and those never
    run under reflop run (ADR-164). Each binding is added only when the
    installed PyTorch has it or its Python wrapper."""
    C = torch._C
    pointers = "It takes a native CUDA pointer, and reFLOP tensors have none."
    state = ("It reads or restores the CUDA allocator's internal pool state by native storage pointers, which "
             "reFLOP tensors do not have.")
    trees = "torch.compile's CUDA graph trees, which use it, do not run under reflop run."
    calls = (
        ("_cuda_getCheckpointState", state, trees, None),
        ("_cuda_setCheckpointPoolState", state, trees, None),
        ("_cuda_checkPoolLiveAllocations", state, trees, None),
        ("_cuda_annotateMemory", pointers, "Use torch.cuda.memory._annotate_tensor(tensor, metadata).",
         "_annotate_tensor"),
        ("_cuda_allocationTraceback", pointers,
         "Use torch.cuda.memory._snapshot() after torch.cuda.memory._record_memory_history(): its blocks carry "
         "the frames.", "_allocation_traceback"),
    )
    for name, feature, hint, wrapper in calls:
        if name in C.__dict__ or (wrapper is not None and wrapper in memory.__dict__) or wrapper is None:
            reject = _unavailable(f"torch._C.{name}", feature, hint)
            reject.__name__ = reject.__qualname__ = name
            setattr(C, name, reject)
            if name in memory.__dict__:
                setattr(memory, name, reject)
    reject_state = _unavailable("torch._C._cuda_CUDAAllocator_AllocatorState", state, trees)

    class _cuda_CUDAAllocator_AllocatorState:  # noqa: N801 - PyTorch's name
        """The CUDA allocator's pool state; unsupported by policy under reflop run (ADR-169)."""

        def __init__(self, *args, **kwargs):
            reject_state()

    _cuda_CUDAAllocator_AllocatorState.__module__ = "torch._C"
    C._cuda_CUDAAllocator_AllocatorState = _cuda_CUDAAllocator_AllocatorState


def _install_streams(cuda):
    # Streams and events work (_shim_streams, ADR-160). External streams
    # wrap a raw CUDA stream pointer from the Guest's process.
    external = "External CUDA streams are pointers into a local CUDA process."
    _reject_constructor(cuda, "ExternalStream", "__new__", external, _STREAM)
    _reject_calls((cuda,), "get_stream_from_external", external, _STREAM)

    # CUDA graphs, their hooks and annotations work (_shim_graphs, ADR-162).


def _install_cuda_runtime_calls(cuda, accelerator):
    _reject_calls(
        (cuda,),
        "ipc_collect current_blas_handle current_solver_handle cudart",
        "This operation requires a process-local CUDA runtime.",
    )
    # torch.cuda.profiler.start/stop/profile do nothing (_shim_profiler, ADR-173).
    _reject_calls(
        (cuda.profiler,), "cudart",
        "Native CUDA profiling requires a local CUDA context.", _PROFILE,
    )
    _reject_calls(
        (getattr(cuda, "nccl", None),), "all_reduce broadcast all_gather reduce reduce_scatter init_rank unique_id",
        "NCCL requires real CUDA ranks. reFLOP exposes a single logical CUDA device.",
    )
    _reject_calls(
        (getattr(cuda, "jiterator", None),), "_create_jit_fn _create_multi_output_jit_fn",
        "reFLOP only executes operators from its supported opset.",
    )
    _reject_calls(
        (getattr(cuda, "gds", None),), "gds_register_buffer gds_deregister_buffer",
        "GPUDirect Storage requires a native CUDA buffer and local files.",
    )
    _reject_constructor(
        getattr(cuda, "gds", None), "GdsFile", "__new__",
        "GPUDirect Storage requires a native CUDA buffer and local files.",
    )
    # Green contexts work (_shim_green, ADR-170).
    # TunableOp works (_shim_tuning, ADR-168), on the one logical device.
    _reject_calls(
        (getattr(cuda, "tunable", None),), "mgpu_tune_gemm_in_file",
        "It tunes on several CUDA devices in worker processes. reFLOP exposes a single logical CUDA device.",
        "Use torch.cuda.tunable.tune_gemm_in_file.",
    )


def _install_private_bindings():
    """The private bindings behind the limited public calls above: PyTorch
    would run them on the Guest's own CUDA runtime (or crash without one),
    where the program means the logical device (found by the live suite's
    a16_torch_calls, GH#330)."""
    C = torch._C
    local = "This operation requires a process-local CUDA runtime."
    for names, feature, hint in (
        ("_cuda_memoryStats _cuda_hostMemoryStats", "The CUDA allocator state belongs to the Owner.", _MEMORY),
        ("_cuda_getCurrentRawStream _cuda_getStreamFromExternal",
         "External CUDA streams are pointers into a local CUDA process.", _STREAM),
        ("_cuda_getCurrentBlasHandle _cuda_getCurrentSolverHandle _cuda_ipc_collect", local, ""),
        ("_cuda_changeCurrentAllocator _cuda_cudaCachingAllocator_raw_alloc _cuda_cudaCachingAllocator_raw_delete "
         "_cuda_cudaHostAllocator _cuda_customAllocator",
         "Native allocator pointers and libraries are local to a CUDA process.", ""),
        ("_cuda_init", "It initializes CUDA in the calling process, which cannot make the Owner's runtime local.",
         "Use torch.cuda.init(), which opens the reFLOP session."),
        ("_cuda_jiterator_compile_and_launch_kernel", "reFLOP only executes operators from its supported opset.", ""),
    ):
        _reject_calls((C,), names, feature, hint)


def _install_sanitizer():
    """torch.cuda._sanitizer is imported only when a program asks for it:
    patch it then (a one-shot import hook), so the shim's start does not
    import it. Under reflop run it would check nothing: reFLOP tensors are
    not CUDA tensors to it."""
    feature = ("The sanitizer instruments native CUDA dispatch, streams and the allocator in this process; reFLOP's "
               "CUDA work runs in the Owner's worker.")
    name = "torch.cuda._sanitizer"

    def patch(module):
        _reject_calls((module,), "enable_cuda_sanitizer", feature)
        cls = getattr(module, "CUDASanitizer", None)
        if cls is not None:
            cls.enable = _unavailable("torch.cuda._sanitizer.CUDASanitizer.enable", feature)
        csan = getattr(module, "cuda_sanitizer", None)
        if csan is not None and csan.enabled:
            # TORCH_CUDA_SANITIZER enables it when torch is imported, before
            # the shim: it would check nothing and fail on the first op.
            csan.disable()
            warnings.warn(f"reFLOP: TORCH_CUDA_SANITIZER is ignored under reflop run. {feature}", RuntimeWarning,
                          stacklevel=2)

    module = sys.modules.get(name)
    if module is not None:
        patch(module)
        return

    class Hook(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != name:
                return None
            # The path finder directly: not through sys.meta_path, which
            # holds this hook.
            spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
            if spec is None or spec.loader is None:
                return spec
            run = spec.loader.exec_module

            def exec_module(m):
                run(m)
                patch(m)
                # Gone once the module is patched; a new list, so a thread
                # iterating the old one skips nothing.
                sys.meta_path = [f for f in sys.meta_path if f is not hook]

            spec.loader.exec_module = exec_module
            return spec

    hook = Hook()
    sys.meta_path = [hook, *sys.meta_path]


def _remote_device(device):
    if device is None or isinstance(device, Integral):
        return True
    if isinstance(device, torch.device):
        return device.type in ("cuda", BACKEND)
    return isinstance(device, str) and device.split(":", 1)[0] in ("cuda", BACKEND)


def _install_legacy_storages(cuda):
    # The legacy tensor types work (_shim_legacy); their storages do not.
    for dtype in ("BFloat16", "Bool", "Byte", "Char", "ComplexDouble", "ComplexFloat", "Double", "Float",
                  "Half", "Int", "Long", "Short"):
        _reject_constructor(
            cuda, f"{dtype}Storage", "__new__",
            "Legacy CUDA storage requires local CUDA memory.",
            "Use dense tensors on the reFLOP device.",
        )


def _install_layout_calls():
    def guard(original, api, layout):
        reject = _unavailable(api, f"reFLOP does not support {layout} tensors (not supported by policy: "
                                   "https://github.com/reflopai/reflop/issues/327).", "Use CPU tensors for this operation.")

        @wraps(original)
        def make_tensor(*args, **kwargs):
            device = kwargs.get("device")
            if device is None:
                device = next((mode.device for mode in _get_current_function_mode_stack()
                               if isinstance(mode, DeviceContext)), None)
                # DeviceContext's constructor table contains the original
                # functions. Apply its device when entering through a wrapper.
                if device is not None:
                    kwargs["device"] = device
            if (device is not None and _remote_device(device)) or any(
                isinstance(arg, torch.Tensor) and arg.device.type == BACKEND for arg in args
            ):
                reject()
            return original(*args, **kwargs)

        return make_tensor

    for namespace, name, layout in (
        (torch, "sparse_coo_tensor", "sparse"),
        (torch, "sparse_csr_tensor", "sparse"),
        (torch, "sparse_csc_tensor", "sparse"),
        (torch, "sparse_bsr_tensor", "sparse"),
        (torch, "sparse_bsc_tensor", "sparse"),
        (torch, "sparse_compressed_tensor", "sparse"),
        (torch.nested, "nested_tensor", "nested"),
    ):
        original = getattr(namespace, name, None)
        if original is not None:
            setattr(namespace, name, guard(original, f"{namespace.__name__}.{name}", layout))

    original = torch.nested.as_nested_tensor
    reject_nested = _unavailable(
        "torch.nested.as_nested_tensor", "reFLOP does not support nested tensors (not supported by policy: "
        "https://github.com/reflopai/reflop/issues/327).",
        "Use CPU tensors for this operation.",
    )

    @wraps(original)
    def as_nested_tensor(ts, dtype=None, device=None, layout=None):
        tensors = ts if isinstance(ts, (list, tuple)) else (ts,)
        if (device is not None and _remote_device(device)) or any(
            isinstance(t, torch.Tensor) and t.device.type == BACKEND for t in tensors
        ):
            reject_nested()
        return original(ts, dtype=dtype, device=device, layout=layout)

    torch.nested.as_nested_tensor = as_nested_tensor


def _install_quantize_calls():
    # Quantizing takes a tensor, not a device: refused when one of its
    # tensors (or a tensor in its list form) is on the reFLOP device.
    for name in ("quantize_per_tensor", "quantize_per_tensor_dynamic", "quantize_per_channel"):
        original = getattr(torch, name, None)
        if original is not None:
            setattr(torch, name, _quantize_guard(original, f"torch.{name}"))


def _quantize_guard(original, api):
    reject = _unavailable(api, "reFLOP does not support quantized tensors (not supported by policy: "
                               "https://github.com/reflopai/reflop/issues/327).", "Use CPU tensors for this operation.")

    def remote(v):
        if isinstance(v, (list, tuple)):
            return any(remote(t) for t in v)
        return isinstance(v, torch.Tensor) and v.device.type == BACKEND

    @wraps(original)
    def quantize(*args, **kwargs):
        if any(remote(v) for v in (*args, *kwargs.values())):
            reject()
        return original(*args, **kwargs)

    # TorchScript knows the original as an ATen builtin: so it knows this.
    builtins = getattr(torch.jit, "_builtins", None)
    if builtins is not None and hasattr(builtins, "_register_builtin"):
        builtins._register_builtin(quantize, "aten::" + api.rsplit(".", 1)[-1])
    return quantize


def _install_mixed_calls():
    tensor_pin = torch.Tensor.pin_memory
    reject_pin = _unavailable(
        "torch.Tensor.pin_memory", "The Owner cannot access Guest CUDA-pinned memory.",
        "Keep the batch in pageable Guest memory.",
    )

    @wraps(tensor_pin)
    def pin_memory(self, device=None):
        if _remote_device(device) or self.device.type == BACKEND:
            reject_pin()
        return tensor_pin(self, device)

    torch.Tensor.pin_memory = pin_memory

    # torch.profiler with CUDA activity records the worker's kernels (_shim_profiler, ADR-173).

    distributed = torch.distributed
    if hasattr(distributed, "init_process_group"):
        init_group = distributed.init_process_group

        @wraps(init_group)
        def init_process_group(backend=None, *args, **kwargs):
            device = args[7] if len(args) > 7 else kwargs.get("device_id")
            if (isinstance(backend, str) and "nccl" in backend.lower().replace(",", ":").split(":")) or (
                backend is None and device is not None and _remote_device(device)
            ):
                raise ReflopError(
                    "torch.distributed.init_process_group cannot use NCCL with reFLOP. "
                    "Use Gloo for CPU-only process groups."
                )
            return init_group(backend, *args, **kwargs)

        distributed.init_process_group = init_process_group
        distributed.distributed_c10d.init_process_group = init_process_group


def install():
    cuda = torch.cuda
    accelerator = torch.accelerator
    _install_memory(cuda, accelerator)
    _install_streams(cuda)
    _install_cuda_runtime_calls(cuda, accelerator)
    _install_legacy_storages(cuda)
    _install_layout_calls()
    _install_quantize_calls()
    _install_mixed_calls()
    _install_private_bindings()
    _install_sanitizer()
