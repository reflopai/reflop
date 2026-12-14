# SPDX-License-Identifier: Apache-2.0
"""Errors at Python entry points for CUDA features outside the run shim."""

from __future__ import annotations

from functools import wraps
from numbers import Integral

import torch
from torch.overrides import _get_current_function_mode_stack
from torch.utils._device import DeviceContext

from .device import BACKEND
from .errors import ReflopError

_GRAPH = "Use reflop.capture() or reflop.gcapture() to capture reFLOP work."
_STREAM = "Use torch.cuda.synchronize() to wait for queued work."
_MEMORY = "Use reflop.usage() for the server's recorded peak memory for your identity."
_RNG = "Use torch.cuda.manual_seed() to seed the session, or a CPU generator for local state."
_PROFILE = "Use CPU profiler activities on the Guest."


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


def _false_if_present(namespace, name):
    original = getattr(namespace, name, None)
    if original is not None:
        setattr(namespace, name, wraps(original)(lambda *args, **kwargs: False))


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


def _install_compile():
    original = torch.compile
    reject = _unavailable(
        "torch.compile", "Dynamo probes native CUDA in the Guest process.",
        "Run the model eagerly or use reflop.capture() for repeated steps.",
    )

    @wraps(original)
    def compile(model=None, *, disable=False, **kwargs):
        if not disable:
            reject()
        return original(model, disable=disable, **kwargs)

    torch.compile = compile
    if getattr(torch.compiler, "compile", None) is original:
        torch.compiler.compile = compile


def _install_memory(cuda, accelerator):
    feature = "The CUDA allocator state belongs to the Owner."
    _reject_calls(
        (cuda, cuda.memory),
        """
        mem_get_info get_per_process_memory_fraction set_per_process_memory_fraction
        empty_cache memory_allocated memory_reserved max_memory_allocated max_memory_reserved
        memory_cached max_memory_cached memory_stats memory_stats_as_nested_dict memory_summary
        memory_snapshot get_allocator_backend host_memory_stats host_memory_stats_as_nested_dict
        reset_accumulated_memory_stats reset_peak_memory_stats reset_max_memory_allocated reset_max_memory_cached
        reset_accumulated_host_memory_stats reset_peak_host_memory_stats
        caching_allocator_enable caching_allocator_disabled _dump_snapshot _record_memory_history _snapshot
        """,
        feature, _MEMORY,
    )
    # The generic API's existing cache/reset no-ops support libraries that
    # use them for optional cleanup. Explicit CUDA allocator calls above
    # request an operation on the logical CUDA device.
    _reject_calls(
        (accelerator, getattr(accelerator, "memory", None)),
        """
        get_memory_info memory_allocated memory_reserved max_memory_allocated max_memory_reserved memory_stats
        """,
        feature, _MEMORY, accelerator_only=True,
    )
    _reject_calls(
        (cuda,),
        "clock_rate temperature power_draw utilization memory_usage device_memory_used",
        "Physical GPU telemetry belongs to the Owner.", _MEMORY,
    )
    _reject_calls(
        (cuda, cuda.memory),
        "caching_allocator_alloc caching_allocator_delete change_current_allocator _get_current_allocator",
        "Native allocator pointers and libraries are local to a CUDA process.",
    )
    _reject_calls((cuda, cuda.memory), "use_mem_pool", feature, _MEMORY)
    # CPU-only PyTorch raises from the dummy base's __new__, before __init__.
    _reject_constructor(cuda.memory, "MemPool", "__new__", feature, _MEMORY)
    _reject_constructor(
        cuda.memory, "CUDAPluggableAllocator", "__init__",
        "Native allocator pointers and libraries are local to a CUDA process.",
    )


def _install_streams_and_graphs(cuda, accelerator):
    streams = "The reFLOP session does not expose native CUDA streams or events."
    for cls in ("Stream", "Event", "ExternalStream"):
        _reject_constructor(cuda, cls, "__new__", streams, _STREAM)
    _reject_calls((cuda,), "current_stream default_stream get_stream_from_external", streams, _STREAM)
    _reject_calls((accelerator,), "current_stream set_stream", streams, _STREAM, accelerator_only=True)
    # PyTorch uses stream(None) and set_stream(None) as no-ops, including
    # when it has no accelerator stream to restore.
    if hasattr(cuda, "StreamContext"):
        context_init = cuda.StreamContext.__init__
        reject_context = _unavailable("torch.cuda.stream", streams, _STREAM)

        @wraps(context_init)
        def init_context(self, stream):
            if stream is not None:
                reject_context()
            self.stream = None
            self.idx = -1
            self.src_prev_stream = self.dst_prev_stream = None

        cuda.StreamContext.__init__ = init_context
    set_stream = cuda.set_stream
    reject_set_stream = _unavailable("torch.cuda.set_stream", streams, _STREAM)

    @wraps(set_stream)
    def set_cuda_stream(stream):
        if stream is not None:
            reject_set_stream()

    cuda.set_stream = set_cuda_stream
    if hasattr(cuda.Event, "from_ipc_handle"):
        cuda.Event.from_ipc_handle = classmethod(
            _unavailable("torch.cuda.Event.from_ipc_handle", streams, _STREAM)
        )

    graphs = "Native CUDA graphs cannot capture work on the Owner."
    _reject_constructor(cuda, "CUDAGraph", "__new__", graphs, _GRAPH)
    _reject_constructor(cuda, "graph", "__init__", graphs, _GRAPH)
    _reject_constructor(accelerator, "Graph", "__new__", graphs, _GRAPH)
    _reject_calls((cuda, cuda.graphs), "graph_pool_handle make_graphed_callables", graphs, _GRAPH)
    # Graph capture in the worker is independent of a Guest CUDA stream.
    for namespace in (cuda, cuda.graphs):
        _false_if_present(namespace, "is_current_stream_capturing")
    _reject_calls(
        (cuda.graphs,),
        """
        register_graph_capture_end_hook register_graph_capture_start_hook register_graph_destroy_hook
        register_graph_instantiate_hook register_graph_replay_end_hook register_graph_replay_start_hook
        """,
        graphs, _GRAPH,
    )
    annotations = getattr(cuda, "graph_annotations", None)
    _reject_calls(
        (annotations,),
        "get_kernel_py_stacks mark_kernels clear_kernel_annotations dump_kernel_py_stacks get_kernel_annotations",
        graphs, _GRAPH,
    )
    _false_if_present(annotations, "is_available")


def _install_cuda_runtime_calls(cuda, accelerator):
    rng_names = "get_rng_state get_rng_state_all set_rng_state set_rng_state_all _get_rng_state_offset _set_rng_state_offset"
    rng_feature = "CUDA RNG state belongs to the Owner's generator."
    _reject_calls((cuda, cuda.random), rng_names, rng_feature, _RNG)
    _reject_calls(
        (getattr(accelerator, "random", None),), "get_rng_state get_rng_state_all",
        rng_feature, _RNG, accelerator_only=True,
    )
    _reject_calls(
        (cuda,),
        "ipc_collect current_blas_handle current_solver_handle cudart _sleep get_sync_debug_mode set_sync_debug_mode",
        "This operation requires a process-local CUDA runtime.",
    )
    _reject_calls(
        (cuda,), "_lazy_init",
        "This operation needs native CUDA initialization on the Guest.",
        'Use torch.cuda.init() for the logical device or modern factories such as torch.tensor(..., device="cuda").',
    )
    _reject_calls(
        (cuda.profiler,), "profile start stop cudart",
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
    green = getattr(cuda, "green_contexts", None)
    partition = "GPU partitioning is controlled by the Owner."
    for name in ("GreenContext", "SMPartition"):
        _reject_constructor(green, name, "__init__", partition)
    for name, method in (("GreenContext", "create"), ("SMPartition", "from_device")):
        cls = getattr(green, name, None)
        if cls is not None and hasattr(cls, method):
            reject = _unavailable(f"{green.__name__}.{name}.{method}", partition)
            setattr(cls, method, classmethod(reject))
    _false_if_present(green, "is_localization_supported")
    tunable = getattr(cuda, "tunable", None)
    _reject_calls(
        (tunable,),
        """
        enable get_results tuning_enable dynamic_dims_mask get_cublaslt_requested_algo_count get_max_tuning_duration
        get_max_tuning_iterations get_rotating_buffer_size get_validators record_untuned_enable record_untuned_is_enabled
        set_cublaslt_requested_algo_count set_filename set_max_tuning_duration set_max_tuning_iterations
        set_rotating_buffer_size set_numerical_check_tolerances wildcard_fallback_enable wildcard_fallback_is_enabled
        get_filename read_file tune_gemm_in_file mgpu_tune_gemm_in_file
        """,
        "The Guest cannot tune the Owner's CUDA kernels.",
    )
    for name in ("is_enabled", "tuning_is_enabled"):
        _false_if_present(tunable, name)


def _remote_device(device):
    if device is None or isinstance(device, Integral):
        return True
    if isinstance(device, torch.device):
        return device.type in ("cuda", BACKEND)
    return isinstance(device, str) and device.split(":", 1)[0] in ("cuda", BACKEND)


def _install_legacy_types(cuda):
    reject_type = _unavailable(
        "torch.set_default_tensor_type", "Legacy CUDA tensor types require local CUDA.",
        'Use torch.set_default_dtype() and torch.set_default_device("cuda").',
    )
    original = torch.set_default_tensor_type
    types = {}
    for dtype in ("BFloat16", "Bool", "Byte", "Char", "ComplexDouble", "ComplexFloat", "Double", "Float",
                  "Half", "Int", "Long", "Short"):
        name = f"{dtype}Tensor"
        cls = getattr(cuda, name, None)
        if cls is not None:
            types[f"torch.cuda.{name}"] = cls
        _reject_constructor(
            cuda, f"{dtype}Storage", "__new__",
            "Legacy CUDA storage requires local CUDA memory.",
            "Use dense tensors on the reFLOP device.",
        )

    @wraps(original)
    def set_default_tensor_type(t):
        if (isinstance(t, str) and t in types) or any(t is cls for cls in types.values()):
            reject_type()
        return original(t)

    torch.set_default_tensor_type = set_default_tensor_type


def _install_parallel_calls(cuda):
    parallel = torch.nn.parallel
    feature = "Use torch.nn.DataParallel for a single logical CUDA device, or move tensors explicitly."
    _reject_calls(
        (getattr(cuda, "comm", None), parallel.comm),
        "broadcast broadcast_coalesced gather scatter reduce_add reduce_add_coalesced",
        feature,
    )


def _install_layout_calls():
    def guard(original, api, layout):
        reject = _unavailable(api, f"reFLOP does not support {layout} tensors.", "Use CPU tensors for this operation.")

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
        "torch.nested.as_nested_tensor", "reFLOP does not support nested tensors.",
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

    profiler = torch.profiler.profile
    profiler_init = profiler.__init__
    reject_profiler = _unavailable(
        "torch.profiler.profile", "CUDA profiling cannot observe the Owner's GPU.", _PROFILE,
    )

    @wraps(profiler_init)
    def profile(self, *, activities=None, **kwargs):
        requested = torch.profiler.supported_activities() if activities is None else tuple(activities)
        cuda_activity = torch.profiler.ProfilerActivity.CUDA
        if any(cuda_activity in item if isinstance(item, dict) else item == cuda_activity for item in requested):
            reject_profiler()
        if activities is not None:
            activities = requested
        return profiler_init(self, activities=activities, **kwargs)

    profiler.__init__ = profile
    legacy = torch.autograd.profiler.profile
    legacy_init = legacy.__init__

    @wraps(legacy_init)
    def autograd_profile(self, enabled=True, **kwargs):
        if enabled and (kwargs.get("use_cuda") or kwargs.get("use_device") in ("cuda", BACKEND)):
            raise ReflopError(f"torch.autograd.profiler.profile is unsupported for reFLOP CUDA activity. {_PROFILE}")
        return legacy_init(self, enabled, **kwargs)

    legacy.__init__ = autograd_profile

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
    _install_compile()
    _install_memory(cuda, accelerator)
    _install_streams_and_graphs(cuda, accelerator)
    _install_cuda_runtime_calls(cuda, accelerator)
    _install_legacy_types(cuda)
    _install_parallel_calls(cuda)
    _install_layout_calls()
    _install_mixed_calls()
