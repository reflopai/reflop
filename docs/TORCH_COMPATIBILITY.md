# PyTorch compatibility limits under `reflop run`

`reflop run` maps CUDA tensor math to an Owner's device. Each remote tensor is a
client-side wrapper for data in a separate process or on a different machine.
The [Guest guide](GUEST_GUIDE.md#unmodified-cuda-scripts) describes the supported
shim APIs. This reference covers 459 entries from the compatibility review
for [issue #316](https://github.com/reflopai/reflop/issues/316), including
namespace aliases and PyTorch private bindings.

The calls below describe remote use. The shim raises `ReflopError` at
unsupported Python entry points it can identify before native CUDA runs.
The error names the API and gives a workaround where one exists. Proposals
in these lists would require additional work.

Unrelated CPU calls and Guest build queries retain PyTorch's behavior.
CUDA capture and tuning feature probes report false for the logical device.
Calls made directly through C++ extensions, private `torch._C` bindings
and native constructors that the shim cannot intercept can still report
PyTorch errors. APIs absent from the installed PyTorch version stay absent.
Guest pointers and code stay outside the
[reFLOP security boundary](PLAN.md#3-security-invariants-never-violate).

| Scope | Calls |
|---|---:|
| Correctness limits | 123 |
| Features that would require new Owner controls | 132 |
| Features that would add execution or transport cost | 122 |
| Native CUDA behavior that reFLOP cannot reproduce | 82 |

## Correctness limits

### CUDA checkpoint placement

Under `reflop run`, a CUDA string or `torch.device` passed directly as
`map_location` raises `ReflopError` before PyTorch reads the checkpoint.
A dictionary remap raises the same error when PyTorch encounters a saved
location that the dictionary maps to CUDA.
For a trusted checkpoint, load with `map_location="cpu"` and
`weights_only=True`, then apply the state dict and move the model to the
reFLOP device. PyTorch loads the file on the Guest.

PyTorch remaps serialized storage. Future dense checkpoint support would
need to preserve shared storage, views and object identity.

| PyTorch call |
|---|
| `torch.load(..., map_location='cuda')` |

### Default torch.compile on remote tensors

Under `reflop run`, enabled `torch.compile` raises `ReflopError` before
Dynamo saves CUDA RNG state or gathers CUDA device metrics. This applies
to CPU-only code in the same process, decorators, `torch.compiler.compile`
and `nn.Module.compile`. Use `disable=True` for eager execution or
`reflop.capture()` for repeated reFLOP steps.

A dedicated backend can lower supported captured PyTorch regions to validated reFLOP graphs on the Guest. Backend choice, graph breaks, fullgraph, dynamic guards, mutation and autograd matter. Keep unsupported regions explicit. Automatically replacing the requested Inductor backend changes its contract. Owner execution of generated code belongs in category 5.

| PyTorch call |
|---|
| `torch.compile(fn)(remote_tensor)` |
| `torch.compile [CUDA factory inside]` |

### DataLoader pinning hint

`DataLoader(..., pin_memory=True)` raises `ReflopError` at the start of
iteration. Set `pin_memory=False` to load batches from pageable Guest
memory. An opt-in pageable mode for CUDA scripts would affect reported
pin status and could skip custom batch pinning hooks. Actual CUDA-pinned
Guest pages require local CUDA.

| PyTorch call |
|---|
| `iter(torch.utils.data.DataLoader(..., pin_memory=True))` |

### CUDA property object

The shim raises `ReflopError` for `get_device_properties` and its private
binding where PyTorch provides it. Use `torch.cuda.get_device_name()` or
`torch.cuda.get_device_capability()` for supported queries. The native
property object contains additional fields, including the SM count, that
would need separate support.

| PyTorch call |
|---|
| `torch.cuda.get_device_properties` |
| `torch.cuda._get_device_properties` |

### Explicit CUDA Generator

The current protocol binds the worker's default generator. Independent native-style generators need per-session generator IDs, state/version checks, lifetime and checkpoint support, and integration with PyTorch's C++ Generator binding. A Python proxy or CPU generator fails native type, sequence or placement expectations. Never share the default RNG between pretend independent instances.

| PyTorch call |
|---|
| `torch.Generator(device='cuda')` |

### Runtime and build identity probes

Guest build predicates and worker availability answer different questions. Real worker build/library data can be reported as scoped metadata when the Owner exposes it. CPU shadow answers or substituting the worker build for Guest linkage can cause callers to choose unusable local code paths. Preserve the native build meaning and expose the worker view explicitly.

| PyTorch call |
|---|
| `torch.backends.cudnn.is_available` |
| `torch.backends.cuda.is_flash_attention_available` |
| `torch.backends.cudnn.version` |
| `torch.cuda.get_arch_list` |
| `torch.cuda.nccl.version` |
| `torch.cuda.get_gencode_flags` |
| `torch._C._cuda_getArchFlags` |
| `torch._C._cuda_getCompiledVersion` |
| `torch._C._cuda_getHipblasltVersion` |

### Per-tensor backend eligibility

These predicates depend on the actual tensors, shapes, strides, dtype, layout, runtime and policy. An enabled op or hardware version alone cannot answer. A reFLOP-scoped query must evaluate the same decision the worker will use, including fallback and numerical policy. A conservative False is safe but can select a different algorithm, and a remote exact query also costs time.

| PyTorch call |
|---|
| `torch.backends.cuda.can_use_flash_attention` |
| `torch.backends.cuda.can_use_cudnn_attention` |
| `torch.backends.cuda.can_use_efficient_attention` |
| `torch.backends.cudnn.is_acceptable` |

### CUDA Graph capture, replay, pools and hooks

reFLOP capture/gcapture can record and replay validated ops and the worker can build its own CUDA graph. A shim subset could offer capture state, replay, scoped pool tokens, generator registration and Guest-side lifecycle hooks. CUDA's stable addresses, external dependencies, pool reuse, in-place outputs and hook timing need separate guarantees. Keep native raw graph handles out of the API and retain validation before every replay.

| PyTorch call |
|---|
| `torch.cuda.CUDAGraph` |
| `torch.cuda.CUDAGraph.capture_begin` |
| `torch.cuda.CUDAGraph.capture_end` |
| `torch.cuda.CUDAGraph.replay` |
| `torch.cuda.graph` |
| `torch.cuda.graphs.CUDAGraph` |
| `torch.cuda.graphs.CUDAGraph.capture_begin` |
| `torch.cuda.graphs.CUDAGraph.capture_end` |
| `torch.cuda.graphs.CUDAGraph.replay` |
| `torch.cuda.graphs.graph` |
| `torch.cuda.graphs.is_current_stream_capturing` |
| `torch.cuda.graphs.make_graphed_callables` |
| `torch.cuda.is_current_stream_capturing` |
| `torch.cuda.make_graphed_callables` |
| `torch.cuda.graph_pool_handle` |
| `torch.cuda.graphs.graph_pool_handle` |
| `torch.accelerator.Graph` |
| `torch.cuda.CUDAGraph.capture_end_post` |
| `torch.cuda.CUDAGraph.capture_end_pre` |
| `torch.cuda.CUDAGraph.instantiate` |
| `torch.cuda.CUDAGraph.pool` |
| `torch.cuda.CUDAGraph.pools` |
| `torch.cuda.CUDAGraph.register_capture_end_hook` |
| `torch.cuda.CUDAGraph.register_capture_start_hook` |
| `torch.cuda.CUDAGraph.register_destroy_callback` |
| `torch.cuda.CUDAGraph.register_generator_state` |
| `torch.cuda.CUDAGraph.register_post_instantiate_hook` |
| `torch.cuda.CUDAGraph.register_replay_end_hook` |
| `torch.cuda.CUDAGraph.register_replay_start_hook` |
| `torch.cuda.CUDAGraph.reset` |
| `torch.cuda.CUDAGraph.retain_object` |
| `torch.cuda.graphs.CUDAGraph.capture_end_post` |
| `torch.cuda.graphs.CUDAGraph.capture_end_pre` |
| `torch.cuda.graphs.CUDAGraph.instantiate` |
| `torch.cuda.graphs.CUDAGraph.pool` |
| `torch.cuda.graphs.CUDAGraph.pools` |
| `torch.cuda.graphs.CUDAGraph.register_capture_end_hook` |
| `torch.cuda.graphs.CUDAGraph.register_capture_start_hook` |
| `torch.cuda.graphs.CUDAGraph.register_destroy_callback` |
| `torch.cuda.graphs.CUDAGraph.register_generator_state` |
| `torch.cuda.graphs.CUDAGraph.register_post_instantiate_hook` |
| `torch.cuda.graphs.CUDAGraph.register_replay_end_hook` |
| `torch.cuda.graphs.CUDAGraph.register_replay_start_hook` |
| `torch.cuda.graphs.CUDAGraph.reset` |
| `torch.cuda.graphs.CUDAGraph.retain_object` |
| `torch._C._cuda_isCurrentStreamCapturing` |
| `torch.cuda.graphs.register_graph_capture_end_hook` |
| `torch.cuda.graphs.register_graph_capture_start_hook` |
| `torch.cuda.graphs.register_graph_destroy_hook` |
| `torch.cuda.graphs.register_graph_instantiate_hook` |
| `torch.cuda.graphs.register_graph_replay_end_hook` |
| `torch.cuda.graphs.register_graph_replay_start_hook` |

### NVTX annotations

Guest-local markers can measure Python dispatch spans. Accurate Owner-side ranges need a separate mapping onto executed operations, which can be batched or replayed. Guest markers alone change which process and work the trace describes. Any labels crossing the wire must be bounded and scrubbed.

| PyTorch call |
|---|
| `torch.cuda.nvtx.range_pop` |
| `torch.cuda.nvtx.range_push` |
| `torch.cuda.nvtx.mark` |
| `torch.cuda.nvtx.range` |
| `torch.cuda.nvtx.range_end` |
| `torch.cuda.nvtx.range_start` |

### CUDA profiling and kernel annotations

Correlate a Guest trace with opt-in, session-scoped worker GPU timings. Guest-only traces miss GPU activity and Owner-only traces miss Guest Python stacks. Supporting the native combined timeline, schedule and annotation behavior requires clock correlation, provenance and an explicit trace schema. Returning raw worker stacks or driver diagnostics is a separate security decision.

| PyTorch call |
|---|
| `torch.profiler.profile(..., activities=[CPU, CUDA])` |
| `torch.autograd.profiler.profile(use_device='cuda')` |
| `torch.cuda.profiler.profile` |
| `torch.cuda.profiler.start` |
| `torch.cuda.profiler.stop` |
| `torch.cuda.graph_annotations.get_kernel_py_stacks` |
| `torch.cuda.graph_annotations.mark_kernels` |

### Legacy CUDA tensor constructors and defaults

The common dense factories can construct reFLOP tensors of equivalent dtype. Legacy classes, constructor overloads, default tensor-type behavior and class identity are observable. Offer an explicitly scoped compatibility path or point to modern factories and torch.set_default_device. Raw legacy storages are a different API.

| PyTorch call |
|---|
| `torch.cuda.FloatTensor` |
| `torch.set_default_tensor_type(torch.cuda.FloatTensor)` |
| `torch.cuda.BFloat16Tensor` |
| `torch.cuda.BoolTensor` |
| `torch.cuda.ByteTensor` |
| `torch.cuda.CharTensor` |
| `torch.cuda.DoubleTensor` |
| `torch.cuda.HalfTensor` |
| `torch.cuda.IntTensor` |
| `torch.cuda.LongTensor` |
| `torch.cuda.ShortTensor` |

### Sparse, nested and quantized layouts

Current FlopIR excludes these layouts. Full support requires a validated representation, alias and autograd rules, dtype/backend coverage, and resource accounting. A dense or dequantized stand-in changes layout, operators or numerical semantics. A native-CUDA-unsupported overload should still fail and ordinary CPU use should pass through.

| PyTorch call |
|---|
| `torch.sparse_coo_tensor` |
| `torch.nested.as_nested_tensor` |
| `torch.nested.nested_tensor` |
| `torch.quantize_per_tensor` |
| `torch.sparse_csr_tensor` |

### Conjugate views

The existing client records conjugation as conj_physical in a view chain. It deliberately reports is_conj False and rejects as_strided over a conjugated view because as_strided addresses base storage. Full compatibility needs lazy conjugate metadata and correct read, write, alias and bounds semantics. Changing the predicate or materializing a copy by itself breaks those semantics.

| PyTorch call |
|---|
| `torch.as_strided [conjugate view]` |
| `torch.is_conj [conjugate view]` |

### CUDA synchronization debugging

Translate a documented subset of sync-debug behavior to reFLOP waits and trace flushes. The Guest cannot observe every implicit synchronization in the Owner runtime through the same thread-local hooks. Keep the scope explicit so debug mode does not miss waits silently.

| PyTorch call |
|---|
| `torch.cuda.get_sync_debug_mode` |
| `torch.cuda.set_sync_debug_mode` |
| `torch._C._cuda_get_sync_debug_mode` |
| `torch._C._cuda_set_sync_debug_mode` |

### Private initialization and device bindings with a logical analogue

Public device selection, state and barriers can express some of these requests. Private CUDA bindings have version-specific native side effects, process/fork checks or native ordinal behavior. A Python alias can provide only a documented shim view, including valid logical ordinals and a real session barrier. A fake CUDA initialized flag is unsafe for callers that next enter PyTorch C++ CUDA.

| PyTorch call |
|---|
| `torch._C._cuda_exchangeDevice` |
| `torch._C._cuda_getDevice` |
| `torch._C._cuda_getDeviceCount` |
| `torch._C._cuda_hasPrimaryContext` |
| `torch._C._cuda_isInBadFork` |
| `torch._C._cuda_maybeExchangeDevice` |
| `torch._C._cuda_setDevice` |
| `torch._C._cuda_synchronize` |
| `torch.cuda._lazy_init` |

### CUDA status-to-error helpers

Mapping a known numeric success code and constructing a reFLOP diagnostic can work without initializing CUDA. Exact native exception type and CUDA runtime result interpretation depend on the binding version. Keep errors from remote execution in reFLOP's structured error path.

| PyTorch call |
|---|
| `torch.cuda.check_error` |
| `torch.cuda.CudaError` |
| `torch.cuda.profiler.check_error` |

### Graph annotation metadata

Keep Guest-side labels in a scoped graph object and map them to validated regions where possible. Native metadata describes CUDA kernel nodes and their launch stacks. A reFLOP graph ID is not a native kernel node, and remote traces cannot promise the same shape or stack fidelity.

| PyTorch call |
|---|
| `torch.cuda.graph_annotations.clear_kernel_annotations` |
| `torch.cuda.graph_annotations.dump_kernel_py_stacks` |
| `torch.cuda.graph_annotations.get_kernel_annotations` |
| `torch.cuda.graph_annotations.is_available` |

## Features that would require new Owner controls

### Device-wide memory queries

Native free/total memory or device memory used covers the whole physical GPU. A report can reveal other tenants' activity. Exact telemetry needs Owner authorization and a disclosure policy. A quota remaining or session-only number is useful with its own name and units.

| PyTorch call |
|---|
| `torch.cuda.mem_get_info` |
| `torch.cuda.memory.mem_get_info` |
| `torch.accelerator.get_memory_info` |
| `torch.accelerator.memory.get_memory_info` |
| `torch.cuda.device_memory_used` |

### Physical GPU telemetry

Driver activity, utilization, temperature, clocks and power are host-wide signals on a shared GPU. Accurate exposure needs an explicitly authorized Owner telemetry surface, rate limits and device scoping. Do not infer them from a reFLOP session's own usage.

| PyTorch call |
|---|
| `torch.cuda.memory_usage` |
| `torch.cuda.utilization` |
| `torch.cuda.temperature` |
| `torch.cuda.clock_rate` |
| `torch.cuda.power_draw` |

### Per-process memory fractions

The worker can apply or report a stricter session allocator limit bounded by the Owner's quotas and reservation policy. A Guest-controlled setter must never relax the effective cap or let pools evade accounting. Full hardware capacity and permitted quota can differ.

| PyTorch call |
|---|
| `torch.cuda.memory.set_per_process_memory_fraction` |
| `torch.cuda.set_per_process_memory_fraction` |
| `torch.cuda.get_per_process_memory_fraction` |
| `torch.cuda.memory.get_per_process_memory_fraction` |
| `torch._C._cuda_getMemoryFraction` |
| `torch._C._cuda_setMemoryFraction` |

### Allocator snapshots, histories, callbacks and state

Worker-local diagnostics can be offered after authorization, with bounded counters, synthetic IDs and redacted traces. Raw snapshots or native state can contain process addresses, stacks or paths. OOM notification can carry a structured event to a Guest callback, with distinct delivery timing. Full allocator checkpoint/pool restore needs validation, quota and lifetime checks. Worker pointers, native state objects, and Guest callbacks executing in the worker remain outside the boundary.

| PyTorch call |
|---|
| `torch.cuda.memory.memory_snapshot` |
| `torch.cuda.memory_snapshot` |
| `torch.cuda.memory._dump_snapshot` |
| `torch.cuda.memory._record_memory_history` |
| `torch.cuda.memory._snapshot` |
| `torch._C._cuda_allocationTraceback` |
| `torch._C._cuda_annotateMemory` |
| `torch._C._cuda_attach_out_of_memory_observer` |
| `torch._C._cuda_CUDAAllocator_AllocatorState` |
| `torch._C._cuda_getAllocator` |
| `torch._C._cuda_getCheckpointState` |
| `torch._C._cuda_getMemoryMetadata` |
| `torch._C._cuda_isHistoryEnabled` |
| `torch._C._cuda_memoryMetadataSupported` |
| `torch._C._cuda_memorySnapshot` |
| `torch._C._cuda_record_memory_history` |
| `torch._C._cuda_record_memory_history_legacy` |
| `torch._C._cuda_setCheckpointPoolState` |
| `torch._C._cuda_setMemoryMetadata` |

### Custom memory pool control using the default allocator

A restricted session-owned pool could be supported with opaque IDs, validated allocation lifetimes, donation rules and accounting for reserved bytes. Snapshot and live-allocation checks need redaction and bounded work. Guest-supplied allocator functions and raw pool pointers are category 5.

| PyTorch call |
|---|
| `torch.cuda.memory.MemPool` |
| `torch.cuda.memory.use_mem_pool` |
| `torch.cuda.MemPool` |
| `torch.cuda.use_mem_pool` |
| `torch.cuda.memory.MemPool.snapshot` |
| `torch.cuda.memory.MemPool.use_count` |
| `torch.cuda.MemPool.snapshot` |
| `torch.cuda.MemPool.use_count` |
| `torch._C._cuda_beginAllocateCurrentStreamToPool` |
| `torch._C._cuda_checkPoolLiveAllocations` |

### Allocator caching controls

A fixed session command could change or query its allocator policy. Disabling caching or allowing a Guest to hold or evict caches changes worker memory pressure and timing, so the Owner must bound the setting and account for allocations. This is a different operation from clearing only unused cache.

| PyTorch call |
|---|
| `torch.cuda.caching_allocator_enable` |
| `torch.cuda.memory.caching_allocator_enable` |
| `torch._C._cuda_cudaCachingAllocator_enable` |
| `torch._C._cuda_cudaCachingAllocator_is_enabled` |
| `torch.cuda.caching_allocator_disabled` |
| `torch.cuda.memory.caching_allocator_disabled` |

### Graph debug data and dumps

Only scoped, sanitized graph diagnostics can be exported. Native dumps can leak Owner addresses, trace metadata and filesystem paths. Write files on the Guest using the Guest's chosen path. Returning raw CUDA graph objects remains category 5.

| PyTorch call |
|---|
| `torch.cuda.CUDAGraph.debug_dump` |
| `torch.cuda.CUDAGraph.enable_debug_mode` |
| `torch.cuda.CUDAGraph.get_graph_data` |
| `torch.cuda.graphs.CUDAGraph.debug_dump` |
| `torch.cuda.graphs.CUDAGraph.enable_debug_mode` |
| `torch.cuda.graphs.CUDAGraph.get_graph_data` |

### Worker tuning and numerical controls

Expose only fixed, bounded settings and results for permitted worker operations. Tuning can hold the shared GPU, allocate workspace, alter algorithm choice or relax numerical checks. Enforce Owner quotas and numerical policy even when the Guest requests different settings. A reFLOP-specific command would need Owner approval and tests for cancel/recovery. Raw library control remains process-local.

| PyTorch call |
|---|
| `torch.cuda.tunable.enable` |
| `torch.cuda.tunable.get_results` |
| `torch.cuda.tunable.is_enabled` |
| `torch.cuda.tunable.tuning_enable` |
| `torch.cuda.tunable.tuning_is_enabled` |
| `torch._C._cuda_get_conv_benchmark_empty_cache` |
| `torch._C._cuda_get_cudnn_benchmark_limit` |
| `torch._C._cuda_getCublasLtWorkspaceSize` |
| `torch._C._cuda_getCublasWorkspaceSize` |
| `torch._C._cuda_resetCublasLtWorkspaceSize` |
| `torch._C._cuda_resetCublasWorkspaceSize` |
| `torch._C._cuda_set_cudnn_benchmark_limit` |
| `torch._C._cuda_setCublasLtWorkspaceSize` |
| `torch._C._cuda_setCublasWorkspaceSize` |
| `torch._C._cuda_tunableop_clear_all` |
| `torch._C._cuda_tunableop_enable` |
| `torch._C._cuda_tunableop_get_cublaslt_requested_algo_count` |
| `torch._C._cuda_tunableop_get_filename` |
| `torch._C._cuda_tunableop_get_max_tuning_duration` |
| `torch._C._cuda_tunableop_get_max_tuning_iterations` |
| `torch._C._cuda_tunableop_get_results` |
| `torch._C._cuda_tunableop_get_validators` |
| `torch._C._cuda_tunableop_is_enabled` |
| `torch._C._cuda_tunableop_pop_dynamic_dims_mask` |
| `torch._C._cuda_tunableop_push_dynamic_dims_mask` |
| `torch._C._cuda_tunableop_set_cublaslt_requested_algo_count` |
| `torch._C._cuda_tunableop_set_max_tuning_duration` |
| `torch._C._cuda_tunableop_set_max_tuning_iterations` |
| `torch._C._cuda_tunableop_set_numerical_check_tolerances` |
| `torch._C._cuda_tunableop_tuning_enable` |
| `torch._C._cuda_tunableop_tuning_is_enabled` |
| `torch._C._cuda_tunableop_wildcard_fallback_enable` |
| `torch._C._cuda_tunableop_wildcard_fallback_is_enabled` |
| `torch.cuda.tunable.dynamic_dims_mask` |
| `torch.cuda.tunable.get_cublaslt_requested_algo_count` |
| `torch.cuda.tunable.get_max_tuning_duration` |
| `torch.cuda.tunable.get_max_tuning_iterations` |
| `torch.cuda.tunable.get_rotating_buffer_size` |
| `torch.cuda.tunable.get_validators` |
| `torch.cuda.tunable.record_untuned_enable` |
| `torch.cuda.tunable.record_untuned_is_enabled` |
| `torch.cuda.tunable.set_cublaslt_requested_algo_count` |
| `torch.cuda.tunable.set_filename` |
| `torch.cuda.tunable.set_max_tuning_duration` |
| `torch.cuda.tunable.set_max_tuning_iterations` |
| `torch.cuda.tunable.set_numerical_check_tolerances` |
| `torch.cuda.tunable.set_rotating_buffer_size` |
| `torch.cuda.tunable.wildcard_fallback_enable` |
| `torch.cuda.tunable.wildcard_fallback_is_enabled` |

### Tuning buffers and file-backed tuning

For tuning buffers, validate sizes against Owner budgets. For file operations and configuration, resolve Guest paths on the Guest and send strictly bounded, validated tuning records only if the protocol and Owner allow them. Never pass a Guest path to the worker or accept arbitrary algorithm settings. The multi-GPU tuning command has an additional device boundary.

| PyTorch call |
|---|
| `torch._C._cuda_tunableop_get_rotating_buffer_size` |
| `torch._C._cuda_tunableop_read_file` |
| `torch._C._cuda_tunableop_set_filename` |
| `torch._C._cuda_tunableop_set_rotating_buffer_size` |
| `torch.cuda.tunable.get_filename` |
| `torch.cuda.tunable.read_file` |
| `torch.cuda.tunable.tune_gemm_in_file` |

### Device sleep

A fixed, tightly bounded test-only command could run in the authorized worker. Arbitrary delays would consume shared GPU time and can undermine execution deadlines, especially when kernels cannot be interrupted. Keep it outside production compatibility unless the Owner approves a metered diagnostic.

| PyTorch call |
|---|
| `torch._C._cuda_sleep` |
| `torch.cuda._sleep` |

### Green contexts and SM partitioning

These calls affect execution-resource assignment on a shared GPU. An Owner could authorize preallocated partitions and expose session-scoped context IDs and truthful capability queries. Guest-controlled arbitrary resource partitioning, raw context objects and unrestricted context switches exceed the current trust boundary. CUDA/version support also gates this feature.

| PyTorch call |
|---|
| `torch.cuda.green_contexts.GreenContext` |
| `torch.cuda.green_contexts.GreenContext.create` |
| `torch.cuda.green_contexts.GreenContext.max_workqueue_concurrency` |
| `torch.cuda.green_contexts.GreenContext.pop_context` |
| `torch.cuda.green_contexts.GreenContext.set_context` |
| `torch.cuda.green_contexts.GreenContext.split` |
| `torch.cuda.green_contexts.GreenContext.Stream` |
| `torch.cuda.green_contexts.is_localization_supported` |
| `torch.cuda.green_contexts.SMPartition.from_device` |
| `torch.cuda.green_contexts.SMPartition.split` |
| `torch.cuda.GreenContext` |
| `torch.cuda.GreenContext.create` |
| `torch.cuda.GreenContext.max_workqueue_concurrency` |
| `torch.cuda.GreenContext.pop_context` |
| `torch.cuda.GreenContext.set_context` |
| `torch.cuda.GreenContext.split` |
| `torch.cuda.GreenContext.Stream` |

## Features that would add execution or transport cost

### Empty unused allocator cache

A worker can clear its own unused blocks through a dedicated session call. Pending work and graph pool ownership must stay consistent. A faithful call needs an RPC, can interrupt batching and can make later allocations more expensive.

| PyTorch call |
|---|
| `torch.cuda.empty_cache()` |
| `torch.cuda.memory.empty_cache` |
| `torch._C._cuda_emptyCache` |

### Session allocator counters and resets

The worker already samples allocated/reserved bytes for Owner status. Per-session counters, peaks, resets, host counters and allocator-backend queries need an ordered worker endpoint. Preserve the distinction between allocated, reserved, peak and cumulative values. Query/reset boundaries add control traffic and may need to submit queued work. Strip addresses and avoid using device-wide telemetry to fill gaps.

| PyTorch call |
|---|
| `torch.cuda.max_memory_allocated` |
| `torch.cuda.memory.max_memory_allocated` |
| `torch.cuda.memory.memory_allocated` |
| `torch.cuda.memory_allocated()` |
| `torch.cuda.max_memory_reserved` |
| `torch.cuda.memory.max_memory_reserved` |
| `torch.cuda.memory.memory_reserved` |
| `torch.cuda.memory.memory_stats` |
| `torch.cuda.memory.memory_summary` |
| `torch.cuda.memory.reset_peak_memory_stats` |
| `torch.cuda.memory_reserved` |
| `torch.cuda.memory_stats` |
| `torch.cuda.memory_summary` |
| `torch.cuda.reset_peak_memory_stats` |
| `torch.accelerator.max_memory_allocated` |
| `torch.accelerator.memory.max_memory_allocated` |
| `torch.accelerator.memory.memory_allocated` |
| `torch.accelerator.memory_allocated` |
| `torch.accelerator.max_memory_reserved` |
| `torch.accelerator.memory.max_memory_reserved` |
| `torch.accelerator.memory.memory_reserved` |
| `torch.accelerator.memory.memory_stats` |
| `torch.accelerator.memory_reserved` |
| `torch.accelerator.memory_stats` |
| `torch.cuda.memory.reset_accumulated_memory_stats` |
| `torch.cuda.memory.reset_max_memory_allocated` |
| `torch.cuda.reset_accumulated_memory_stats` |
| `torch.cuda.reset_max_memory_allocated` |
| `torch.cuda.max_memory_cached` |
| `torch.cuda.memory.max_memory_cached` |
| `torch.cuda.memory.memory_cached` |
| `torch.cuda.memory.memory_stats_as_nested_dict` |
| `torch.cuda.memory.reset_max_memory_cached` |
| `torch.cuda.memory_cached` |
| `torch.cuda.memory_stats_as_nested_dict` |
| `torch.cuda.reset_max_memory_cached` |
| `torch.cuda.get_allocator_backend` |
| `torch.cuda.host_memory_stats` |
| `torch.cuda.host_memory_stats_as_nested_dict` |
| `torch.cuda.memory.get_allocator_backend` |
| `torch.cuda.memory.host_memory_stats` |
| `torch.cuda.memory.host_memory_stats_as_nested_dict` |
| `torch._C._cuda_getAllocatorBackend` |
| `torch._C._cuda_hostMemoryStats` |
| `torch._C._cuda_memoryStats` |
| `torch._C._cuda_resetAccumulatedHostMemoryStats` |
| `torch._C._cuda_resetAccumulatedMemoryStats` |
| `torch._C._cuda_resetPeakHostMemoryStats` |
| `torch._C._cuda_resetPeakMemoryStats` |
| `torch.cuda.memory.caching_allocator_delete` |
| `torch.cuda.memory.CUDAPluggableAllocator` |
| `torch.cuda.memory.reset_accumulated_host_memory_stats` |
| `torch.cuda.memory.reset_peak_host_memory_stats` |
| `torch.cuda.reset_accumulated_host_memory_stats` |
| `torch.cuda.reset_peak_host_memory_stats` |

### Session streams and events

`torch.cuda.Stream` and `torch.cuda.Event` raise `ReflopError` under the
shim. Use `torch.cuda.synchronize()` to wait for submitted reFLOP work.
PyTorch's generic `torch.Stream` and `torch.Event` keep their native type
identity. Passing `device="cuda"` to those constructors bypasses the shim
and can create an unusable local object or raise a native CUDA error.

Real worker streams, event timestamps and dependency markers could preserve ordering, query and timing for work submitted through the shim. Keep stream/current-stream state per thread and events per session, submit queued work before its markers, and retain allocations used on side streams. Measurements must use worker events. Dependency tracking, flushes and RPCs cost latency and can limit batching. Native pointer or IPC forms are category 5.

| PyTorch call |
|---|
| `torch.cuda.Event` |
| `torch.cuda.Event.elapsed_time` |
| `torch.cuda.Event.record` |
| `torch.cuda.streams.Event` |
| `torch.cuda.streams.Event.elapsed_time` |
| `torch.cuda.streams.Event.record` |
| `torch.cuda.current_stream` |
| `torch.cuda.Event.synchronize` |
| `torch.cuda.stream` |
| `torch.cuda.Stream` |
| `torch.cuda.Stream.synchronize` |
| `torch.cuda.streams.Event.synchronize` |
| `torch.cuda.streams.Stream` |
| `torch.cuda.streams.Stream.synchronize` |
| `torch.cuda.Stream.record_event` |
| `torch.cuda.streams.Stream.record_event` |
| `torch.Tensor.record_stream` |
| `torch.cuda.default_stream` |
| `torch.cuda.Event.query` |
| `torch.cuda.Event.wait` |
| `torch.cuda.set_stream` |
| `torch.cuda.Stream.wait_event` |
| `torch.cuda.Stream.wait_stream` |
| `torch.cuda.streams.Event.query` |
| `torch.cuda.streams.Event.wait` |
| `torch.cuda.streams.Stream.wait_event` |
| `torch.cuda.streams.Stream.wait_stream` |
| `torch.Event(device='cuda')` |
| `torch.Stream(device='cuda')` |
| `torch.accelerator.current_stream` |
| `torch.cuda.Stream.query` |
| `torch.cuda.StreamContext` |
| `torch.cuda.streams.Stream.query` |
| `torch.accelerator.set_stream` |
| `torch._C._cuda_getCurrentStream` |
| `torch._C._cuda_getDefaultStream` |
| `torch._C._cuda_setStream` |

### Current worker RNG state

State get/set and offset need an ordered worker operation so queued random nodes land on the correct side of the boundary. CUDA state must be device/runtime compatible. Validate bytes into a scratch generator before committing and coordinate recovery/checkpoints. A one-device all form uses a one-element list. The worker already has validated checkpoint RNG machinery. Each explicit query or mutation can cost a flush and RPC.

| PyTorch call |
|---|
| `torch.cuda.get_rng_state` |
| `torch.cuda.get_rng_state_all()` |
| `torch.cuda.random.get_rng_state` |
| `torch.cuda.random.get_rng_state_all` |
| `torch.cuda.random.set_rng_state` |
| `torch.cuda.random.set_rng_state_all` |
| `torch.cuda.set_rng_state` |
| `torch.cuda.set_rng_state_all` |
| `torch.accelerator.random.get_rng_state` |
| `torch.accelerator.random.get_rng_state_all` |
| `torch.cuda._get_rng_state_offset` |

### torch.compile with backend=eager

The shim rejects enabled compilation with any backend, including
`backend="eager"`. PyTorch's eager backend still starts Dynamo.

Keep Dynamo capture and execute its FX program on the Guest through ordinary reFLOP dispatch. Make factory-device mapping visible to tracing and represent unsupported breaks correctly. This can preserve eager operator behavior, with tracing overhead and no promised compilation speedup. Scope support to exercised graphs.

| PyTorch call |
|---|
| `torch.compile [eager with CUDA factory inside]` |
| `torch.compile [eager]` |

### Single-device parallel data movement

Scatter, gather and broadcast have feasible one-device cases via supported tensor operations, with correct views, strides, gradient routing, and replication aliasing. Crossing CPU and the Owner requires tensor transfers and possibly synchronization. Invalid additional devices need a reFLOP error. Real multi-device collective forms are category 5.

| PyTorch call |
|---|
| `torch.cuda.comm.scatter` |
| `torch.nn.parallel.comm.scatter` |
| `torch.nn.parallel.gather` |
| `torch.nn.parallel.replicate` |
| `torch.nn.parallel.scatter` |
| `torch.cuda.comm.broadcast` |
| `torch.cuda.comm.gather` |
| `torch.nn.parallel.comm.broadcast` |
| `torch.nn.parallel.comm.gather` |
| `torch.cuda.comm.broadcast_coalesced` |
| `torch.nn.parallel.comm.broadcast_coalesced` |

### Clearing worker cuBLAS workspaces

A session-scoped maintenance operation could clear that worker’s disposable workspaces after checking in-flight work. It needs a control call and may cause workspace reallocation. The literal private binding remains a local CUDA binding.

| PyTorch call |
|---|
| `torch._C._cuda_clearCublasWorkspaces` |

### Reset worker host allocator counters

Ordered calls could reset the worker’s cumulative and peak host-memory counters. These are worker staging allocations. They do not measure CUDA-pinned memory in the Guest. Reset boundaries require worker control traffic.

| PyTorch call |
|---|
| `torch._C._cuda_record_untuned_enable` |
| `torch._C._cuda_record_untuned_is_enabled` |

## Native CUDA behavior that reFLOP cannot reproduce

### NCCL process groups and collectives

NCCL needs real device-backed ranks, communicator state and a peer data path. The shim exports one logical device and v1 has no collective ops or worker peer networking. Returning a fake communicator or doing a local passthrough would fail the required protocol and synchronization semantics. Supporting actual NCCL ranks needs a distinct distributed architecture.

| PyTorch call |
|---|
| `torch.distributed.init_process_group('nccl', ...)` |
| `torch.cuda.nccl.all_reduce` |
| `torch.cuda.nccl.broadcast` |
| `torch.cuda.nccl.all_gather` |
| `torch.cuda.nccl.reduce` |
| `torch.cuda.nccl.reduce_scatter` |
| `torch.cuda.nccl.init_rank` |
| `torch.cuda.nccl.unique_id` |

### Actual CUDA-pinned Guest memory

CUDA host pinning registers Guest memory with its CUDA driver. The Owner GPU cannot DMA directly from Guest pages across the transport. On a CUDA-less Guest these explicit APIs must error, and tensors already on the remote device cannot be pinned as CPU buffers. If supported, preserve a clearly local CUDA pinning path for genuine local CUDA callers.

| PyTorch call |
|---|
| `torch.empty [pin_memory=True]` |
| `torch.Tensor.pin_memory()` |
| `torch.Tensor.pin_memory(device='cuda')` |

### DLPack and raw tensor addresses

A remote tensor has no Guest CUDA storage or usable address. DLPack describes shareable local memory and lifetime. A CPU download or an upload is a distinct copy API. Returning a CUDA DLPack device or a fake data_ptr would tell native consumers to dereference memory they do not own.
reFLOP tensors raise `ReflopError` for pointer and DLPack access. Move the
tensor to the CPU before exporting or sharing it.

| PyTorch call |
|---|
| `torch.from_dlpack` |
| `torch.Tensor.data_ptr` |
| `torch.Tensor.__dlpack_device__` |

### External CUDA stream pointers

These calls import or use a native stream allocated in the calling process or a cooperating library. The remote worker cannot use that address or observe external stream work. Reuse an ordinary session stream API for reFLOP-managed work.

| PyTorch call |
|---|
| `torch.cuda.ExternalStream.synchronize` |
| `torch.cuda.streams.ExternalStream.synchronize` |
| `torch.cuda.ExternalStream` |
| `torch.cuda.ExternalStream.query` |
| `torch.cuda.ExternalStream.record_event` |
| `torch.cuda.ExternalStream.wait_event` |
| `torch.cuda.ExternalStream.wait_stream` |
| `torch.cuda.get_stream_from_external` |
| `torch.cuda.streams.ExternalStream` |
| `torch.cuda.streams.ExternalStream.query` |
| `torch.cuda.streams.ExternalStream.record_event` |
| `torch.cuda.streams.ExternalStream.wait_event` |
| `torch.cuda.streams.ExternalStream.wait_stream` |
| `torch._C._cuda_getCurrentRawStream` |
| `torch._C._cuda_getStreamFromExternal` |

### Legacy CUDA Storage classes

Native typed storages expose addressable backing memory and storage behavior. A reFLOP tensor owns a graph value or remote handle. A CPU storage or a dummy CUDA storage cannot preserve device, sharing and mutation behavior.

| PyTorch call |
|---|
| `torch.cuda.BFloat16Storage` |
| `torch.cuda.BoolStorage` |
| `torch.cuda.ByteStorage` |
| `torch.cuda.CharStorage` |
| `torch.cuda.ComplexDoubleStorage` |
| `torch.cuda.ComplexFloatStorage` |
| `torch.cuda.DoubleStorage` |
| `torch.cuda.FloatStorage` |
| `torch.cuda.HalfStorage` |
| `torch.cuda.IntStorage` |
| `torch.cuda.LongStorage` |
| `torch.cuda.ShortStorage` |

### Raw CUDA graph and executable handles

These handles refer to native objects in the worker process. Passing the number back would not make the object callable on the Guest. There is no safe way to accept native handle injection or mutation under FlopIR validation.

| PyTorch call |
|---|
| `torch.cuda.CUDAGraph.raw_cuda_graph` |
| `torch.cuda.CUDAGraph.raw_cuda_graph_exec` |
| `torch.cuda.graphs.CUDAGraph.raw_cuda_graph` |
| `torch.cuda.graphs.CUDAGraph.raw_cuda_graph_exec` |

### CUDA runtime and library handles

cudart and cuBLAS/cuSOLVER handles refer to process-local runtime objects. The Guest cannot use the worker's objects through its local extensions. A separate whitelist operator can offer a computation whose inputs and results are data.

| PyTorch call |
|---|
| `torch.cuda.cudart` |
| `torch.cuda.current_blas_handle` |
| `torch._C._cuda_getCurrentBlasHandle` |
| `torch._C._cuda_getCurrentSolverHandle` |
| `torch.cuda.current_solver_handle` |
| `torch.cuda.profiler.cudart` |

### CUDA IPC

Native CUDA event and allocation IPC requires compatible processes using the same CUDA host and driver. The Guest and Owner have separate address spaces and may be on different hosts. A reFLOP session capability can represent ownership but cannot serve as CUDA IPC.

| PyTorch call |
|---|
| `torch.cuda.ipc_collect` |
| `torch._C._cuda_ipc_collect` |
| `torch.cuda.Event.from_ipc_handle` |
| `torch.cuda.Event.ipc_handle` |
| `torch.cuda.streams.Event.from_ipc_handle` |
| `torch.cuda.streams.Event.ipc_handle` |

### Raw allocations and pluggable CUDA allocators

Raw alloc/free and allocator access return or consume process-local addresses and objects. User-provided allocator code or shared libraries on the Owner violate I1. Remote tensors and scoped pool IDs can represent allocations without accepting raw native pointers.

| PyTorch call |
|---|
| `torch.cuda.caching_allocator_alloc` |
| `torch.cuda.memory.caching_allocator_alloc` |
| `torch._C._cuda_changeCurrentAllocator` |
| `torch._C._cuda_cudaCachingAllocator_raw_alloc` |
| `torch._C._cuda_cudaCachingAllocator_raw_delete` |
| `torch._C._cuda_cudaHostAllocator` |
| `torch._C._cuda_customAllocator` |
| `torch.cuda.caching_allocator_delete` |
| `torch.cuda.change_current_allocator` |
| `torch.cuda.CUDAPluggableAllocator` |
| `torch.cuda.memory.change_current_allocator` |

### Native initialization and the misspelled binding

torch._C._cuda_init initializes CUDA in the calling process and cannot make the Owner's runtime local. The spelling torch._C.cuda_init was absent in both builds in issue 316. Leave the typo as an upstream AttributeError. Reflop can guide callers of public torch.cuda.init through logical session initialization.

| PyTorch call |
|---|
| `torch._C._cuda_init()` |
| `torch._C.cuda_init()` |

### Jiterator and compiled kernels

These APIs compile caller-provided device code and launch it. I1 forbids executing that code or its compiled output on the Owner. A preapproved operation implemented in the worker and registered in the opset is a separate feature.

| PyTorch call |
|---|
| `torch._C._cuda_jiterator_compile_and_launch_kernel` |
| `torch.cuda.jiterator._create_jit_fn` |
| `torch.cuda.jiterator._create_multi_output_jit_fn` |

### Native CUDA sanitizer

The sanitizer instruments native dispatch, stream events and allocator behavior inside the CUDA process. A Guest cannot install that instrumentation into a remote worker. An Owner diagnostic build or a reFLOP-native dependency checker could detect a narrower class of issues.

| PyTorch call |
|---|
| `torch.cuda._sanitizer.enable_cuda_sanitizer` |

### GPUDirect Storage I/O

GDS registers native CUDA storage and needs GPU-local file handles. The Guest's files are across the transport and I7 forbids Guest-chosen Owner paths. A validated Dataset, TensorPack or upload represents data transfer, with different sharing and I/O semantics.

| PyTorch call |
|---|
| `torch.cuda.gds.gds_deregister_buffer` |
| `torch.cuda.gds.gds_register_buffer` |
| `torch.cuda.gds.GdsFile` |
| `torch.cuda.gds.GdsFile.deregister_handle` |
| `torch.cuda.gds.GdsFile.load_storage` |
| `torch.cuda.gds.GdsFile.register_handle` |
| `torch.cuda.gds.GdsFile.save_storage` |

### Multi-GPU TunableOp

The call sweeps multiple real GPU ordinals and uses native worker processes and file coordination. This shim exposes one logical CUDA ordinal, and the worker has no multi-GPU tuning control. The single-device tuning subset has a separate category.

| PyTorch call |
|---|
| `torch.cuda.tunable.mgpu_tune_gemm_in_file` |
