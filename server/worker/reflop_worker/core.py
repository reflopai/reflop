# SPDX-License-Identifier: Apache-2.0
"""Request handling for one session. Used by the worker process and,
in-process, by the client's test backend."""

from __future__ import annotations

import collections
import contextlib
import os
import time

import torch

from . import allocator, cost, dtypes, generators, memdebug, natives, rewrites
from ._pb import capabilities_pb2 as kpb
from ._pb import compute_pb2 as cpb
from ._pb import graph_pb2 as gpb
from ._pb import worker_pb2 as wpb
from .checkpoint import RNG_CPU_KEY, RNG_CUDA_KEY, RNG_GEN_PREFIX, Writer
from .cost import analyze, input_bytes
from .datasets import open_dataset
from .errors import FatalError, ReflopError
from .execute import Executor, graph_hash, oom_message, tensor_from_bytes
from .generators import Generators
from .gpuwatch import GpuWatch
from .graph import Builder
from .green import GreenContexts, Refused
from .handles import HandleTable, check_new
from .hostwait import HostWait
from .memdebug import MemoryDebug
from .meta import infer
from .ops_generated import OPS
from .profiling import Profiling
from .safetensors import MAX_HEADER, RESERVED, SafetensorsError, flat, parse_header, resolved
from .tuning import LoadFile, Tuning
from .uploads import DeviceStream, Hasher, streams_to_device

_S = cpb.SessionRuntime
# Tags waiting for their execute, and for their upload (ADR-169): one for
# each request reflopd can hold (held.go maxHeldRequests), and at most
# TAG_ENTRIES_PENDING sites, pools and green contexts in all.
TAGS_PENDING = 4096
TAG_ENTRIES_PENDING = 1 << 22
# About what a validated program keeps in host RAM: per node, per tensor meta
# (inputs and node outputs), and per byte of its encoded graph (ADR-202).
NODE_BYTES, META_BYTES, SOURCE_FACTOR = 700, 850, 34
# The programs a session keeps validated may use a quarter of the worker's
# host RAM budget, and at least this much.
MIN_PROGRAM_BUDGET = 256 << 20
TUNING_OPS = frozenset({_S.OP_SET_TUNING, _S.OP_GET_TUNING, _S.OP_GET_TUNABLEOP_RESULTS, _S.OP_READ_TUNABLEOP_RESULTS,
                        _S.OP_CLEAR_TUNABLEOP_RESULTS})
GREEN_OPS = frozenset({_S.OP_GREEN_CONTEXT_INFO, _S.OP_CREATE_GREEN_CONTEXT, _S.OP_SM_PARTITIONS,
                       _S.OP_RELEASE_GREEN_CONTEXTS})


def _entries(t: cpb.Tags) -> int:
    return len(t.sites) + len(t.pools) + len(t.contexts)


# Tier 2 capability keys and how to detect them on a device.
CAPABILITY_KEYS = ("linalg", "complex", "fp8", "rnn_fused", "ctc", "cdist_backward", "fused_attention",
                   "rnn_sequence")


def torch_device(d: gpb.Device) -> torch.device:
    if d.kind == gpb.DEVICE_CUDA:
        return torch.device("cuda", d.index)
    return torch.device("cpu")


def sandboxed_device(d: gpb.Device) -> torch.device:
    """The device a worker that reflopd started opens. reflopd shows such a worker only its own card
    (CUDA_VISIBLE_DEVICES is that card's UUID), which CUDA numbers 0 whatever the card's index on the Owner's
    machine. d keeps that index: it is the device the Guest names, and requests are checked against it."""
    if d.kind == gpb.DEVICE_CUDA:
        return torch.device("cuda", 0)
    return torch.device("cpu")


def detect_capabilities(device: torch.device, allowed: set[str] | None) -> list[str]:
    # timed_execute and guarded_capture (reflop.guard, the fence and
    # GuardsPassed, ADR-124) are not Tier 2 groups: always understood.
    # session_runtime: SessionRuntime, the allocator and RNG state (ADR-158).
    # session_events: its timing event ops (ADR-160).
    # session_allocator: its memory fraction, caching, mem_get_info and sleep ops (ADR-167).
    # session_tuning: its TunableOp, workspace and cuDNN benchmark limit ops (ADR-168).
    # session_memory: allocator history, snapshots and memory pools, and the
    # sites and pools of executes, uploads and frees (ADR-169).
    # session_green_contexts: CUDA green contexts and SM partitions, and the
    # contexts of an execute's nodes (ADR-170); GreenInfo says what the
    # driver supports.
    # session_generators: explicit generators (graph Arg.generator, OP_GENERATOR, ADR-171).
    # session_profiler: the worker's kernels for the Guest's profiler (ADR-173).
    caps = {"linalg", "complex", "ctc", "cdist_backward", "timed_execute", "rnn_sequence", "guarded_capture",
            "session_runtime", "session_events", "session_allocator", "session_tuning", "session_memory",
            "session_green_contexts", "session_generators", "session_profiler"}
    if device.type == "cuda":
        caps.add("rnn_fused")  # the _thnn_fused_* cells have CUDA kernels only
        major, minor = torch.cuda.get_device_capability(device)
        if (major, minor) >= (8, 9):
            caps.add("fp8")
        if allowed is None or "fused_attention" in allowed:
            natives.CUDA_FUSED.update(probe_fused_attention(device))
            if any(natives.CUDA_FUSED.values()):
                caps.add("fused_attention")
                # What reflop.sdpa runs, for can_use_*_attention (ADR-172):
                # strings, which older clients ignore.
                if natives.CUDA_FUSED.get("flash"):
                    caps.add("sdpa_flash")
                for dt in natives.CUDA_FUSED.get("efficient", ()):
                    caps.add("sdpa_efficient_" + str(dt).removeprefix("torch."))
    keep = set()
    for c in caps:
        if c in CAPABILITY_KEYS and allowed is not None and c not in allowed:
            continue
        keep.add(c)
    return sorted(keep)


def probe_fused_attention(device: torch.device) -> dict:
    """Whether PyTorch's own checks let this GPU run the flash and efficient
    attention kernels for reflop.sdpa (ADR-071), on tiny worker-made tensors
    before any Guest input. Flash needs float16 and bfloat16. Efficient is
    probed per dtype: before sm_80 it has no bfloat16 build (GH#235)."""
    from torch.backends.cuda import SDPAParams, can_use_efficient_attention, can_use_flash_attention

    def ok(fn, dt):
        t = torch.zeros(1, 1, 8, 64, device=device, dtype=dt)
        return bool(fn(SDPAParams(t, t, t, None, 0.0, False, False), False))

    return {"flash": ok(can_use_flash_attention, torch.float16) and ok(can_use_flash_attention, torch.bfloat16),
            "efficient": frozenset(dt for dt in (torch.float32, torch.float16, torch.bfloat16)
                                   if ok(can_use_efficient_attention, dt))}


_COMPOSITE_KEYS = None


def has_kernel(op, device: torch.device) -> bool:
    """Whether this PyTorch build can run the op on the device (some ops,
    e.g. _thnn_fused_lstm_cell, exist only as CUDA kernels)."""
    global _COMPOSITE_KEYS
    if not hasattr(op.fn, "has_kernel_for_dispatch_key"):
        return True  # reflop-native
    K = torch._C.DispatchKey
    if _COMPOSITE_KEYS is None:
        _COMPOSITE_KEYS = [K.CompositeExplicitAutograd, K.CompositeImplicitAutograd,
                           K.CompositeExplicitAutogradNonFunctional]
    key = K.CUDA if device.type == "cuda" else K.CPU
    return op.fn.has_kernel_for_dispatch_key(key) or any(op.fn.has_kernel_for_dispatch_key(k) for k in _COMPOSITE_KEYS)


def enabled_ops(device: torch.device, caps: list[str], requested: list[int] | None) -> list[int]:
    """requested: the operators reflopd allows, or None for no restriction
    (the device probe). An empty list allows none."""
    dev = device.type
    req = None if requested is None else set(requested)
    out = []
    for i, op in OPS.items():
        if op.fn is None or dev not in op.devices or not has_kernel(op, device):
            continue
        if op.capability and op.capability not in caps:
            continue
        # On a GPU, reflop.sdpa is worth it only with the fused kernels: its
        # math path is slower than the decomposition (ADR-070).
        if dev == "cuda" and op.name in natives.FUSED_OPS and "fused_attention" not in caps:
            continue
        if req is not None and i not in req:
            continue
        out.append(i)
    return out


RNG_STATE_MAX = 1 << 16  # a CPU generator's state is 5056 bytes, a CUDA one 16
EVENTS_MAX = 1 << 16  # timing events one session may hold (ADR-160)


def cuda_build() -> kpb.CudaBuild:
    """This PyTorch's CUDA build: versions and target architectures, for the
    build probes under reflop run (ADR-157). No paths."""
    b = kpb.CudaBuild(compiled_cuda_version=torch._C._cuda_getCompiledVersion(),
                      arch_flags=torch._C._cuda_getArchFlags() or "",
                      flash_attention=torch.backends.cuda.is_flash_attention_available())
    cudnn = torch.backends.cudnn.version()
    if cudnn is not None:
        b.cudnn_version = cudnn
    if hasattr(torch._C, "_nccl_version"):
        b.nccl_version = torch._C._nccl_version()
        b.nccl_version_suffix = torch._C._nccl_version_suffix().decode("utf-8", "replace")
    if hasattr(torch._C, "_cuda_getHipblasltVersion"):
        hipblaslt = torch._C._cuda_getHipblasltVersion()
        if hipblaslt is not None:
            b.hipblaslt_version = hipblaslt
    return b


def device_info(device: torch.device, gd: gpb.Device) -> kpb.DeviceInfo:
    di = kpb.DeviceInfo(device=gd)
    base = [torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.float16,
            torch.bfloat16, torch.float32, torch.float64, torch.complex64, torch.complex128]
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        di.name = p.name
        di.total_memory_bytes = p.total_memory
        di.compute_capability_major, di.compute_capability_minor = p.major, p.minor
        # Static hardware properties only: no UUID or PCI ids (ADR-156).
        di.multi_processor_count = p.multi_processor_count
        di.max_threads_per_block = p.max_threads_per_block
        di.max_threads_per_multi_processor = p.max_threads_per_multi_processor
        di.warp_size = p.warp_size
        di.regs_per_multiprocessor = p.regs_per_multiprocessor
        di.shared_memory_per_block = p.shared_memory_per_block
        di.shared_memory_per_block_optin = p.shared_memory_per_block_optin
        di.shared_memory_per_multiprocessor = p.shared_memory_per_multiprocessor
        di.l2_cache_size = p.L2_cache_size
        di.clock_rate_khz = p.clock_rate
        di.memory_clock_rate_khz = p.memory_clock_rate
        di.memory_bus_width = p.memory_bus_width
        di.is_integrated = bool(p.is_integrated)
        di.is_multi_gpu_board = bool(p.is_multi_gpu_board)
        di.cuda_build.CopyFrom(cuda_build())
        di.allocator_backend = torch.cuda.get_allocator_backend()
        if (p.major, p.minor) >= (8, 9):
            base += [torch.float8_e4m3fn, torch.float8_e5m2]
        if p.major < 8:
            base.remove(torch.bfloat16)
    else:
        di.name = "CPU"
        try:
            pages = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError):
            pages = 0
        di.total_memory_bytes = pages
    di.dtypes.extend(dtypes.TORCH_TO_PB[d] for d in base)
    return di



def _host_copy(t: torch.Tensor) -> torch.Tensor:
    """The tensor's bytes as a flat uint8 tensor on the host (one copy for a
    device tensor, as .cpu() always made)."""
    return flat(resolved(t).detach().contiguous().cpu()).view(torch.uint8)


def _chunk_bytes(flat: torch.Tensor, off: int, n: int) -> bytes:
    buf = bytearray(n)
    torch.frombuffer(buf, dtype=torch.uint8).copy_(flat[off:off + n])
    return bytes(buf)

# Requests a session serves while fenced after a failed reflop.guard
# (ADR-124): none of them runs the Guest's program or saves or replaces the
# session's state.
UNFENCED = frozenset({"clear_guard_fence", "free", "upload_tensor", "register_graph", "ping"})


def fenced_error() -> ReflopError:
    return ReflopError(cpb.ERROR_GUARD_FENCED, "a reflop.guard failed; the session refuses device work until the "
                       "client acknowledges it")


class Session:
    """All state of one (identity, session)."""

    def __init__(self, init: wpb.WorkerInit, device: torch.device | None = None,
                 tuning_load: LoadFile | None = None) -> None:
        self.init = init
        self.limits = init.limits
        self.gdevice = init.device
        self.device = device if device is not None else torch_device(init.device)
        allowed = None  # reflopd already filtered Tier 2 capabilities in enabled_op_ids
        # ...but not dtypes: the capabilities the Owner turned off go from the
        # worker's own set, so complex and fp8 tensors are refused with them
        # (graph metas, dtype arguments, uploads, restores).
        off = set(init.capabilities_off)
        self.caps = [c for c in detect_capabilities(self.device, allowed) if c not in off]
        # What the Owner turned off, as opposed to what the device lacks:
        # uploads and restores refuse only these dtypes (float8 storage needs
        # no float8 compute, and a CPU session or an older GPU has none).
        self.caps_off = frozenset(off)
        # An empty list restricts too when reflopd says so (the Owner disabled
        # every operator); unset and empty is the probe: no restriction.
        req = list(init.enabled_op_ids)
        self.enabled = enabled_ops(self.device, self.caps, req if req or init.enabled_ops_restricted else None)
        self.enabled_set = frozenset(self.enabled)
        if self.device.type == "cuda":
            # reflop.lstm/gru (ADR-077) run the fused cell kernels only where
            # the session has them (reflopd drops them when the Owner turns
            # rnn_fused off); otherwise their loop writes the cells out, as a
            # CPU worker always does.
            names = {OPS[i].name for i in self.enabled}
            natives.RNN_FUSED = all(n in names for n in natives.RNN_CELL_OPS)
        self.builder = Builder(self.limits, self.enabled_set, frozenset(self.caps), self.gdevice)
        self.host_wait = HostWait() if self.device.type == "cuda" else None
        self.handles = HandleTable(self.limits.max_handles_per_session or (1 << 22))
        self.datasets: dict = {}
        self.programs: collections.OrderedDict[bytes, object] = collections.OrderedDict()
        self.max_programs = self.limits.max_graphs_per_session or 65536
        self.program_bytes = 0
        self.program_budget = max((init.host_memory_budget_bytes or (16 << 30)) // 4, MIN_PROGRAM_BUDGET)
        # Programs unloaded for that budget: hash -> encoded graph (ADR-202).
        self.unloaded: collections.OrderedDict[bytes, bytes] = collections.OrderedDict()
        self.unloaded_bytes = 0
        self._reload_error: ReflopError | None = None  # of the execute being handled (_gpu_watched)
        self.uploads: dict[int, dict] = {}
        self.executes = 0
        self.dev_info = device_info(self.device, self.gdevice)
        self.executor = Executor(self.device, self.handles, self.datasets, self.limits,
                                 flops_quota=init.execute_flops_quota,
                                 device_memory_quota=init.device_memory_quota_bytes,
                                 cuda_graphs=init.cuda_graphs, host_wait=self.host_wait)
        self._apply_numerics(init.numerics)
        torch.manual_seed(init.seed)
        self.writer = Writer(self)
        self.graphs = self.executor.graphs  # cudagraphs.GraphCache, or None (ADR-076)
        if self.graphs is not None:
            self.graphs.busy = self.writer.busy  # no capture while a checkpoint is copied out
        self.executor.cut_active = self.writer.busy  # no handle buffer is donated meanwhile (ADR-120)
        self.fenced = False  # a reflop.guard failed (ADR-124)
        # Timing events of torch.cuda.Event(enable_timing=True) under reflop
        # run (ADR-160): CUDA events, or perf_counter_ns stamps on a CPU device.
        self.events: dict[int, object] = {}
        self.capability_metas = init.capability_metas  # GH#237
        # What the Owner allowed this identity when the session started
        # (ADR-167); reflopd checks the allowance in force as well.
        self.owner_allowed = frozenset(init.owner_allowed)
        # TunableOp, the cuBLAS workspaces and the cuDNN benchmark limit
        # (ADR-168): a CUDA worker's own.
        self.tuning = Tuning(self, bytes(init.tuning_key), tuning_load) if self.device.type == "cuda" else None
        # Allocator history, snapshots and the Guest's memory pools (ADR-169).
        self.memory = MemoryDebug(self) if self.device.type == "cuda" else None
        # CUDA green contexts (ADR-170).
        self.green = GreenContexts(self.device) if self.device.type == "cuda" else None
        # Explicit generators, on either device (ADR-171).
        self.generators = Generators(self.device)
        # The Guest's profiler (ADR-173).
        self.profiling = Profiling(self.device, self.limits.max_frame_bytes or (64 << 20))
        self.executor.generators = self.generators
        if self.memory is not None:
            self.memory.green = self.green
        # Tags of executes and uploads that have not arrived yet, and the
        # tagged upload streams in progress (ADR-169).
        self._exec_tags: dict = {}
        self._evicted_tags: dict = {}  # nonces whose tags were dropped (an ordered set)
        self._tag_entries = 0  # sites, pools and green contexts in _exec_tags
        self._upload_tags: dict = {}
        self._tagged_streams: dict = {}
        self.executor.memory = self.memory
        if self.memory is not None:
            allocator.pool_held = self.memory.held_free_bytes_of_weak()

    def _apply_numerics(self, n: kpb.Numerics) -> None:
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = n.tf32_matmul
            torch.backends.cudnn.allow_tf32 = n.tf32_cudnn
            torch.backends.cudnn.benchmark = n.cudnn_benchmark
        torch.use_deterministic_algorithms(n.deterministic, warn_only=True)

    def numerics(self) -> kpb.Numerics:
        return kpb.Numerics(
            tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32), tf32_cudnn=bool(torch.backends.cudnn.allow_tf32),
            deterministic=torch.are_deterministic_algorithms_enabled(),
            cudnn_benchmark=bool(torch.backends.cudnn.benchmark))

    def ready(self, sandbox: wpb.SandboxReport) -> wpb.WorkerReady:
        r = wpb.WorkerReady(sandbox=sandbox, enabled_op_ids=self.enabled, capabilities=self.caps,
                            numerics=self.numerics())
        r.devices.append(self.dev_info)
        r.runtime_info.torch_version = str(torch.__version__)
        r.runtime_info.cuda_version = str(torch.version.cuda or "")
        return r

    # -------------------------------------------------------------- requests

    def handle(self, env: cpb.Envelope, send) -> None:
        """Process one client envelope; call send(Envelope) for responses."""
        rid = env.request_id
        which = env.WhichOneof("body")
        try:
            if self.fenced and which not in UNFENCED:
                raise fenced_error()
            if which == "register_graph":
                send(cpb.Envelope(request_id=rid, end=True, graph_registered=self.register(env.register_graph.graph)))
            elif which == "execute":
                with self._gpu_watched(rid, env.execute.graph_hash):
                    result = self.execute(env.execute, rid, send)
                send(cpb.Envelope(request_id=rid, end=True, execute_result=result))
            elif which == "upload_tensor":
                done = self.upload(rid, env.upload_tensor)
                if done is not None:
                    send(cpb.Envelope(request_id=rid, end=True, uploaded=done))
            elif which == "fetch":
                self.fetch(rid, env.fetch, send)
            elif which == "free":
                if self.graphs is not None:
                    self.graphs.released([self.handles.t.get(h) for h in env.free.handles])
                for h in env.free.handles:
                    self.handles.free(h)
                send(cpb.Envelope(request_id=rid, end=True, freed=cpb.Freed()))
            elif which == "reseed":
                torch.manual_seed(env.reseed.seed)
                send(cpb.Envelope(request_id=rid, end=True, reseeded=cpb.Reseeded()))
            elif which == "session_runtime":
                send(cpb.Envelope(request_id=rid, end=True, session_runtime_reply=self.runtime(env.session_runtime)))
            elif which == "clear_guard_fence":
                self.fenced = False
                send(cpb.Envelope(request_id=rid, end=True, guard_fence_cleared=cpb.GuardFenceCleared()))
            elif which == "ping":
                send(cpb.Envelope(request_id=rid, end=True, pong=cpb.Pong(nonce=env.ping.nonce)))
            elif which == "native_baseline":
                from . import nativebench

                send(cpb.Envelope(request_id=rid, end=True,
                                  native_baseline_result=nativebench.run(self.device, env.native_baseline)))
            else:
                raise ReflopError(cpb.ERROR_PROTOCOL, f"unexpected request {which}")
        except FatalError:
            raise
        except ReflopError as e:
            if which == "upload_tensor":
                self._drop_upload(rid)
            send(cpb.Envelope(request_id=rid, end=True, error=self._error(e)))
        except torch.OutOfMemoryError as e:
            if which == "upload_tensor":
                self._drop_upload(rid)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            send(cpb.Envelope(request_id=rid, end=True, error=self._error(memdebug.caught(ReflopError(
                cpb.ERROR_OUT_OF_MEMORY, f"out of memory: {oom_message(e)}")))))

    def _error(self, e: ReflopError) -> cpb.Error:
        """e as the client gets it; an OOM caught from the allocator carries
        what the allocator's OOM observers get (ADR-169)."""
        err = e.to_pb()
        if e.oom is not None and self.memory is not None:
            self.memory.oom(err, e.oom)
        return err

    def free_tagged(self, handles, tags: cpb.Tags) -> None:
        """OP_FREE_TAGGED: free handles as a Free does, each while its site
        is the thread's memory metadata, so the allocator's history names
        the Guest's call that dropped it (ADR-169)."""
        sites = list(tags.sites)
        if len(sites) != len(handles) or tags.pools or tags.contexts:
            raise ReflopError(cpb.ERROR_BINDING, f"{len(sites)} sites for {len(handles)} freed handles")
        if self.graphs is not None:
            self.graphs.released([self.handles.t.get(h) for h in handles])
        for h, site in zip(handles, sites, strict=True):
            with self.memory.tagged(site, 0):
                self.handles.free(h)

    def register(self, g: gpb.Graph) -> cpb.GraphRegistered:
        h, data = graph_hash(g)
        prog = self.programs.get(h)
        cached = prog is not None
        if prog is None:
            # Same hash ⇒ same structural validation result (R7). Per-execute
            # checks are never cached.
            prog = self._load(h, data, g)
        else:
            self.programs.move_to_end(h)
            if prog.charge_version != cost.charge_version():
                self._analyze(prog)  # counted for another cuBLAS workspace (ADR-168)
        r = cpb.GraphRegistered(graph_hash=h, peak_memory_bytes=prog.peak_bytes, flops=prog.flops, cached=cached)
        for dt, shape in prog.output_meta:
            r.output_meta.append(gpb.TensorMeta(dtype=dtypes.TORCH_TO_PB[dt], shape=list(shape)))
        return r

    def _load(self, h: bytes, data: bytes, g: gpb.Graph):
        """Validate a graph and keep its program. Past the RAM budget the
        oldest programs are unloaded: only their encoded graph stays, about
        2% of the size, and the next execute validates it again (ADR-202)."""
        prog = self.builder.build(g)
        infer(prog, self.limits, self.capability_metas)
        prog.rewrites = rewrites.plan(prog, self.device.type)
        self._analyze(prog)
        prog.graph_hash, prog.source = h, data
        prog.host_bytes = NODE_BYTES * len(prog.nodes) + META_BYTES * len(prog.metas) + SOURCE_FACTOR * len(data)
        self.programs[h] = prog
        self.program_bytes += prog.host_bytes
        self.unloaded_bytes -= len(self.unloaded.pop(h, b""))
        while self.program_bytes > self.program_budget and len(self.programs) > 1:
            old = self._unload()
            self.unloaded[old.graph_hash] = old.source
            self.unloaded_bytes += len(old.source)
        while self.unloaded and (len(self.programs) + len(self.unloaded) > self.max_programs
                                 or self.unloaded_bytes > self.program_budget // 4):
            self.unloaded_bytes -= len(self.unloaded.popitem(last=False)[1])
        while len(self.programs) > self.max_programs:
            self._unload()
        return prog

    def _unload(self):
        """Take the oldest program out of the session."""
        h, prog = self.programs.popitem(last=False)
        self.program_bytes -= prog.host_bytes
        if self.graphs is not None:
            self.graphs.forget(h)
        return prog

    def _reload(self, h: bytes):
        """An execute's program that is not loaded."""
        if self._reload_error is not None:
            raise self._reload_error
        data = self.unloaded.get(h)
        if data is None:
            raise ReflopError(cpb.ERROR_UNKNOWN_GRAPH, "graph is not registered in this session", cpb.STAGE_E1_BINDINGS)
        return self._load(h, data, gpb.Graph.FromString(data))

    def _analyze(self, prog) -> None:
        """V5: the program's peak memory, against the device and the quota.
        A program it refuses is analyzed again before any execute."""
        analyze(prog, input_bytes(prog))
        try:
            self._check_peak(prog)
        except ReflopError:
            prog.charge_version = -1
            raise

    def _check_peak(self, prog) -> None:
        total = self.dev_info.total_memory_bytes
        if total and prog.peak_bytes > total:
            # OUT_OF_MEMORY, not RESOURCE_LIMIT: the client raises it as
            # torch.OutOfMemoryError, which batch-size fallbacks catch.
            raise ReflopError(cpb.ERROR_OUT_OF_MEMORY, f"graph needs ~{prog.peak_bytes} bytes of device memory; "
                              f"the device has {total}", cpb.STAGE_V5_SAFETY)
        q = self.init.device_memory_quota_bytes
        if q and prog.peak_bytes > q:
            raise ReflopError(cpb.ERROR_QUOTA, f"graph needs ~{prog.peak_bytes} bytes; this identity's device "
                              f"memory quota is {q}", cpb.STAGE_V5_SAFETY)

    def execute(self, ex: cpb.Execute, rid: int = 0, send=None) -> cpb.ExecuteResult:
        prog = self.programs.get(ex.graph_hash)
        if prog is None:
            prog = self._reload(ex.graph_hash)
        if prog.charge_version != cost.charge_version():
            # The session changed its cuBLAS workspace since V5 counted this
            # program (ADR-168): count it again before it runs.
            self._analyze(prog)
        self.executes += 1
        if prog.last_guard < 0:
            return self.executor.run(prog, ex)
        return self._execute_guarded(prog, ex, rid, send)

    def tag_next_execute(self, tags: cpb.Tags) -> None:
        """OP_TAG_NEXT_EXECUTE: the Execute whose tag_nonce is tags.nonce runs
        with these sites and pools (ADR-169). reflopd never holds this
        request, so it can arrive before an execute it held; the tags wait,
        keyed by nonce, at most TAGS_PENDING of them. While any wait, an
        instance attribute stands in for execute; an execute without such
        tags runs untagged, so one without them runs exactly as before. An
        execute whose tags were dropped (more waited than that) is refused:
        it would run outside its pools and green contexts."""
        if not tags.nonce:
            raise ReflopError(cpb.ERROR_BINDING, "execute tags need a nonce")
        try:
            for p in set(tags.pools):
                if p:
                    self.memory.pool(p)
            for c in set(tags.contexts):
                if c:
                    self.green.context(c)
        except ReflopError:
            # Refused tags: their execute is refused too, never run untagged
            # (the Guest sends it without waiting for this answer).
            self._drop_tags(tags.nonce)
            self.execute = self._execute_pending
            raise
        self._evicted_tags.pop(tags.nonce, None)  # accepted tags for this nonce replace a refusal
        pending = self._exec_tags
        old = pending.pop(tags.nonce, None)
        if old is not None:
            self._tag_entries -= _entries(old)
        pending[tags.nonce] = cpb.Tags(sites=tags.sites, pools=tags.pools, contexts=tags.contexts, nonce=tags.nonce)
        self._tag_entries += _entries(tags)
        while len(pending) > TAGS_PENDING or self._tag_entries > TAG_ENTRIES_PENDING:
            n = next(iter(pending))  # the oldest: its execute was most likely refused
            self._tag_entries -= _entries(pending.pop(n))
            # If its execute does come, it is refused rather than run
            # untagged (outside its pools and green contexts).
            self._drop_tags(n)
        self.execute = self._execute_pending

    def _drop_tags(self, nonce: int) -> None:
        evicted = self._evicted_tags
        evicted[nonce] = None
        while len(evicted) > TAGS_PENDING:
            del evicted[next(iter(evicted))]

    def _execute_pending(self, ex: cpb.Execute, rid: int = 0, send=None) -> cpb.ExecuteResult:
        pending = self._exec_tags
        tags = pending.pop(ex.tag_nonce, None) if ex.tag_nonce else None
        if tags is not None:
            self._tag_entries -= _entries(tags)
        evicted = self._evicted_tags
        dropped = tags is None and ex.tag_nonce in evicted
        if dropped:
            del evicted[ex.tag_nonce]
        if not pending and not evicted:
            del self.execute  # Session.execute again
        if dropped:
            raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, "this execute's tags were refused, or dropped because more "
                              f"than {TAGS_PENDING} tagged requests waited for theirs", cpb.STAGE_E1_BINDINGS)
        if tags is None:
            return Session.execute(self, ex, rid, send)
        return self._execute_tagged(ex, rid, send, tags)

    def _execute_tagged(self, ex: cpb.Execute, rid: int, send, raw: cpb.Tags) -> cpb.ExecuteResult:
        """An execute whose nodes carry sites, pools or green contexts
        (ADR-169, ADR-170)."""
        prog = self.programs.get(ex.graph_hash)
        if prog is None:
            prog = self._reload(ex.graph_hash)
        if prog.charge_version != cost.charge_version():
            self._analyze(prog)
        tags = self.memory.check_tags(raw, len(prog.nodes))
        self.executes += 1
        r = self.executor.run(prog, ex, tags) if prog.last_guard < 0 else self._execute_guarded(prog, ex, rid, send,
                                                                                                 tags)
        if tags is not None and tags[0] and self.memory.recording:
            sites = tags[0]
            stored, made = [], []
            for ref, spec in zip(prog.outputs, ex.outputs, strict=True):
                if spec.handle and ref.node >= 0:
                    stored.append(spec.handle)
                    made.append(sites[ref.node])
            self.memory.site_handles(stored, made)
        return r

    def _execute_guarded(self, prog, ex: cpb.Execute, rid: int, send, tags=None) -> cpb.ExecuteResult:
        if send is not None:
            # A frame before the result: the client may go on (ADR-124).
            self.executor.on_guards = lambda: send(cpb.Envelope(request_id=rid, end=False,
                                                                guards_passed=cpb.GuardsPassed()))
        try:
            return self.executor.run(prog, ex, tags)
        except ReflopError as e:
            if e.code == cpb.ERROR_GUARD_FAILED:
                self.fenced = True
            raise
        finally:
            self.executor.on_guards = None

    def upload(self, rid: int, u: cpb.UploadTensor):
        st = self.uploads.get(rid)
        if st is None:
            check_new(u.handle)
            if u.handle in self.handles.t:
                raise ReflopError(cpb.ERROR_HANDLE_EXISTS, "handle already exists", cpb.STAGE_E1_BINDINGS)
            if u.meta.dtype not in dtypes.PB_TO_TORCH or len(u.meta.shape) > self.limits.max_dims:
                raise ReflopError(cpb.ERROR_BINDING, "invalid tensor meta", cpb.STAGE_E1_BINDINGS)
            cap = dtypes.CAPABILITY.get(u.meta.dtype)
            if cap is not None and cap in self.caps_off:
                raise ReflopError(cpb.ERROR_BINDING, f"dtype requires capability {cap!r}, which the Owner turned off",
                                  cpb.STAGE_E1_BINDINGS)
            dt = dtypes.PB_TO_TORCH[u.meta.dtype]
            try:
                n = dtypes.nbytes_checked(u.meta.shape, dt, self.limits.max_tensor_numel)
            except (ValueError, OverflowError) as e:
                raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, str(e), cpb.STAGE_E1_BINDINGS) from None
            # A host-buffered stream allocates its whole buffer now, so count
            # every upload in progress, not just this one (issue #16). "buf" is
            # that buffer; a DeviceStream upload writes the device memory
            # chunk by chunk and holds none (ADR-121).
            streamed = streams_to_device(self.device, dt, n)
            budget = self.init.host_memory_budget_bytes
            reserved = sum(len(o["buf"]) for o in self.uploads.values())
            if budget and not streamed and reserved + n > budget:
                raise ReflopError(cpb.ERROR_SAFETY_RAIL, "upload would exceed the host memory safety rail "
                                  f"({n} bytes, {reserved} more in uploads in progress, budget {budget})",
                                  cpb.STAGE_V5_SAFETY)
            st = {"handle": u.handle, "dt": dt, "shape": tuple(u.meta.shape), "n": n, "fill": 0}
            if streamed:
                st["dev"], st["buf"] = DeviceStream(self.device, dt, st["shape"]), b""
            else:
                st["buf"] = bytearray(n)
            st["sha"] = Hasher(n)
            self.uploads[rid] = st
        elif u.handle != st["handle"]:
            raise ReflopError(cpb.ERROR_PROTOCOL, "upload handle changed mid-stream")
        data = u.data  # each read of a protobuf bytes field is a new copy
        if u.offset != st["fill"] or st["fill"] + len(data) > st["n"]:
            raise ReflopError(cpb.ERROR_PROTOCOL, "upload chunk out of order or past the end")
        if "dev" in st:
            st["dev"].write(st["fill"], data)
        else:
            st["buf"][st["fill"]:st["fill"] + len(data)] = data
        st["sha"].update(data)
        st["fill"] += len(data)
        if not u.final:
            return None
        del self.uploads[rid]
        digest = st["sha"].digest()
        if st["fill"] != st["n"]:
            raise ReflopError(cpb.ERROR_PROTOCOL, "upload ended before all bytes arrived")
        if u.sha256 and u.sha256 != digest:
            raise ReflopError(cpb.ERROR_PROTOCOL, "upload checksum mismatch")
        if "dev" in st:
            t = st.pop("dev").finish()
        else:
            # The buffer becomes the tensor's memory (CPU) or is copied to the
            # device once: no further host copies (issue #16).
            t = tensor_from_bytes(st.pop("buf"), st["dt"], st["shape"], self.device, owned=True)
        self.handles.put_new(st["handle"], t)
        return cpb.Uploaded(handle=st["handle"])

    def tag_next_upload(self, tags: cpb.Tags) -> None:
        """OP_TAG_NEXT_UPLOAD: the upload of tags.handle allocates with this
        site and from this pool (ADR-169). Keyed by handle, at most
        TAGS_PENDING waiting; while any wait or such an upload streams, an
        instance attribute stands in for upload, so other uploads run
        exactly as before."""
        if len(tags.sites) > 1 or len(tags.pools) > 1 or tags.contexts or not tags.handle:
            raise ReflopError(cpb.ERROR_BINDING, "an upload has one site, one pool and its handle")
        site = tags.sites[0] if tags.sites else 0
        pool = tags.pools[0] if tags.pools else 0
        if pool:
            self.memory.pool(pool)
        pending = self._upload_tags
        pending[bytes(tags.handle)] = (site, pool)
        while len(pending) > TAGS_PENDING:
            del pending[next(iter(pending))]
        self.upload = self._upload_pending

    def _upload_pending(self, rid: int, u: cpb.UploadTensor):
        streams = self._tagged_streams
        tag = streams.get(rid)
        if tag is None and rid not in self.uploads:
            tag = self._upload_tags.pop(u.handle, None)  # a new stream: its handle's tags, if any
            if tag is not None:
                streams[rid] = tag
        if tag is None:
            done = Session.upload(self, rid, u)
        else:
            try:
                with self.memory.tagged(*tag):
                    done = Session.upload(self, rid, u)
            except BaseException:
                streams.pop(rid, None)
                self._upload_untag()
                raise
            if done is not None:
                streams.pop(rid, None)
                if tag[0] and self.memory.recording:
                    self.memory.site_handles((done.handle,), (tag[0],))
        self._upload_untag()
        return done

    def _upload_untag(self) -> None:
        if not self._upload_tags and not self._tagged_streams:
            try:
                del self.upload  # Session.upload again
            except AttributeError:
                pass

    def _drop_upload(self, rid: int) -> None:
        st = self.uploads.pop(rid, None)
        if st is not None:
            st["sha"].close()

    def abort_uploads(self, rids) -> None:
        """Drop unfinished uploads whose client connection has gone
        (reflopd sends UploadAbort); their buffers count against the host
        memory budget until then."""
        for rid in rids:
            self._drop_upload(rid)
            self._tagged_streams.pop(rid, None)  # a tagged stream ended with its connection
        self._upload_untag()

    def fetch(self, rid: int, f: cpb.Fetch, send) -> None:
        tensors = [self.handles.get(h) for h in f.handles]
        total = sum(t.numel() * t.element_size() for t in tensors)
        if total > self.limits.max_fetch_bytes:
            raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"fetch of {total} bytes exceeds the limit")
        chunk = int(self.limits.upload_chunk_bytes) or (4 << 20)
        # One host copy of each tensor (.cpu()), cut straight into the frames:
        # about 2x the fetched size at the peak, where a copy, a bytearray and
        # a bytes of each tensor plus the frames held about 4x (issue #16).
        # Not torch.frombuffer(...).copy_(device_tensor): that returned zeros
        # now and then in the full e2e suite (ADR-035). Every frame is built
        # before the first is sent, as before.
        frames = []
        wait = self.host_wait if any(t.is_cuda for t in tensors) else None
        if wait is not None:
            t0 = time.perf_counter()
            wait.before()
        for i, t in enumerate(tensors):
            b = _host_copy(t)
            if wait is not None and t.is_cuda:
                wait.after(time.perf_counter() - t0)
                wait = None
            n = b.numel()
            meta = gpb.TensorMeta(dtype=dtypes.TORCH_TO_PB[t.dtype], shape=list(t.shape))
            for off in range(0, max(n, 1), chunk):
                c = cpb.FetchChunk(index=i, offset=off, data=_chunk_bytes(b, off, min(chunk, n - off)) if n else b"",
                                   last_of_tensor=off + chunk >= n)
                if off == 0:
                    c.meta.CopyFrom(meta)
                frames.append(c)
            del b  # the frames hold the data now
        if not frames:
            send(cpb.Envelope(request_id=rid, end=True, fetch_chunk=cpb.FetchChunk()))
            return
        for k, c in enumerate(frames):
            send(cpb.Envelope(request_id=rid, end=k == len(frames) - 1, fetch_chunk=c))

    # -------------------------------------------------------------- reflopd-internal

    def open_dataset(self, msg: wpb.DatasetOpen, fds: list[int]) -> None:
        old = self.datasets.pop(msg.dataset_id, None)
        if old is not None:
            if self.graphs is not None:
                self.graphs.released(old.tensors.values())
            old.close()
        budget = 0
        if self.device.type == "cuda":
            budget = allocator.free_bytes(self.device) // 4
        self.datasets[msg.dataset_id] = open_dataset(msg, fds, self.device, self.limits.max_tensor_numel, budget)

    def close_dataset(self, dataset_id: bytes) -> None:
        ds = self.datasets.pop(dataset_id, None)
        if ds is not None:
            if self.graphs is not None:
                self.graphs.released(ds.tensors.values())
            ds.close()

    def snapshot_write(self, msg: wpb.SnapshotWrite, fds, cut, done, wait_go=None) -> None:
        """Start a background write, or a stalled one (see checkpoint.Writer)."""
        if self.fenced:
            for fd in fds if isinstance(fds, (list, tuple)) else (fds,):
                os.close(fd)
            raise fenced_error()
        self.writer.start(msg, fds, cut, done, wait_go)

    def snapshot_read(self, msg: wpb.SnapshotRead, fd: int) -> None:
        """Restore tensors from a snapshot or checkpoint file: all or nothing.

        Everything is validated before any device memory is allocated; the
        handles are added only once every tensor has been read."""
        try:
            if self.fenced:
                raise fenced_error()
            self._snapshot_read(msg, fd)
        finally:
            os.close(fd)

    def _snapshot_read(self, msg: wpb.SnapshotRead, fd: int) -> None:
        if len(msg.handles) != len(msg.keys):
            raise ReflopError(cpb.ERROR_PROTOCOL, "handles and keys differ in length")
        if len(set(msg.handles)) != len(msg.handles):
            raise ReflopError(cpb.ERROR_PROTOCOL, "the same handle is named twice")
        if len(set(msg.keys)) != len(msg.keys):
            raise ReflopError(cpb.ERROR_PROTOCOL, "the same key is named twice")
        for h in msg.handles:
            check_new(h)
            if h in self.handles.t:
                raise ReflopError(cpb.ERROR_HANDLE_EXISTS, "handle already exists")
        if len(self.handles) + len(msg.handles) > self.handles.max:
            raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"restoring {len(msg.handles)} tensors would exceed "
                              f"{self.handles.max} live handles")
        size = os.fstat(fd).st_size
        head = os.pread(fd, 8, 0)
        if len(head) != 8:
            raise ReflopError(cpb.ERROR_PROTOCOL, "snapshot file too short")
        n = int.from_bytes(head, "little")
        if n == 0 or n > MAX_HEADER or 8 + n > size:
            raise ReflopError(cpb.ERROR_PROTOCOL, "snapshot file: bad header length")
        buf = head + os.pread(fd, n, 8)
        try:
            start, hdr = parse_header(memoryview(buf), size, self.limits.max_tensor_numel)
        except SafetensorsError as e:
            raise ReflopError(cpb.ERROR_PROTOCOL, f"snapshot file: {e}") from None
        for k in msg.keys:
            if k not in hdr or k.startswith(RESERVED):
                raise ReflopError(cpb.ERROR_PROTOCOL, f"snapshot has no tensor {k[:64]!r}")
            cap = dtypes.TORCH_CAPABILITY.get(hdr[k][0])
            if cap is not None and cap in self.caps_off:
                raise ReflopError(cpb.ERROR_BINDING, f"snapshot tensor {k[:64]!r}: dtype requires "
                                  f"capability {cap!r}, which the Owner turned off")
            if len(hdr[k][1]) > self.limits.max_dims:
                # The same limit as an upload: every handle can be bound.
                raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"snapshot tensor {k[:64]!r} has {len(hdr[k][1])} "
                                  f"dims; the limit is {self.limits.max_dims}")
        rng = {}
        if msg.restore_rng:
            want = {RNG_CPU_KEY: torch.get_rng_state().numel()}
            if self.device.type == "cuda":
                want[RNG_CUDA_KEY] = torch.cuda.get_rng_state(self.device).numel()
            for k, numel in want.items():
                ent = hdr.get(k)
                if ent is None or ent[0] != torch.uint8 or ent[1] != (numel,):
                    raise ReflopError(cpb.ERROR_PROTOCOL, "checkpoint RNG state is missing or has the wrong size")
                rng[k] = ent
            # The explicit generators' states (ADR-171).
            gen_keys = [k for k in hdr if k.startswith(RNG_GEN_PREFIX)]
            if len(gen_keys) > generators.GENERATORS_MAX:
                raise ReflopError(cpb.ERROR_PROTOCOL, "checkpoint holds too many generator states")
            numel = self.generators.state_numel() if gen_keys else 0
            for k in gen_keys:
                ent = hdr[k]
                hexid = k[len(RNG_GEN_PREFIX):]
                if len(hexid) != 16 or any(c not in "0123456789abcdef" for c in hexid) or int(hexid, 16) == 0 \
                        or ent[0] != torch.uint8 or ent[1] != (numel,):
                    raise ReflopError(cpb.ERROR_PROTOCOL, "checkpoint generator state is not valid")
                rng[k] = ent
            # The restored generators join the table: its bound holds across
            # restores too (Generators._add's).
            ids = {int(k[len(RNG_GEN_PREFIX):], 16) for k in gen_keys}
            if len(ids | set(self.generators.t)) > generators.GENERATORS_MAX:
                raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"a session holds at most {generators.GENERATORS_MAX} "
                                  "generators: release some before restoring this checkpoint")
        total = sum(hdr[k][3] - hdr[k][2] for k in msg.keys)
        if self.device.type == "cuda":
            from .checkpoint import free_device_bytes

            free = free_device_bytes(self.device)
            if total > free:
                # Not how much: that needs gpu-info (ADR-196).
                raise ReflopError(cpb.ERROR_OUT_OF_MEMORY, f"restoring needs {total >> 20} MiB of GPU memory; less is free")
        staging = bytearray(min(max(total, 1), 64 << 20))
        stage = torch.frombuffer(staging, dtype=torch.uint8)
        out: dict[bytes, torch.Tensor] = {}
        try:
            for h, k in zip(msg.handles, msg.keys):
                dt, shape, b, e = hdr[k]
                t = torch.empty(shape, dtype=dt, device=self.device)
                if e > b:
                    dst = t.reshape(-1).view(torch.uint8)
                    for off in range(0, e - b, len(staging)):
                        m = min(len(staging), e - b - off)
                        got = os.preadv(fd, [memoryview(staging)[:m]], start + b + off)
                        if got != m:
                            raise ReflopError(cpb.ERROR_PROTOCOL, "snapshot file is truncated")
                        dst[off:off + m].copy_(stage[:m])
                out[h] = dtypes.canonical_bool_(t)
            states = {}
            for k, (_dt, _shape, b, e) in rng.items():
                raw = os.pread(fd, e - b, start + b)
                if len(raw) != e - b:
                    raise ReflopError(cpb.ERROR_PROTOCOL, "snapshot file is truncated")
                states[k] = torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone()
                # set_rng_state rejects a state it cannot use (an mt19937 index
                # out of range, a Philox offset not a multiple of 4): try it on
                # a scratch generator first, so the commit below cannot fail.
                gen_dev = self.device if k == RNG_CUDA_KEY or k.startswith(RNG_GEN_PREFIX) else torch.device("cpu")
                if gen_dev.type == "cpu" and generators.cpu_state_error(states[k]) is not None:
                    raise ReflopError(cpb.ERROR_PROTOCOL, "checkpoint RNG state is not valid")
                try:
                    torch.Generator(gen_dev).set_state(states[k])
                except RuntimeError:
                    raise ReflopError(cpb.ERROR_PROTOCOL, "checkpoint RNG state is not valid") from None
        except torch.OutOfMemoryError:
            out.clear()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            raise memdebug.caught(ReflopError(cpb.ERROR_OUT_OF_MEMORY, "out of GPU memory while restoring")) from None
        except BaseException:
            out.clear()
            raise
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        # Commit: every check above passed, so none of these can fail.
        old = [self.handles.t.get(h) for h in out]
        for h, t in out.items():
            self.handles.t[h] = t
        if self.graphs is not None:
            self.graphs.released(old)
        if RNG_CPU_KEY in states:
            torch.set_rng_state(states[RNG_CPU_KEY])
        if RNG_CUDA_KEY in states:
            torch.cuda.set_rng_state(states[RNG_CUDA_KEY], self.device)
        for k, st in states.items():
            if k.startswith(RNG_GEN_PREFIX):
                g = torch.Generator(self.device)
                g.set_state(st)
                self.generators.t[int(k[len(RNG_GEN_PREFIX):], 16)] = g

    def runtime(self, m: cpb.SessionRuntime) -> cpb.SessionRuntimeReply:
        """The allocator and RNG state of this session's worker for the CUDA
        calls under reflop run (ADR-158). One worker serves one session, so
        these are the session's own. The allocator ops need a CUDA device.
        It reports no allocator statistics (ADR-158)."""
        S = cpb.SessionRuntime
        r = cpb.SessionRuntimeReply()
        op = m.op
        # Releases come before op, whatever op is (ADR-169, ADR-170, ADR-171).
        if m.released_generators:
            self.generators.release(m.released_generators)
        if m.released_pools or m.released_green_contexts:
            if self.device.type != "cuda":
                if m.released_green_contexts:
                    raise ReflopError(cpb.ERROR_BINDING, "the session's device has no green contexts")
            else:
                if m.released_pools:
                    self.memory.release_pools(m.released_pools)
                if m.released_green_contexts:
                    self.green.release(m.released_green_contexts)
        if m.free_events or op in (S.OP_RECORD_EVENT, S.OP_EVENT_ELAPSED, S.OP_FREE_EVENTS):
            self._events(m, r)
            return r
        if op == S.OP_PROFILE_START:
            self.profiling.start(r)
            return r
        if op == S.OP_PROFILE_STOP:
            self.profiling.stop(r)
            return r
        if op == S.OP_GENERATOR:
            if m.HasField("generator"):  # absent: a release only
                self.generators.handle(m.generator, r)
            return r
        if op in (S.OP_GET_RNG_STATE, S.OP_SET_RNG_STATE):
            gen = torch.cuda.default_generators[self.device.index or 0] if self.device.type == "cuda" \
                else torch.default_generator
            if op == S.OP_SET_RNG_STATE:
                raw = m.rng_state
                if not 0 < len(raw) <= RNG_STATE_MAX:
                    raise ReflopError(cpb.ERROR_BINDING, f"an RNG state of {len(raw)} bytes is not valid here")
                state = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                # set_state rejects a state it cannot use (a Philox offset
                # not a multiple of 4, a wrong size): try a scratch generator.
                # It accepts some CPU states that draw past the generator.
                why = generators.cpu_state_error(state) if self.device.type != "cuda" else None
                if why is not None:
                    raise ReflopError(cpb.ERROR_BINDING, why)
                try:
                    torch.Generator(self.device).set_state(state)
                except RuntimeError as e:
                    raise ReflopError(cpb.ERROR_BINDING, f"not a valid RNG state for this device: {e}") from None
                gen.set_state(state)
            else:
                r.rng_state = bytes(gen.get_state().tolist())
            r.initial_seed = gen.initial_seed()
            return r
        if self.device.type != "cuda":
            if op in TUNING_OPS:
                raise ReflopError(cpb.ERROR_BINDING, "the session's device has no CUDA tuning settings")
            if op == S.OP_GREEN_CONTEXT_INFO:
                return r  # version 0: no green contexts
            if op == S.OP_RELEASE_MEM_POOLS:
                return r  # a CPU session has no pools to release
            if op == S.OP_FREE_TAGGED and not m.tags.pools and not m.tags.contexts:
                for h in m.free_handles:  # no allocator history to name the calls in
                    self.handles.free(h)
                return r
            if op in (S.OP_TAG_NEXT_EXECUTE, S.OP_TAG_NEXT_UPLOAD) and not any(m.tags.pools) \
                    and not any(m.tags.contexts):
                return r  # sites mean nothing without an allocator
            raise ReflopError(cpb.ERROR_BINDING, "the session's device has no CUDA allocator")
        dev = self.device
        if op in GREEN_OPS:
            self._green(m, r)
            return r
        if op == S.OP_RESET_PEAK_MEMORY:
            torch.cuda.reset_peak_memory_stats(dev)
        elif op == S.OP_RESET_ACCUMULATED_MEMORY:
            torch.cuda.reset_accumulated_memory_stats(dev)
        elif op == S.OP_RESET_PEAK_HOST_MEMORY:
            torch.cuda.reset_peak_host_memory_stats()
        elif op == S.OP_RESET_ACCUMULATED_HOST_MEMORY:
            torch.cuda.reset_accumulated_host_memory_stats()
        elif op == S.OP_EMPTY_CACHE:
            torch.cuda.empty_cache()
        elif op == S.OP_MEM_GET_INFO:
            self._allowed("gpu-info")
            r.free_bytes, r.total_bytes = torch.cuda.mem_get_info(dev)
        elif op == S.OP_SET_MEMORY_FRACTION:
            # It only lowers what this worker's allocator may reserve; the
            # Owner's quotas are checked before allocating, as always.
            f = m.memory_fraction
            if not 0.0 <= f <= 1.0:  # NaN fails too
                raise ReflopError(cpb.ERROR_BINDING, f"a memory fraction is in [0, 1], got {f}")
            torch.cuda.set_per_process_memory_fraction(f, dev)
        elif op == S.OP_SET_CACHING_ALLOCATOR:
            torch.cuda.memory.caching_allocator_enable(m.caching_enabled)
        elif op == S.OP_SLEEP:
            self._allowed("sleep")
            torch.cuda._sleep(m.sleep_cycles)  # on the stream the session's work runs on
        elif op == S.OP_SET_TUNING:
            self.tuning.set(m.tuning)
        elif op == S.OP_GET_TUNING:
            self.tuning.get(r)
        elif op == S.OP_GET_TUNABLEOP_RESULTS:
            self.tuning.results(r)
        elif op == S.OP_READ_TUNABLEOP_RESULTS:
            self.tuning.read(m, r)
        elif op == S.OP_CLEAR_TUNABLEOP_RESULTS:
            self.tuning.clear()
        elif op == S.OP_RECORD_MEMORY_HISTORY:
            self.memory.record(m.memory_history)
        elif op == S.OP_MEMORY_SNAPSHOT:
            self.memory.snapshot(m.snapshot_pool, m.snapshot_traces, r.memory_snapshot)
            budget = (self.limits.max_frame_bytes or (64 << 20)) - (64 << 10)
            if r.ByteSize() > budget:
                raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"the memory snapshot is {r.ByteSize()} bytes, more "
                                  "than one frame holds: record fewer entries (max_entries), keep fewer tensors "
                                  "alive, or ask the Owner to raise [limits] max_frame_bytes")
        elif op == S.OP_CREATE_MEM_POOL:
            self.memory.create_pool(m.mem_pool)
        elif op == S.OP_RELEASE_MEM_POOLS:
            pass  # released above
        elif op == S.OP_ANNOTATE_MEMORY:
            self.memory.annotate(m.annotate_handle, m.annotate_site)
        elif op == S.OP_TAG_NEXT_EXECUTE:
            self.tag_next_execute(m.tags)
        elif op == S.OP_TAG_NEXT_UPLOAD:
            self.tag_next_upload(m.tags)
        elif op == S.OP_FREE_TAGGED:
            self.free_tagged(m.free_handles, m.tags)
        else:
            raise ReflopError(cpb.ERROR_PROTOCOL, f"unknown session runtime op {op}")
        return r

    def _green(self, m: cpb.SessionRuntime, r: cpb.SessionRuntimeReply) -> None:
        """Green contexts and SM partitions (ADR-170). What CUDA refuses goes
        back as green_error, which the Guest raises as PyTorch's RuntimeError."""
        S = cpb.SessionRuntime
        op = m.op
        try:
            if op == S.OP_GREEN_CONTEXT_INFO:
                self.green.info(r.green_info)
            elif op == S.OP_CREATE_GREEN_CONTEXT:
                self.green.create(m.green_context, r.sm_partitions)
            elif op == S.OP_SM_PARTITIONS:
                self.green.partitions(m.sm_steps, r.sm_partitions)
        except Refused as e:
            del r.sm_partitions[:]
            r.green_error = str(e)

    def set_owner_allowed(self, allowed) -> None:
        """reflopd: the Owner changed what this identity is allowed
        (WorkerEnvelope.owner_allowed). Later requests are checked against
        it; tuning taken away turns TunableOp off now, and given back turns
        it on again if the Guest had it on (ADR-168)."""
        self.owner_allowed = frozenset(allowed)
        if self.tuning is not None:
            self.tuning.allowed("tuning" in self.owner_allowed)

    # main sets these: report ERROR_TIMEOUT (or the watch's own failure) to
    # reflopd and end the worker.
    on_gpu_over = None
    on_gpu_error = None
    gpuwatch = None

    @contextlib.contextmanager
    def _gpu_watched(self, rid: int, graph: bytes):
        """With the Owner's execute_wall_ms set on a CUDA session, events
        around the execute let GpuWatch time its GPU work (ADR-184)."""
        ms = self.limits.quota_execute_wall_ms
        if not ms or self.device.type != "cuda" or self.on_gpu_over is None:
            yield
            return
        if self.gpuwatch is None:
            self.gpuwatch = GpuWatch(ms, self.on_gpu_over, self.on_gpu_error)
        # Host work before the first kernel would count as GPU time: do it now.
        # An error is raised by the execute, where it also takes the request's
        # tags, and not by validating a second time.
        try:
            prog = self.programs.get(graph) or self._reload(graph)
            if prog.charge_version != cost.charge_version():
                self._analyze(prog)
            self.executor.compile(prog)
        except ReflopError as e:
            self._reload_error = e
        start = torch.cuda.Event(enable_timing=True)
        began = time.monotonic()
        start.record()
        try:
            yield
        finally:
            self._reload_error = None
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self.gpuwatch.watch(start, end, f"execute {rid}", began)

    def set_quotas(self, msg) -> None:
        """reflopd: the Owner's quotas for this identity now (OwnerAllowed,
        ADR-183). A field reflopd did not send (an older reflopd) keeps the
        quota the session started with."""
        if msg.HasField("device_memory_quota_bytes"):
            if msg.device_memory_quota_bytes != self.init.device_memory_quota_bytes:
                # V5 checked the cached programs against the old quota:
                # check each again before it next runs.
                for prog in self.programs.values():
                    prog.charge_version = -1
            self.init.device_memory_quota_bytes = msg.device_memory_quota_bytes
            self.executor.device_memory_quota = msg.device_memory_quota_bytes
        if msg.HasField("execute_wall_ms"):
            self.limits.quota_execute_wall_ms = msg.execute_wall_ms
            if self.gpuwatch is not None:
                self.gpuwatch.set_limit(msg.execute_wall_ms)
        if msg.HasField("execute_flops_quota"):
            self.init.execute_flops_quota = msg.execute_flops_quota
            self.executor.flops_quota = msg.execute_flops_quota

    def _allowed(self, allowance: str) -> None:
        if allowance not in self.owner_allowed:
            raise ReflopError(cpb.ERROR_PERMISSION_DENIED, f"the reFLOP Owner has not allowed {allowance} for this "
                              "Guest")

    def _events(self, m: cpb.SessionRuntime, r: cpb.SessionRuntimeReply) -> None:
        """Timing events (ADR-160). The Guest records them between its
        executes, which this worker runs in order on one stream, so an event
        marks the point after the work sent before it. A CPU device runs each
        kernel before it answers, so a clock reading marks that point."""
        S = cpb.SessionRuntime
        if len(m.free_events) > EVENTS_MAX:
            raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"{len(m.free_events)} timing events freed at once")
        for i in m.free_events:
            self.events.pop(i, None)
        op = m.op
        if op == S.OP_FREE_EVENTS:
            return
        if op == S.OP_RECORD_EVENT:
            if not m.event:
                raise ReflopError(cpb.ERROR_BINDING, "a timing event id is nonzero")
            ev = self.events.get(m.event)
            if self.device.type != "cuda":
                if ev is None and len(self.events) >= EVENTS_MAX:
                    raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"a session holds at most {EVENTS_MAX} timing events")
                self.events[m.event] = time.perf_counter_ns()
                return
            if ev is None:
                if len(self.events) >= EVENTS_MAX:
                    raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"a session holds at most {EVENTS_MAX} timing events")
                ev = self.events[m.event] = torch.cuda.Event(enable_timing=True)
            ev.record(torch.cuda.current_stream(self.device))
            return
        if op != S.OP_EVENT_ELAPSED:
            raise ReflopError(cpb.ERROR_PROTOCOL, f"unknown session runtime op {op}")
        start, end = self.events.get(m.event), self.events.get(m.end_event)
        if start is None or end is None:
            raise ReflopError(cpb.ERROR_BINDING, "the timing event is not recorded in this session")
        if self.device.type != "cuda":
            r.elapsed_ms = (end - start) / 1e6
            return
        # CUDA refuses the time of an event the GPU has not reached yet;
        # PyTorch's caller synchronizes first. Wait here for both.
        start.synchronize()
        end.synchronize()
        r.elapsed_ms = start.elapsed_time(end)

    def stats(self) -> wpb.WorkerStats:
        s = wpb.WorkerStats(handles=len(self.handles), graphs=len(self.programs) + len(self.unloaded),
                            executes=self.executes)
        if self.device.type == "cuda":
            s.device_memory_allocated = torch.cuda.memory_allocated(self.device)
            s.device_memory_reserved = torch.cuda.memory_reserved(self.device)
        try:
            with open("/proc/self/statm") as f:
                s.host_rss_bytes = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except OSError:
            pass
        return s

