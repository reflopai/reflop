# SPDX-License-Identifier: Apache-2.0
"""CUDA runtime entry points that have a logical analogue under reflop run.

The shim exposes one logical CUDA device, cuda:0, backed by the Owner's
worker (ADR-157). These entry points answer for that device: the private
device bindings, initialization and fork state, NVTX markers and the CUDA
status helpers on a Guest without a CUDA runtime, the sync-debug mode, and
the CUDA build of the Owner's worker. Each one behaves as PyTorch does on a
machine with one CUDA device.
"""

from __future__ import annotations

import os
import types
import warnings
from functools import wraps
from operator import index

import torch

from . import _syncs, session
from ._pb import capabilities_pb2 as kpb
from ._pb import graph_pb2 as gpb
from .device import BACKEND
from .errors import ReflopError, sanitize

_FORK_ERROR = ("Cannot re-initialize CUDA in forked subprocess. To use CUDA with multiprocessing, "
               "you must use the 'spawn' start method")


def in_bad_fork() -> bool:
    """A reFLOP session was open when this process was forked from its parent.
    The child must not use the parent's connection: PyTorch raises the same
    way for a CUDA context inherited through fork. The session module's fork
    hook sets it (GH#325)."""
    return session.in_bad_fork()


def _install_bindings(ordinal, target_session, open_session, reset_ready) -> None:
    C, cuda = torch._C, torch.cuda
    # torch.cuda._is_compiled() reports how PyTorch was built by checking for
    # _cuda_getDeviceCount. Keep that answer when the binding is added below.
    compiled = cuda._is_compiled()
    cuda._is_compiled = lambda: compiled

    def lazy_init():
        if in_bad_fork():
            raise RuntimeError(_FORK_ERROR)
        target_session()

    def set_device(device):
        ordinal(index(device), optional=False)

    def exchange(device):
        device = index(device)
        if device < 0:
            return -1
        ordinal(device)
        return 0

    def maybe_exchange(device):
        # The same answer, from a function of its own: Dynamo keeps a handler
        # per function and refuses one registered twice (ADR-164).
        return exchange(device)

    def has_primary_context(device):
        ordinal(index(device), optional=False)
        return open_session() is not None and not in_bad_fork()

    def synchronize():
        if in_bad_fork():
            raise RuntimeError(_FORK_ERROR)
        sess = open_session()
        if sess is not None:
            sess.synchronize()

    def clear_cublas_workspaces():
        # The worker's environment never sets TORCH_CUBLAS_WORKSPACE_CACHE,
        # so its PyTorch keeps no cached cuBLAS workspaces and a clear there
        # frees nothing (ADR-161). Native PyTorch does not initialize CUDA
        # for it either.
        return None

    bindings = {
        "_cuda_getDevice": lambda: 0,
        "_cuda_getDeviceCount": lambda: 1,
        "_cuda_setDevice": set_device,
        "_cuda_exchangeDevice": exchange,
        "_cuda_maybeExchangeDevice": maybe_exchange,
        "_cuda_hasPrimaryContext": has_primary_context,
        "_cuda_isInBadFork": in_bad_fork,
        "_cuda_synchronize": synchronize,
        "_cuda_clearCublasWorkspaces": clear_cublas_workspaces,
    }
    for name, fn in bindings.items():
        fn.__name__ = fn.__qualname__ = name
        setattr(C, name, fn)
    cuda._exchange_device = exchange
    cuda._maybe_exchange_device = maybe_exchange
    cuda._is_in_bad_fork = in_bad_fork
    cuda._lazy_init = lazy_init
    cuda.init = lazy_init
    cuda.is_initialized = lambda: open_session() is not None and not in_bad_fork()
    # torch.cuda.memory and torch.cuda.random import these names from
    # torch.cuda when they load: point their copies at the shim's too.
    for mod in (cuda.memory, cuda.random):
        for name in ("is_initialized", "_lazy_init", "device_count", "current_device"):
            if hasattr(mod, name):
                setattr(mod, name, getattr(cuda, name))
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=reset_ready)


class _NVTX:
    """NVTX on a Guest whose PyTorch has no NVTX library: what the library
    returns when no profiler is attached. The Guest cannot attach one to the
    Owner's GPU."""

    @staticmethod
    def _message(msg):
        if not isinstance(msg, str):
            raise TypeError(f"NVTX messages must be str, got {type(msg).__name__}")

    @staticmethod
    def rangePushA(msg):
        _NVTX._message(msg)
        return -2  # NVTX_NO_PUSH_POP_TRACKING

    @staticmethod
    def rangePop():
        return -2

    @staticmethod
    def rangeStartA(msg):
        _NVTX._message(msg)
        return 0

    @staticmethod
    def rangeEnd(range_id):
        index(range_id)

    @staticmethod
    def markA(msg):
        _NVTX._message(msg)


def _install_nvtx() -> None:
    # torch.cuda.nvtx defines _NVTXStub, whose calls raise, when its PyTorch
    # has no NVTX library (CPU builds).
    if hasattr(torch.cuda.nvtx, "_NVTXStub"):
        torch.cuda.nvtx._nvtx = _NVTX()


class _CudaErrorCode(int):
    pass


_CudaErrorCode.success = _CudaErrorCode(0)


def _error_string(code) -> str:
    if int(code) == 0:
        return "no error"
    return "CUDA runtime error (no CUDA runtime on this Guest to describe the code)"


def _install_cudart() -> None:
    # torch.cuda.CudaError and check_error look up their message in the CUDA
    # runtime. A Guest without one gets the codes, not CUDA's descriptions.
    if torch.cuda._cudart is None:
        torch.cuda._cudart = types.SimpleNamespace(cudaError=_CudaErrorCode, cudaGetErrorString=_error_string)


def _install_sync_debug() -> None:
    warned = False

    def get_mode():
        return _syncs.debug_mode

    def set_mode(mode):
        nonlocal warned
        mode = index(mode)
        if mode not in (0, 1, 2):
            raise RuntimeError("invalid value of debug_mode, expected one of 0,1,2")
        if not warned:
            warned = True
            warnings.warn("Synchronization debug mode is a prototype feature and does not yet detect all "
                          "synchronizing operations", UserWarning, stacklevel=3)
        _syncs.set_debug_mode(mode)

    get_mode.__name__ = get_mode.__qualname__ = "_cuda_get_sync_debug_mode"
    set_mode.__name__ = set_mode.__qualname__ = "_cuda_set_sync_debug_mode"
    torch._C._cuda_get_sync_debug_mode = get_mode
    torch._C._cuda_set_sync_debug_mode = set_mode


_NO_CUDA_BUILD = kpb.CudaBuild()
_ARCH_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_ :+-")  # sm_90a, gfx90a:sramecc+:xnack-


def _install_build_probes(target_session, device_info) -> None:
    """Build questions about CUDA answered for the Owner's worker, which runs
    the CUDA work. Without its report (an older reflopd, or a CPU device)
    each call gives PyTorch's own answer, as before."""
    cudnn, backends_cuda, cuda, nccl = torch.backends.cudnn, torch.backends.cuda, torch.cuda, torch.cuda.nccl

    def report():
        sess = target_session()
        if sess.gdevice.kind != gpb.DEVICE_CUDA:
            return _NO_CUDA_BUILD  # a CPU device runs the "cuda" work: no cuDNN, NCCL or CUDA targets
        info = device_info(sess)
        return info.cuda_build if info.HasField("cuda_build") else None

    def arch_flags(build):
        flags = build.arch_flags
        if len(flags) > 4096 or not set(flags) <= _ARCH_CHARS:
            raise ReflopError("the reFLOP Owner reported an invalid CUDA architecture list")
        return flags

    def answer(original, from_build, name=None):
        @wraps(original) if original is not None else (lambda f: f)
        def probe(*args, **kwargs):
            build = report()
            if build is not None:
                return from_build(build, *args, **kwargs)
            if original is None:
                raise ReflopError(f"torch._C.{name} needs reflopd 0.8.6 or newer on the Owner")
            return original(*args, **kwargs)

        if original is None:
            probe.__name__ = probe.__qualname__ = name
        return probe

    cudnn.is_available = answer(cudnn.is_available, lambda b: b.HasField("cudnn_version"))
    cudnn.version = answer(cudnn.version, lambda b: b.cudnn_version if b.HasField("cudnn_version") else None)
    backends_cuda.is_flash_attention_available = answer(
        backends_cuda.is_flash_attention_available, lambda b: b.flash_attention)

    # Per-tensor attention eligibility: what the worker's reflop.sdpa runs
    # for reflop tensors (ADR-172); other tensors get PyTorch's answer.
    def can_use(original, which):
        @wraps(original)
        def check(params, debug=False):
            from . import attention
            from .tensor import RemoteTensor

            if not isinstance(params.query, RemoteTensor):
                return original(params, debug)
            sess = params.query._rf_storage.session  # its own session's worker answers
            n = sess.conn.numerics
            r = attention.can_use(params, which, bool(debug), sess, bool(n is not None and n.deterministic))
            return original(params, debug) if r is NotImplemented else r
        return check

    for which in ("flash", "efficient", "cudnn"):
        name = f"can_use_{which}_attention"
        original = backends_cuda.__dict__.get(name)
        if original is not None:
            setattr(backends_cuda, name, can_use(original, which))
    # get_gencode_flags() reads torch.cuda.get_arch_list at call time.
    arch_list = cuda.get_arch_list
    has_arch_flags = hasattr(torch._C, "_cuda_getArchFlags")

    @wraps(arch_list)
    def native_arch_list():
        # A PyTorch without CUDA has no architectures. From 2.13 its own
        # get_arch_list says so (it checks _is_compiled()); before, it checks
        # is_available(), True under the shim, and then calls the CUDA
        # binding it does not have (GH#337).
        return arch_list() if has_arch_flags else []

    cuda.get_arch_list = answer(native_arch_list, lambda b: arch_flags(b).split())

    def nccl_version(build):
        if not build.HasField("nccl_version"):
            raise ReflopError("torch.cuda.nccl.version is unavailable: the reFLOP Owner's device has no NCCL")
        v = build.nccl_version
        version = (v >> 32, (v >> 16) & 65535, v & 65535)
        suffix = sanitize(build.nccl_version_suffix, 32)
        return (*version, suffix) if suffix else version

    nccl.version = answer(nccl.version, nccl_version)

    for name, from_build in (
        ("_cuda_getArchFlags", lambda b: arch_flags(b) or None),
        ("_cuda_getCompiledVersion", lambda b: b.compiled_cuda_version),
        ("_cuda_getHipblasltVersion", lambda b: b.hipblaslt_version if b.HasField("hipblaslt_version") else None),
    ):
        setattr(torch._C, name, answer(getattr(torch._C, name, None), from_build, name))

    acceptable = cudnn.is_acceptable

    @wraps(acceptable)
    def is_acceptable(tensor):
        if not torch._C._get_cudnn_enabled():
            return False
        if tensor.device.type not in ("cuda", BACKEND) or tensor.dtype not in cudnn.CUDNN_TENSOR_DTYPES:
            return False
        if tensor.device.type == "cuda":
            return acceptable(tensor)
        build = report()
        if build is None:
            return acceptable(tensor)
        if not build.HasField("cudnn_version"):
            warnings.warn("PyTorch was compiled without cuDNN/MIOpen support. To use cuDNN/MIOpen, rebuild "
                          "PyTorch making sure the library is visible to the build system.", stacklevel=2)
            return False
        return True

    cudnn.is_acceptable = is_acceptable


def install(ordinal, target_session, open_session, reset_ready, device_info) -> None:
    _install_bindings(ordinal, target_session, open_session, reset_ready)
    _install_nvtx()
    _install_cudart()
    _install_sync_debug()
    _install_build_probes(target_session, device_info)
