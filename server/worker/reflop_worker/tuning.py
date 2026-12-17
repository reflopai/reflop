# SPDX-License-Identifier: Apache-2.0
"""The worker's tuning settings under reflop run (ADR-168).

TunableOp, the cuBLAS and cuBLASLt workspace sizes and the cuDNN benchmark
limit are process-wide in PyTorch. One worker serves one session, so here
they are the session's own, set and read with SessionRuntime ops in the
session's order.

- Turning TunableOp on needs the Owner's "tuning" allowance: tuning a GEMM
  holds the shared GPU for as long as the Guest's limits say. Every other
  setting takes effect only while TunableOp is on, or acts on this worker
  alone (the workspace sizes, which V5 charges, and the cuDNN benchmark
  limit), so it needs none.
- A results file is the Guest's. The worker signs each result it reports
  with an HMAC under a key reflopd derives for the identity
  (WorkerInit.tuning_key), and loads only results it signed, plus records
  with the Default solution, which name no algorithm. A solution name is an
  algorithm configuration that cuBLASLt is handed as is, so a Guest must not
  choose one.
- TunableOp reads results only from a file. reflopd passes the worker one
  file in its scratch directory for that (the worker writes only through
  descriptors reflopd passes): the checked records are written to it and
  loaded from its path.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re

import torch

from . import cost
from ._pb import compute_pb2 as cpb
from .errors import ReflopError

RESULTS_MAX = 1 << 16  # results in one reply or one file read
VALIDATORS_MAX = 64
UNTUNED_MAX_BYTES = 16 << 20
MAC_BYTES = 32
DEFAULT_SOLUTION = "Default"
DIMS_MASK_MAX = 15  # M, N, K and BATCH (torch.cuda.tunable._pack_dynamic_dims_mask)
_INT32 = 1 << 31
WORKSPACE_MAX = 1 << 62
# A record's fields: printable ASCII without commas, as TunableOp writes them.
_FIELD = re.compile(r"[\x21-\x2b\x2d-\x7e]{1,512}")
_MAC_PREFIX = b"reflop-tunableop-v1\n"


class LoadFile:
    """The file reflopd passes for TunableOp to read results from: a
    descriptor to write through and the path it has in the worker."""

    def __init__(self, fd: int, path: str) -> None:
        self.fd, self.path = fd, path

    def close(self) -> None:
        """For the in-process worker, whose file the client made: reflopd's
        worker keeps its descriptor until it exits."""
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def fill(self, data: bytes) -> None:
        if self.fd < 0:
            raise ReflopError(cpb.ERROR_INTERNAL, "the TunableOp results file is closed")
        # The descriptor must still be the file at path: TunableOp reads the path.
        st, at = os.fstat(self.fd), os.stat(self.path)
        if (st.st_dev, st.st_ino) != (at.st_dev, at.st_ino):
            raise ReflopError(cpb.ERROR_INTERNAL, "the TunableOp results file was replaced")
        os.ftruncate(self.fd, 0)
        view = memoryview(data)
        off = 0
        while off < len(view):
            off += os.pwrite(self.fd, view[off:], off)


def _int32(name: str, v: int) -> int:
    if not -_INT32 <= v < _INT32:
        raise ReflopError(cpb.ERROR_BINDING, f"{name} {v} is out of range")
    return v


def _int_field(t: cpb.TuningSettings, name: str) -> int:
    if name == "tunableop_max_tuning_duration_ms":
        return t.tunableop_max_tuning_duration_ms
    if name == "tunableop_max_tuning_iterations":
        return t.tunableop_max_tuning_iterations
    if name == "tunableop_cublaslt_algo_count":
        return t.tunableop_cublaslt_algo_count
    if name == "tunableop_rotating_buffer_mb":
        return t.tunableop_rotating_buffer_mb
    return t.cudnn_benchmark_limit


def _blinded(blind: bytes, mac: bytes) -> bytes:
    return hmac.new(blind, mac, hashlib.sha256).digest()


def _validators() -> list[tuple[str, str]]:
    return sorted((str(k), str(v)) for k, v in torch.cuda.tunable.get_validators())


def _check_field(what: str, s: str) -> None:
    if not _FIELD.fullmatch(s):
        raise ReflopError(cpb.ERROR_BINDING, f"a TunableOp record's {what} is not valid")


class Tuning:
    """One session worker's tuning settings and its TunableOp results."""

    def __init__(self, session, key: bytes, load: LoadFile | None) -> None:
        self.s = session
        self.key = key if len(key) >= MAC_BYTES else b""  # no key: nothing is signed, only Default loads
        self.load = load
        self.mask = 0
        self._mask_handle = None
        self.numerical_check = False  # PyTorch has no getter for it
        self.wanted = False  # the Guest turned TunableOp on; kept while the Owner takes tuning away
        props = torch.cuda.get_device_properties(session.device)
        # Bound into every signature with the validators, which may not
        # name the device on every PyTorch.
        self.device_id = f"{props.name}:{props.major}.{props.minor}"
        self.cublas = torch._C._cuda_getCublasWorkspaceSize()
        self.cublaslt = torch._C._cuda_getCublasLtWorkspaceSize()

    # ------------------------------------------------------------ settings

    def get(self, r: cpb.SessionRuntimeReply) -> None:
        tun, t = torch.cuda.tunable, r.tuning
        t.tunableop_enabled = tun.is_enabled()
        t.tunableop_tuning = tun.tuning_is_enabled()
        t.tunableop_record_untuned = tun.record_untuned_is_enabled()
        if hasattr(tun, "wildcard_fallback_is_enabled"):
            t.tunableop_wildcard_fallback = tun.wildcard_fallback_is_enabled()
        t.tunableop_max_tuning_duration_ms = tun.get_max_tuning_duration()
        t.tunableop_max_tuning_iterations = tun.get_max_tuning_iterations()
        if hasattr(tun, "get_cublaslt_requested_algo_count"):
            t.tunableop_cublaslt_algo_count = tun.get_cublaslt_requested_algo_count()
        t.tunableop_rotating_buffer_bytes = tun.get_rotating_buffer_size()
        t.tunableop_dynamic_dims_mask = self.mask
        t.cublas_workspace_bytes = torch._C._cuda_getCublasWorkspaceSize()
        t.cublaslt_workspace_bytes = torch._C._cuda_getCublasLtWorkspaceSize()
        t.cudnn_benchmark_limit = torch._C._cuda_get_cudnn_benchmark_limit()
        t.conv_benchmark_empty_cache = torch._C._cuda_get_conv_benchmark_empty_cache()
        for k, v in torch.cuda.tunable.get_validators():  # in PyTorch's order
            r.tunableop_validators.add(key=str(k), value=str(v))

    def set(self, t: cpb.TuningSettings) -> None:
        """Apply the fields t has. Every value is checked before any is
        applied, so a refused request changes nothing."""
        tun = torch.cuda.tunable
        if t.HasField("tunableop_enabled") and t.tunableop_enabled:
            self.s._allowed("tuning")
        if t.HasField("tunableop_wildcard_fallback") and not hasattr(tun, "wildcard_fallback_enable"):
            raise ReflopError(cpb.ERROR_BINDING, "this worker's PyTorch has no TunableOp wildcard fallback")
        if t.HasField("tunableop_cublaslt_algo_count") and not hasattr(tun, "set_cublaslt_requested_algo_count"):
            raise ReflopError(cpb.ERROR_BINDING, "this worker's PyTorch has no cuBLASLt algorithm count")
        if t.HasField("tunableop_dynamic_dims_mask"):
            if t.tunableop_dynamic_dims_mask > DIMS_MASK_MAX:
                raise ReflopError(cpb.ERROR_BINDING, f"a dynamic dims mask is at most {DIMS_MASK_MAX}")
            if t.tunableop_dynamic_dims_mask and not hasattr(torch._C, "_cuda_tunableop_push_dynamic_dims_mask"):
                raise ReflopError(cpb.ERROR_BINDING, "this worker's PyTorch has no TunableOp dynamic dims mask")
        for what, name in (("max tuning duration", "tunableop_max_tuning_duration_ms"),
                           ("max tuning iterations", "tunableop_max_tuning_iterations"),
                           ("cuBLASLt algorithm count", "tunableop_cublaslt_algo_count"),
                           ("rotating buffer size", "tunableop_rotating_buffer_mb"),
                           ("cuDNN benchmark limit", "cudnn_benchmark_limit")):
            if t.HasField(name):
                _int32(what, _int_field(t, name))
        if (t.HasField("cublas_workspace_bytes") and t.cublas_workspace_bytes >= WORKSPACE_MAX) or (
                t.HasField("cublaslt_workspace_bytes") and t.cublaslt_workspace_bytes >= WORKSPACE_MAX):
            raise ReflopError(cpb.ERROR_BINDING, "a cuBLAS workspace that size is not valid")
        # PyTorch's own check, made here so that it refuses before any change.
        if t.HasField("tunableop_numerical_check") and not (t.tunableop_atol > 0 and t.tunableop_rtol > 0):
            raise ReflopError(cpb.ERROR_BINDING, "Numerical check tolerances must be positive. "
                              f"Got atol={t.tunableop_atol}, rtol={t.tunableop_rtol}")

        before = self._state()
        try:
            self._apply(t)
        finally:
            # Also after an unexpected refusal by PyTorch midway: V5's charge
            # and the recorded graphs follow what PyTorch uses now.
            self._settle(before)

    def _apply(self, t: cpb.TuningSettings) -> None:
        tun = torch.cuda.tunable
        if t.HasField("tunableop_enabled"):
            tun.enable(t.tunableop_enabled)
            self.wanted = t.tunableop_enabled
        if t.HasField("tunableop_tuning"):
            tun.tuning_enable(t.tunableop_tuning)
        if t.HasField("tunableop_record_untuned"):
            tun.record_untuned_enable(t.tunableop_record_untuned)
        if t.HasField("tunableop_wildcard_fallback"):
            tun.wildcard_fallback_enable(t.tunableop_wildcard_fallback)
        if t.HasField("tunableop_max_tuning_duration_ms"):
            tun.set_max_tuning_duration(t.tunableop_max_tuning_duration_ms)
        if t.HasField("tunableop_max_tuning_iterations"):
            tun.set_max_tuning_iterations(t.tunableop_max_tuning_iterations)
        if t.HasField("tunableop_cublaslt_algo_count"):
            tun.set_cublaslt_requested_algo_count(t.tunableop_cublaslt_algo_count)
        if t.HasField("tunableop_rotating_buffer_mb"):
            tun.set_rotating_buffer_size(t.tunableop_rotating_buffer_mb)
        if t.HasField("tunableop_numerical_check"):
            tun.set_numerical_check_tolerances(t.tunableop_numerical_check, t.tunableop_atol, t.tunableop_rtol)
            self.numerical_check = t.tunableop_numerical_check
        if t.HasField("tunableop_dynamic_dims_mask"):
            self._set_mask(t.tunableop_dynamic_dims_mask)
        if t.HasField("cudnn_benchmark_limit"):
            torch._C._cuda_set_cudnn_benchmark_limit(t.cudnn_benchmark_limit)
        if t.HasField("conv_benchmark_empty_cache"):
            torch._C._cudnn_set_conv_benchmark_empty_cache(t.conv_benchmark_empty_cache)
        if t.reset_cublas_workspace:
            torch._C._cuda_resetCublasWorkspaceSize()
        if t.reset_cublaslt_workspace:
            torch._C._cuda_resetCublasLtWorkspaceSize()
        if t.HasField("cublas_workspace_bytes"):
            torch._C._cuda_setCublasWorkspaceSize(t.cublas_workspace_bytes)
        if t.HasField("cublaslt_workspace_bytes"):
            torch._C._cuda_setCublasLtWorkspaceSize(t.cublaslt_workspace_bytes)

    def _state(self) -> tuple:
        return torch.cuda.tunable.is_enabled(), self.cublas, self.cublaslt, cost.charge_version()

    def _settle(self, before: tuple) -> None:
        tun = torch.cuda.tunable
        # What PyTorch uses now, in case it adjusted a value.
        self.cublas = torch._C._cuda_getCublasWorkspaceSize()
        self.cublaslt = torch._C._cuda_getCublasLtWorkspaceSize()
        # What a GEMM tuned now allocates (cost.tuning_bytes): its rotating
        # buffer is get_rotating_buffer_size(), what PyTorch uses after its
        # own checks.
        tuning = None
        if tun.is_enabled() and tun.tuning_is_enabled():
            tuning = (max(0, tun.get_rotating_buffer_size()), self.numerical_check)
        cost.set_gemm_charge(self.cublas, self.cublaslt, tuning)
        if self._state() != before:
            # Graphs this worker recorded keep the algorithms and workspaces
            # chosen when they were recorded: record them again, as each
            # eager call would choose now. The other settings change only
            # how shapes not tuned yet are tuned, which happens in the eager
            # runs before a graph is recorded (no tuning during a capture).
            self._drop_graphs()

    def allowed(self, tuning: bool) -> None:
        """The Owner changed the tuning allowance while the session runs.
        Taken away, TunableOp is off at once: GEMMs use PyTorch's default
        kernels again. Given back, it is on again if the Guest had it on."""
        tun = torch.cuda.tunable
        on = tuning and self.wanted
        if tun.is_enabled() != on:
            before = self._state()
            try:
                tun.enable(on)
            finally:
                self._settle(before)

    def _set_mask(self, mask: int) -> None:
        # TunableOp's mask stack is per thread: the worker runs every
        # execute on this one, and keeps at most the innermost mask pushed.
        if self._mask_handle is not None:
            torch._C._cuda_tunableop_pop_dynamic_dims_mask(self._mask_handle)
            self._mask_handle = None
        if mask:
            self._mask_handle = torch._C._cuda_tunableop_push_dynamic_dims_mask(mask)
        self.mask = mask

    def _drop_graphs(self) -> None:
        if self.s.graphs is not None:
            self.s.graphs.drop_all()

    # ------------------------------------------------------------- results

    def _mac(self, validators, op: str, params: str, solution: str) -> bytes:
        h = hmac.new(self.key, _MAC_PREFIX, hashlib.sha256)
        h.update(f"DEVICE={self.device_id}\n".encode())
        for k, v in validators:
            h.update(f"{k}={v}\n".encode())
        h.update(f"{op},{params},{solution}".encode())
        return h.digest()

    def results(self, r: cpb.SessionRuntimeReply) -> None:
        """The results TunableOp holds, each signed, and the GEMMs it
        recorded untuned."""
        val = _validators()
        res = torch.cuda.tunable.get_results()
        if len(res) > RESULTS_MAX:
            raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"TunableOp holds more than {RESULTS_MAX} results")
        for k, v in torch.cuda.tunable.get_validators():  # in PyTorch's order, for the file
            r.tunableop_validators.add(key=str(k), value=str(v))
        for op, params, solution, ms in res:
            x = r.tunableop_results.add(op_signature=op, params_signature=params, solution=solution, time_ms=ms)
            if self.key:
                x.mac = self._mac(val, op, params, solution)
        r.tunableop_untuned.extend(_untuned(self.s.device))

    def read(self, m: cpb.SessionRuntime, r: cpb.SessionRuntimeReply) -> None:
        """Load a results file the Guest read: like read_file, false when
        its validators are not this worker's; records this worker did not
        sign are refused, or dropped when the Guest asks."""
        if (len(m.tunableop_validators) > VALIDATORS_MAX or len(m.tunableop_results) > RESULTS_MAX
                or len(m.tunableop_macs) > RESULTS_MAX):
            raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"a TunableOp results file has at most {RESULTS_MAX} records")
        val = _validators()
        theirs = sorted((v.key, v.value) for v in m.tunableop_validators)
        if theirs != val:
            r.tunableop_read = False  # TunableOp's answer for a file of another runtime or GPU
            return
        # The Guest chose these: compare blinded, so the time a lookup takes
        # tells nothing about the MACs this worker computes.
        blind = os.urandom(32)
        macs = {_blinded(blind, bytes(x)) for x in m.tunableop_macs if len(x) == MAC_BYTES}
        lines = [f"Validator,{k},{v}\n" for k, v in val]
        for i, x in enumerate(m.tunableop_results):
            op, params, solution = x.op_signature, x.params_signature, x.solution
            _check_field("operator", op)
            _check_field("parameters", params)
            _check_field("solution", solution)
            signed = bool(self.key) and _blinded(blind, self._mac(val, op, params, solution)) in macs
            if solution != DEFAULT_SOLUTION and not signed:
                if m.tunableop_skip_unsigned:
                    r.tunableop_refused += 1
                    r.tunableop_refused_records.append(i)
                    continue
                raise ReflopError(cpb.ERROR_PERMISSION_DENIED,
                                  f"the TunableOp result {op},{params},{solution} was not found by this reFLOP "
                                  "Owner's workers for you, so its solution cannot be loaded")
            ms = x.time_ms if x.time_ms == x.time_ms and abs(x.time_ms) < 1e300 else 0.0
            lines.append(f"{op},{params},{solution},{ms!r}\n")
        if self.load is None:
            raise ReflopError(cpb.ERROR_INTERNAL, "this worker has no file to load TunableOp results from")
        self.load.fill("".join(lines).encode())
        try:
            r.tunableop_read = bool(torch.cuda.tunable.read_file(self.load.path))
        finally:
            self.load.fill(b"")
        self._drop_graphs()

    def clear(self) -> None:
        torch._C._cuda_tunableop_clear_all()
        self._drop_graphs()


def _untuned(device: torch.device) -> list[str]:
    """The GEMMs TunableOp recorded untuned, from the file it appends them
    to: PYTORCH_TUNABLEOP_UNTUNED_FILENAME or its default name, with the
    device ordinal inserted, in the working directory (reflopd's worker
    runs in the session's scratch directory)."""
    name = os.environ.get("PYTORCH_TUNABLEOP_UNTUNED_FILENAME") or "tunableop_untuned.csv"
    base, ext = os.path.splitext(name)
    path = f"{base}{device.index or 0}{ext}"
    try:
        with open(path, "rb") as f:
            data = f.read(UNTUNED_MAX_BYTES + 1)
    except FileNotFoundError:
        return []
    if len(data) > UNTUNED_MAX_BYTES:
        raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"TunableOp recorded over {UNTUNED_MAX_BYTES} bytes of untuned GEMMs")
    out = []
    for line in data.decode("ascii", "replace").splitlines():
        if line and len(line) <= 4096 and line.isprintable():
            out.append(line)
    return out
