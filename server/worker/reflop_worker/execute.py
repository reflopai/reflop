# SPDX-License-Identifier: Apache-2.0
"""Stages E1–E3 (PLAN.md §9.2–9.3): bind, check, execute.

Dispatch is through the static table only (I2): node.op.fn is a PyTorch
OpOverload referenced by literal name in generated code, or a native
implementation from natives.IMPL.
"""

from __future__ import annotations

import hashlib
import math
import time

import torch
from torch.utils._pytree import tree_flatten

from . import cost, dtypes, meta, natives, validators, writes
from ._pb import compute_pb2 as cpb
from ._pb import graph_pb2 as gpb
from .errors import FatalError, ReflopError
from .graph import Program, Ref, ScalarRef
from .handles import check_new
from .ops_generated import FLAG_UNINIT

E1 = cpb.STAGE_E1_BINDINGS
E3 = cpb.STAGE_E3_EXECUTE


def binding_error(msg: str) -> ReflopError:
    return ReflopError(cpb.ERROR_BINDING, msg, E1)


def tensor_from_bytes(data, dt: torch.dtype, shape, device, owned: bool = False) -> torch.Tensor:
    """owned: data is a bytearray nobody else uses; it becomes the tensor's
    memory instead of being copied."""
    n = dtypes.numel_checked(shape, 1 << 62)
    need = n * dtypes.itemsize(dt)
    if len(data) != need:
        raise binding_error(f"tensor data has {len(data)} bytes, expected {need}")
    if need == 0:
        return torch.empty(shape, dtype=dt, device=device)
    buf = data if owned and isinstance(data, bytearray) else bytearray(data)
    t = dtypes.canonical_bool_(torch.frombuffer(buf, dtype=torch.uint8).view(dt).reshape(shape))
    r = validators.measure(t) if dt in validators.INT_DTYPES else None  # on the host: no device sync later
    out = t.to(device)
    validators.set_range(out, r)
    return out


# Ops whose integer output takes values from their first input only, so a
# verified range carries over (no device synchronization needed).
RANGE_PRESERVING = {
    "aten.view.default", "aten._unsafe_view.default", "aten.reshape.default", "aten.clone.default",
    "aten.contiguous.default", "aten.alias.default", "aten.detach.default", "aten.expand.default",
    "aten.permute.default", "aten.t.default", "aten.transpose.int", "aten.squeeze.dim", "aten.squeeze.dims",
    "aten.unsqueeze.default", "aten.select.int", "aten.slice.Tensor", "aten.flatten.using_ints",
    "aten.index_select.default", "aten.gather.default", "aten.repeat.default", "aten.cat.default",
    "aten.split_with_sizes.default", "aten.split.Tensor", "aten.unbind.int", "aten.flip.default",
    "aten.roll.default", "aten.lift_fresh_copy.default", "aten.diagonal.default", "aten.narrow.default",
    "reflop.dataset_gather.default",
}

# Max pools whose second output (indices) holds flat positions in the
# input's spatial dims: name -> number of spatial dims.
MAX_POOL = {"aten.max_pool2d_with_indices.default": 2, "aten.max_pool3d_with_indices.default": 3}
ADAPTIVE_MAX_POOL = {"aten.adaptive_max_pool2d.default": 2, "aten.adaptive_max_pool3d.default": 3}

# arange with integer arguments: its values follow from the arguments alone.
ARANGE = {"aten.arange.default", "aten.arange.start", "aten.arange.start_step"}

# Every op propagate_range can give a range to; it is not called for others.
RANGE_SOURCES = RANGE_PRESERVING | {"aten._to_copy.default", "aten.randperm.default", "reflop.randperm_seeded.default",
                                    "aten.argmax.default", "aten.argmin.default"} | set(MAX_POOL) | set(ADAPTIVE_MAX_POOL) \
    | ARANGE


def _spatial(v, n: int, default=None) -> list | None:
    """An int[n] pooling argument as n values (PyTorch also takes one value,
    and an empty stride means the kernel size)."""
    v = list(v) if isinstance(v, (list, tuple)) else [v]
    if not v and default is not None:
        return default
    if len(v) == 1:
        v = v * n
    return v if len(v) == n and all(isinstance(x, int) for x in v) else None


def windows_cover_input(size: int, out: int, k: int, s: int, p: int, d: int) -> bool:
    """True if every one of the `out` pooling windows along one dim holds an
    input element. A window that lies entirely in the padding (possible with
    dilation) leaves its index at the kernels' start value, which can be past
    the input: max_pool2d_with_indices(1x1 input, kernel 2, padding 1,
    dilation 2) returns index 2. The CPU and CUDA kernels both start at the
    window's first element at or after 0, stepping by the dilation."""
    if out <= 0:
        return True
    if k <= 0 or s <= 0 or d <= 0 or p < 0 or (out - 1) * s - p >= size:
        return False
    for o in range(out):  # only windows that start in the padding can be empty
        start = o * s - p
        if start >= 0:
            break
        first = start + (-start + d - 1) // d * d
        if first >= min(start + d * (k - 1) + 1, size):
            return False
    return True


def pool_index_range(node, pos: list, outs: list):
    """(0, n - 1), n the input's spatial numel, for a max pool's indices when
    every index is provably a position in the input, else None (the indices
    are then measured where they are used). ADR-065."""
    name = node.op.name
    spatial = MAX_POOL.get(name) or ADAPTIVE_MAX_POOL.get(name)
    if len(outs) != 2 or not pos or not isinstance(pos[0], torch.Tensor):
        return None
    x, o = pos[0], outs[0]
    if x.dim() < spatial or o.dim() < spatial:
        return None
    sizes, osizes = tuple(x.shape[-spatial:]), tuple(o.shape[-spatial:])
    n = math.prod(sizes)
    if n == 0:
        return None
    if name in MAX_POOL:
        a = validators._named(node, pos, {})
        k = _spatial(a["kernel_size"], spatial)
        if k is None:
            return None
        s = _spatial(a["stride"], spatial, default=k)
        p, d = _spatial(a["padding"], spatial), _spatial(a["dilation"], spatial)
        if s is None or p is None or d is None:
            return None
        if not all(windows_cover_input(sizes[i], osizes[i], k[i], s[i], p[i], d[i]) for i in range(spatial)):
            return None
    # Adaptive windows run from floor(i * size / out) to ceil((i + 1) * size / out): never empty.
    return 0, n - 1


def arange_range(pos: list, out: torch.Tensor):
    """(min, max) of an integer arange output, from its arguments: end, or
    start and end, or start, end and step. None unless every argument is a
    Python int, the output holds exactly the values range(start, end, step)
    gives, and they all fit its dtype (an explicit narrow dtype could wrap)."""
    args = list(pos[:3])
    if not args or not all(type(v) is int for v in args):
        return None
    start, end, step = (0, args[0], 1) if len(args) == 1 else (args[0], args[1], args[2] if len(args) == 3 else 1)
    if step == 0 or out.dtype not in validators.INT_DTYPES or out.dtype == torch.bool:
        return None
    r = range(start, end, step)
    if len(r) == 0 or len(r) != out.numel():
        return None
    lo, hi = min(r[0], r[-1]), max(r[0], r[-1])
    info = torch.iinfo(out.dtype)
    if lo < info.min or hi > info.max:
        return None
    return lo, hi


def propagate_range(node, pos: list, outs: list) -> None:
    name = node.op.name
    src = None
    if name in RANGE_PRESERVING and pos:
        a = pos[0]
        if isinstance(a, list):  # cat
            rs = [validators.known_range(x) for x in a if isinstance(x, torch.Tensor)]
            if rs and all(r is not None for r in rs):
                src = (min(r[0] for r in rs), max(r[1] for r in rs))
        elif isinstance(a, torch.Tensor) or hasattr(a, "value_range"):
            src = a.value_range if hasattr(a, "value_range") else validators.known_range(a)
            if isinstance(a, torch.Tensor) and outs and outs[0].dtype != a.dtype:
                src = None
    elif name == "aten._to_copy.default" and pos and isinstance(pos[0], torch.Tensor) and outs:
        r = validators.known_range(pos[0])
        o = outs[0]
        if r is not None and o.dtype in validators.INT_DTYPES and o.dtype != torch.bool:
            info = torch.iinfo(o.dtype)
            if info.min <= r[0] and r[1] <= info.max:
                src = r
    elif name in ("aten.randperm.default", "reflop.randperm_seeded.default") and pos:
        src = (0, max(int(pos[0]) - 1, 0))
    elif name in ("aten.argmax.default", "aten.argmin.default") and pos:
        src = (0, max(pos[0].numel() - 1, 0))
    elif name in ARANGE and outs:
        src = arange_range(pos, outs[0])
    elif name in MAX_POOL or name in ADAPTIVE_MAX_POOL:
        # Only the indices: the values output is the input's dtype, which
        # can be an integer type with any values.
        r = pool_index_range(node, pos, outs)
        if r is not None:
            validators.set_range(outs[1], r)
        return
    if src is not None:
        for o in outs:
            validators.set_range(o, src)


def oom_message(e: BaseException) -> str:
    """Keep only the failed allocation: PyTorch's full OOM text names other
    processes and their memory use, which would leak across tenants."""
    import re

    m = re.search(r"Tried to allocate [0-9.]+ [KMGT]?i?B", str(e))
    return (m.group(0) if m else "allocation failed") + "; the device is shared with other sessions"


def _ctc_log_alpha(node, pos, kw, flat) -> None:
    """_ctc_loss leaves log_alpha unwritten past each input length and past
    2 * target_length + 1 (the CUDA kernel skips an empty input entirely),
    so those entries hold stale memory (I13). Fill them with -inf, the value
    both kernels write outside the lattice; the backward reads only the
    written region."""
    a = validators._named(node, pos, kw)
    la = flat[1]
    dev = la.device

    def lengths(x):
        if isinstance(x, torch.Tensor):
            return x.to(device=dev, dtype=torch.long).reshape(-1, 1, 1)
        return torch.tensor(x, dtype=torch.long, device=dev).reshape(-1, 1, 1)

    il, tl = lengths(a["input_lengths"]), lengths(a["target_lengths"])
    _, t, s = la.shape
    la.masked_fill_(torch.arange(t, device=dev).reshape(1, t, 1) >= il, float("-inf"))
    la.masked_fill_(torch.arange(s, device=dev).reshape(1, 1, s) > 2 * tl, float("-inf"))


# Kernel outputs fixed up after the kernel, before anything reads them.
POST = {"aten._ctc_loss.default": _ctc_log_alpha, "aten._ctc_loss.Tensor": _ctc_log_alpha}


def _contiguous(node, pos, kw, names) -> None:
    """Pass the named tensor arguments contiguous."""
    args = [s.name for s in node.op.args if not s.kwarg_only]
    for name in names:
        if name in args:
            i = args.index(name)
            if isinstance(pos[i], torch.Tensor):
                pos[i] = pos[i].contiguous()
        elif isinstance(kw.get(name), torch.Tensor):
            kw[name] = kw[name].contiguous()


# Arguments these kernels read as if they were contiguous, on the CPU, CUDA
# or both: an expanded or sliced view of one paired the wrong elements and
# gave wrong results (found by the graph fuzzer, ADR-095). The validators
# check the view; the kernel gets a copy with exactly those elements. The
# copy is budgeted (cost.input_copy_bytes) and costs nothing for a
# contiguous argument. tests/security/corpus/test_strided_inputs.py runs
# every seed with strided views of each argument, so a new op or a PyTorch
# upgrade that needs an entry here fails it.
CONTIGUOUS = {
    "aten.adaptive_max_pool3d_backward.default": ("indices",),
    "aten.max_unpool3d.default": ("indices",),
    "aten._embedding_bag.default": ("indices", "offsets"),
    # It calls _embedding_bag_dense_backward inside ATen, below PRE, so it
    # needs every argument that one reads as contiguous (BUGS #136).
    "aten._embedding_bag_backward.default": ("bag_size", "maximum_indices"),
    "aten._embedding_bag_dense_backward.default": ("bag_size", "maximum_indices"),
    "aten.native_layer_norm_backward.default": ("mean", "rstd"),
    "aten._fused_rms_norm_backward.default": ("rstd",),
    "aten._weight_norm_interface.default": ("v", "g"),
    "aten._weight_norm_interface_backward.default": ("grad_w",),
    "aten._ctc_loss_backward.default": ("neg_log_likelihood",),
    "aten._ctc_loss_backward.Tensor": ("neg_log_likelihood",),
    # CPU kernels that read past a view expanded along the reduced or head
    # dimension: worker heap memory came back as values (BUGS #136).
    "aten.median.dim": ("self",),
    "aten.nanmedian.dim": ("self",),
    "aten._scaled_dot_product_flash_attention_for_cpu_backward.default": ("out",),
}


def _contiguous_args(names):
    def pre(node, pos, kw, cuda) -> None:
        _contiguous(node, pos, kw, names)
    return pre


def _embedding_bag_contiguous(node, pos, kw, cuda) -> None:
    """The CPU kernel's sum-mode fast path, which returns an empty
    offset2bag, also depends on the strides of weight and
    per_sample_weights. Metas carry no strides the worker checks (E1), so
    pass both contiguous: then outmeta.py predicts the shape from the
    dtype and padding_idx alone."""
    _contiguous(node, pos, kw, CONTIGUOUS["aten._embedding_bag.default"])
    if not cuda:
        _contiguous(node, pos, kw, ("weight", "per_sample_weights"))


# Kernel arguments adjusted before the kernel runs.
PRE = {**{op: _contiguous_args(names) for op, names in CONTIGUOUS.items()},
       "aten._embedding_bag.default": _embedding_bag_contiguous}


def _foreach_pow_scalar_and_tensor(base, exponent):
    """CUDA's _foreach_pow fast path (one dtype on one device) raises a
    float base to integer exponents in the integer dtype; pow, the CPU and
    the meta kernel give the promoted float dtype that V4 validated (BUGS
    #127). That case runs as one pow per tensor; every other call keeps the
    fused kernel (torch.optim's foreach Adam raises betas to float steps)."""
    floating = (isinstance(base, (float, complex)) or isinstance(base, torch.Tensor)
                and (base.is_floating_point() or base.is_complex()))
    if floating and any(not (e.is_floating_point() or e.is_complex()) for e in exponent):
        return [torch.pow(base, e) for e in exponent]
    return torch.ops.aten._foreach_pow.ScalarAndTensor(base, exponent)


def _aminmax(self, *, dim=None, keepdim=False):
    """CUDA's aminmax over every element (dim=None) drops the dims keepdim
    keeps and returns 0-d results; the CPU and the meta kernel give
    [1] * self.dim(), which V4 validated (BUGS #137). That case runs
    without keepdim and is reshaped to the kept shape."""
    if dim is None and keepdim and self.dim() > 0:
        lo, hi = torch.ops.aten.aminmax.default(self)
        kept = (1,) * self.dim()
        return lo.reshape(kept), hi.reshape(kept)
    return torch.ops.aten.aminmax.default(self, dim=dim, keepdim=keepdim)


# Kernels replaced by a function with the same arguments and results.
KERNELS = {
    "aten._foreach_pow.ScalarAndTensor": _foreach_pow_scalar_and_tensor,
    "aten.aminmax.default": _aminmax,
}


Tensor = torch.Tensor


def _tensors(out) -> list | tuple:
    """The tensors a kernel returned, in order: what tree_flatten gives,
    without its cost for a tensor or a flat tuple or list of tensors."""
    if isinstance(out, Tensor):
        return (out,)
    if type(out) is tuple or type(out) is list:
        for x in out:
            if not isinstance(x, Tensor):
                break
        else:
            return out
    return [x for x in tree_flatten(out)[0] if isinstance(x, Tensor)]


def _dense(m) -> bool:
    """Whether m's elements fill its extent once (any dim order)."""
    step = 1
    for st, n in sorted((st, n) for n, st in zip(m.shape, m.stride()) if n != 1):
        if st != step:
            return False
        step *= n
    return True


def _relayout(node, t, lay):
    """t, an output whose strides differ from the ones V4 inferred, in those
    strides (GH#123). Strides of size-1 dims address nothing, so those are
    set on a view, as are an empty tensor's. Otherwise t is copied, where V5 counted the copy
    (cost.relayouts), or the execute fails."""
    st, copy = lay
    if not t.numel() or all(a == b for n, a, b in zip(t.shape, t.stride(), st) if n != 1):
        return t.as_strided(t.shape, st, t.storage_offset())
    if copy:
        return torch.empty_strided(t.shape, st, dtype=t.dtype, device=t.device).copy_(t)
    raise ReflopError(cpb.ERROR_INTERNAL, f"{node.op.name}: output has strides {list(t.stride())}, validated "
                      f"{list(st)}", E3, node.index, node.op.id)


def _is_default(spec, val) -> bool:
    """Whether a constant argument is the schema's default, so that leaving
    it out of the call changes nothing. The type must match too: 1 and 1.0
    can select different kernels."""
    return spec.has_default and type(val) is type(spec.default) and val == spec.default


# Bounds on the protobuf framing around returned tensors (Executor.bind): per
# TensorData its tags, length prefixes and dtype, plus a varint per dimension;
# per frame the envelopes, request id and the result's counters.
RETURN_ENTRY_BYTES, MAX_VARINT_BYTES, RESULT_FRAME_BYTES = 64, 10, 4096

# Binding and output kinds, read once (Executor.bind runs per execute).
_IN_TENSOR, _IN_SCALAR, _IN_DATASET = (gpb.GraphInput.KIND_TENSOR, gpb.GraphInput.KIND_SCALAR,
                                       gpb.GraphInput.KIND_DATASET_REF)
_OUT_STORE, _OUT_REBIND, _OUT_RETURN, _OUT_DISCARD = (cpb.OutputSpec.KIND_STORE, cpb.OutputSpec.KIND_REBIND,
                                                      cpb.OutputSpec.KIND_RETURN, cpb.OutputSpec.KIND_DISCARD)

# Plan kinds (Executor.compile).
SIMPLE, SIMPLE_MULTI, FULL = 0, 1, 2


def is_cuda_fatal(e: BaseException) -> bool:
    s = str(e)
    return any(k in s for k in ("device-side assert", "CUDA error: an illegal", "CUDA error: unspecified launch",
                                "CUBLAS_STATUS_EXECUTION_FAILED", "cudaErrorLaunchFailure",
                                "an illegal memory access", "CUDA error: misaligned"))


class Executor:
    def __init__(self, device: torch.device, handles, datasets: dict, limits: cpb.Limits,
                 flops_quota: int = 0, device_memory_quota: int = 0, cuda_graphs: bool = False,
                 host_wait=None) -> None:
        self.device = device
        self.host_wait = host_wait  # HostWait for the values an execute returns (ADR-119)
        self.handles = handles
        self.datasets = datasets
        self.limits = limits
        self.flops_quota = flops_quota
        self.device_memory_quota = device_memory_quota
        self.graphs = None  # cudagraphs.GraphCache (ADR-076)
        if cuda_graphs and device.type == "cuda":
            from .cudagraphs import GraphCache

            self.graphs = GraphCache(self)

    # -------------------------------------------------------------- E1

    def bind(self, prog: Program, ex: cpb.Execute, nslots: int) -> tuple[list, list]:
        """E1. Returns (env, scalars): env holds one slot per value of the
        program (graph input i is slot i, see compile), scalars one entry per
        graph input."""
        if len(ex.bindings) != len(prog.inputs):
            raise binding_error(f"graph has {len(prog.inputs)} inputs, got {len(ex.bindings)} bindings")
        if len(ex.outputs) != len(prog.outputs):
            raise binding_error(f"graph has {len(prog.outputs)} outputs, got {len(ex.outputs)} output specs")
        env: list = [None] * nslots
        scalars: list = [None] * len(prog.inputs)
        table = self.handles.t
        for i, (spec, b) in enumerate(zip(prog.inputs, ex.bindings)):
            which = b.WhichOneof("value")
            kind = spec.kind
            if kind == _IN_TENSOR:
                if which == "handle":
                    t = table.get(b.handle)
                    if t is None:
                        t = self.handles.get(b.handle)  # raises ERROR_UNKNOWN_HANDLE
                elif which == "inline":
                    if len(b.inline.data) > self.limits.max_inline_tensor_bytes:
                        raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, "inline tensor exceeds the limit", E1)
                    if b.inline.meta.dtype != dtypes.TORCH_TO_PB[spec.dtype] or tuple(b.inline.meta.shape) != spec.shape:
                        raise binding_error(f"input {i}: inline tensor meta does not match the graph")
                    t = tensor_from_bytes(b.inline.data, spec.dtype, spec.shape, self.device)
                else:
                    raise binding_error(f"input {i}: expected a tensor binding")
                # torch.Size is a tuple: it compares with spec.shape as is.
                if t.dtype != spec.dtype or t.shape != spec.shape:
                    raise binding_error(f"input {i}: bound tensor is {t.dtype}{list(t.shape)}, the graph expects "
                                        f"{spec.dtype}{list(spec.shape)}")
                env[i] = t
            elif kind == _IN_SCALAR:
                if which != "scalar":
                    raise binding_error(f"input {i}: expected a scalar binding")
                sw = b.scalar.WhichOneof("value")
                want = {"bool": "b", "int": "i", "float": "f", "complex": "c"}[spec.scalar_kind]
                if sw != want:
                    raise binding_error(f"input {i}: expected a {spec.scalar_kind} scalar")
                if sw == "b":
                    scalars[i] = bool(b.scalar.b)
                elif sw == "i":
                    scalars[i] = int(b.scalar.i)
                elif sw == "f":
                    scalars[i] = float(b.scalar.f)
                else:
                    scalars[i] = complex(b.scalar.c.real, b.scalar.c.imag)
            elif kind == _IN_DATASET:
                if which != "dataset":
                    raise binding_error(f"input {i}: expected a dataset binding")
                ds = self.datasets.get(b.dataset.dataset_id)
                if ds is None:
                    raise ReflopError(cpb.ERROR_UNKNOWN_DATASET, "dataset is not open in this session", E1)
                t = ds.tensors.get(b.dataset.tensor)
                if t is None:
                    raise binding_error(f"dataset has no tensor {b.dataset.tensor!r}")
                if t.dtype != spec.dtype or tuple(t.shape) != spec.shape:
                    raise binding_error(f"input {i}: dataset tensor does not match the graph")
                env[i] = t
        seen = set()
        returned = 0
        new = 0
        for o, spec in enumerate(ex.outputs):
            kind = spec.kind
            if kind == _OUT_STORE:
                h = spec.handle
                check_new(h)
                if h in table or h in seen:
                    raise ReflopError(cpb.ERROR_HANDLE_EXISTS, f"output {o}: handle already exists", E1)
                seen.add(h)
                new += 1
            elif kind == _OUT_REBIND:
                h = spec.handle
                old = table.get(h)
                if old is None:
                    old = self.handles.get(h)  # raises ERROR_UNKNOWN_HANDLE
                dt, shape = prog.output_meta[o]
                if old.dtype != dt or tuple(old.shape) != tuple(shape):
                    raise binding_error(f"output {o}: rebind changes the tensor's dtype or shape")
                if h in seen:
                    raise binding_error(f"output {o}: handle used twice")
                seen.add(h)
            elif kind == _OUT_RETURN:
                dt, shape = prog.output_meta[o]
                n = dtypes.nbytes_checked(shape, dt, self.limits.max_tensor_numel)
                if n > self.limits.max_fetch_bytes:
                    raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"output {o} is too large to return", E1)
                returned += n + RETURN_ENTRY_BYTES + MAX_VARINT_BYTES * len(shape)
            elif kind != _OUT_DISCARD:
                raise binding_error(f"output {o}: unknown output kind")
        # Every returned tensor goes back in the one ExecuteResult frame, which
        # is built after the commit: a frame too large to send would fail an
        # execute whose handles were already rebound.
        limit = int(self.limits.max_frame_bytes)
        if limit and returned + RESULT_FRAME_BYTES > limit:
            raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"returned outputs total about {returned} bytes, more than "
                              f"one {limit}-byte frame holds; store them and fetch them instead", E1)
        # Counted here, or the commit would store some outputs and then fail (#25).
        if new and len(self.handles) + new > self.handles.max:
            raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"storing {new} outputs would exceed "
                              f"{self.handles.max} live handles", E1)
        return env, scalars

    # -------------------------------------------------------------- E2 + E3

    def compile(self, prog: Program) -> tuple:
        """Flatten a validated program into per-node plans (once per graph).

        Every value of the program gets a slot in a list: graph input i is
        slot i, and output k of node n is slot base[n] + k. Constant
        arguments are placed once here; each execute copies the templates
        and fills in only the arguments that come from slots. Only
        bookkeeping moves here: every check still runs on every execute.

        A plan is (SIMPLE, node, fn, ptmpl, ktmpl, dyn, pairs, out, free)
        for a simple node (one output, and no runtime check, pre or post
        fix-up, written-argument copy, UNINIT zeroing, range propagation or
        native implementation), run by a shorter path in run();
        (SIMPLE_MULTI, node, fn, ptmpl, ktmpl, dyn, pairs, outs, free) for a
        node that is simple but for having several outputs; and (FULL, node,
        fn, native, ptmpl, ktmpl, dyn, outs, check, uninit, free, pre, post,
        wplan, ranged) for every other node. Each entry of out/outs is
        (slot, dtype, shape, used, lay): lay is None, or the strides V4
        inferred and whether a kernel's other layout may be copied into
        them (_relayout).

        fn is the OpOverload's own C++ entry point (OpOverload._op), the
        call OpOverload.__call__ makes after a check for Python dispatch
        modes, which the worker never enables. Keyword-only constants equal
        to the schema's default are left out: the schema fills them in with
        the same value."""
        if getattr(prog, "_compiled", None) is not None:
            return prog._compiled
        base, nslots = [], len(prog.inputs)
        for node in prog.nodes:
            base.append(nslots)
            nslots += node.outputs

        def slot(r: Ref) -> int:
            return r.index if r.node < 0 else base[r.node] + r.index

        outputs = set(prog.outputs)
        expiring: dict[int, list] = {}
        for r, last in prog.last_use.items():
            if r.node >= 0 and r not in outputs:
                expiring.setdefault(last, []).append(slot(r))
        plans = []
        for node in prog.nodes:
            ptmpl, ktmpl, dyn = [], {}, []
            for spec, a in zip(node.op.args, node.args):
                if isinstance(a, Ref):
                    kind, val = 0, slot(a)
                elif isinstance(a, ScalarRef):
                    kind, val = 1, a.input
                elif isinstance(a, list) and any(isinstance(x, ScalarRef) for x in a):
                    # Scalar[] of scalar inputs: all ScalarRef (graph.py).
                    kind, val = 5, tuple(x.input for x in a)
                elif isinstance(a, list) and any(isinstance(x, Ref) for x in a):
                    # Tensor lists: Ref or None (graph.py).
                    kind, val = 2, [None if x is None else slot(x) for x in a]
                elif isinstance(a, str) and a == "session-device":
                    kind, val = 3, None
                else:
                    kind, val = 4, a
                if spec.kwarg_only:
                    key = spec.name
                    if kind == 4:
                        ktmpl[key] = val
                    else:
                        ktmpl[key] = None  # keeps the schema's keyword order
                        dyn.append((True, key, kind, val))
                else:
                    key = len(ptmpl)
                    ptmpl.append(val if kind == 4 else None)
                    if kind != 4:
                        dyn.append((False, key, kind, val))
            outs = []
            # Kernels can lay out new tensors other than the meta kernels
            # (GH#123): each used output of an op that returns new tensors is
            # held in the layout V4 inferred, which the client shares.
            # lay = (strides, whether the executor may copy into them).
            fresh = (isinstance(node.op.fn, torch._ops.OpOverload)
                     and not any(r.alias_info is not None for r in node.op.fn._schema.returns))
            relayout = cost.relayouts(node, prog.metas)
            for k in range(node.outputs):
                r = Ref(node.index, k)
                m = prog.metas[r]
                used = r in prog.last_use
                lay = None
                if fresh and used:
                    lay = (m.stride(), relayout and _dense(m))
                outs.append((slot(r), m.dtype, tuple(m.shape), used, lay))
            native, check = natives.is_native(node.op), validators.has_runtime(node.op)
            uninit, wplan = bool(node.op.flags & FLAG_UNINIT), writes.plan(node.op)
            pre, post = PRE.get(node.op.name), POST.get(node.op.name)
            free = tuple(expiring.get(node.index, ()))
            fn = node.op.fn._op if isinstance(node.op.fn, torch._ops.OpOverload) else node.op.fn
            fn = KERNELS.get(node.op.name, fn)
            # propagate_range sets ranges on integer outputs only (set_range),
            # so a float view or reshape has nothing to propagate.
            ranged = node.op.name in RANGE_SOURCES and any(o[1] in validators.INT_DTYPES for o in outs)
            if (outs and not (native or check or uninit or ranged)
                    and wplan is None and pre is None and post is None):
                # A simple node: nothing to do around the kernel but the
                # output check. `pairs` is set when every argument that comes
                # from a slot is positional and a tensor.
                # Runtime checks and fix-ups read arguments by name, so only
                # a simple node's call leaves out default-valued constants.
                specs = {spec.name: spec for spec in node.op.args}
                ktmpl = {k: v for k, v in ktmpl.items()
                         if any(k == key for is_kw, key, _, _ in dyn if is_kw) or not _is_default(specs[k], v)}
                pairs = None
                if all(not is_kw and kind == 0 for is_kw, _, kind, _ in dyn):
                    pairs = tuple((key, val) for _, key, _, val in dyn)
                if len(outs) == 1:
                    plans.append((SIMPLE, node, fn, ptmpl, ktmpl, tuple(dyn), pairs, outs[0], free))
                else:
                    plans.append((SIMPLE_MULTI, node, fn, ptmpl, ktmpl, tuple(dyn), pairs, tuple(outs), free))
            else:
                plans.append((FULL, node, fn, native, ptmpl, ktmpl, tuple(dyn), tuple(outs), check,
                              uninit, free, pre, post, wplan, ranged))
        prog._compiled = (plans, nslots, [slot(r) for r in prog.outputs])
        return prog._compiled

    def run(self, prog: Program, ex: cpb.Execute) -> cpb.ExecuteResult:
        if self.flops_quota and prog.flops > self.flops_quota:
            raise ReflopError(cpb.ERROR_QUOTA, f"graph needs ~{prog.flops} FLOPs; the per-execute quota is "
                              f"{self.flops_quota}", cpb.STAGE_V5_SAFETY)
        plans, nslots, out_slots = self.compile(prog)
        env, scalars = self.bind(prog, ex, nslots)
        if prog.rechecks:
            meta.recheck_scalars(prog, scalars)
        # A timed execute (ADR-072) measures the plan itself, never a graph.
        if self.graphs is not None and not ex.timed:
            res = self.graphs.run(self, prog, ex, env, scalars)
            if res is not None:
                return res
        return self.run_plan(prog, ex, env, scalars)

    def run_plan(self, prog: Program, ex: cpb.Execute, env: list, scalars: list) -> cpb.ExecuteResult:
        """E2 + E3 on bound inputs, then the commit."""
        plans, _nslots, out_slots = prog._compiled
        # A timed execute (ADR-072) measures this graph's device time alone:
        # earlier work is finished first, and this graph's before the clock stops.
        if ex.timed and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        moved: dict = {}  # tensors written by a kernel: their copies (writes.py)
        self.nodes(plans, env, scalars, moved)
        return self.finish(prog, ex, [env[s] for s in out_slots], moved, t0)

    def nodes(self, plans: list, env: list, scalars: list, moved: dict) -> None:
        """Run every node of a compiled plan on env (in place). Kernel errors
        become structured errors; the CUDA graph path (cudagraphs.py) records
        this same loop."""
        dev = self.device
        cuda = dev.type == "cuda"
        node = None
        Tensor = torch.Tensor
        try:
            with torch.inference_mode():
                for plan in plans:
                    kind_ = plan[0]
                    if kind_ != FULL:
                        _, node, fn, ptmpl, ktmpl, dyn, pairs, outs, free = plan
                        pos = ptmpl.copy()
                        if pairs is not None:
                            for key, val in pairs:
                                pos[key] = env[val]
                            # ktmpl holds constants only here; ** unpacks it into a new dict.
                            out = fn(*pos, **ktmpl) if ktmpl else fn(*pos)
                        else:
                            kw = ktmpl.copy() if ktmpl else {}
                            for is_kw, key, kind, val in dyn:
                                if kind == 0:
                                    v = env[val]
                                elif kind == 1:
                                    v = scalars[val]
                                elif kind == 3:
                                    v = dev
                                elif kind == 5:
                                    v = [scalars[i] for i in val]
                                else:
                                    v = [None if x is None else env[x] for x in val]
                                if is_kw:
                                    kw[key] = v
                                else:
                                    pos[key] = v
                            out = fn(*pos, **kw)
                        if kind_ == SIMPLE:
                            s, dt, shape, used, lay = outs
                            if not isinstance(out, Tensor):
                                flat = [x for x in tree_flatten(out)[0] if isinstance(x, Tensor)]
                                if len(flat) != 1:
                                    raise ReflopError(cpb.ERROR_INTERNAL, f"{node.op.name}: produced {len(flat)} "
                                                      "outputs, validated 1", E3, node.index, node.op.id)
                                out = flat[0]
                            # The same output check as below (V4, outmeta.py).
                            if used and (out.dtype != dt or out.shape != shape):
                                raise ReflopError(cpb.ERROR_INTERNAL, f"{node.op.name}: output is {out.dtype}"
                                                  f"{list(out.shape)}, validated {dt}{list(shape)}", E3,
                                                  node.index, node.op.id)
                            if lay is not None and out.stride() != lay[0]:
                                out = _relayout(node, out, lay)
                            env[s] = out
                        else:
                            flat = _tensors(out)
                            if len(flat) != len(outs):
                                raise ReflopError(cpb.ERROR_INTERNAL, f"{node.op.name}: produced {len(flat)} "
                                                  f"outputs, validated {len(outs)}", E3, node.index, node.op.id)
                            for t, (s, dt, shape, used, lay) in zip(flat, outs):
                                if used and (t.dtype != dt or t.shape != shape):
                                    raise ReflopError(cpb.ERROR_INTERNAL, f"{node.op.name}: output is {t.dtype}"
                                                      f"{list(t.shape)}, validated {dt}{list(shape)}", E3,
                                                      node.index, node.op.id)
                                if lay is not None and t.stride() != lay[0]:
                                    t = _relayout(node, t, lay)
                                env[s] = t
                        for f in free:
                            env[f] = None
                        continue
                    (_, node, fn, native, ptmpl, ktmpl, dyn, outs, check, uninit, free, pre, post, wplan,
                     ranged) = plan
                    pos = ptmpl.copy()
                    kw = ktmpl.copy() if ktmpl else {}
                    for is_kw, key, kind, val in dyn:
                        if kind == 0:
                            v = env[val]
                        elif kind == 1:
                            v = scalars[val]
                        elif kind == 3:
                            v = dev
                        elif kind == 5:
                            v = [scalars[i] for i in val]
                        else:
                            v = [None if x is None else env[x] for x in val]
                        if is_kw:
                            kw[key] = v
                        else:
                            pos[key] = v
                    if check:
                        validators.check_runtime(node, pos, kw)
                    if pre is not None:
                        pre(node, pos, kw, cuda)
                    written = writes.copy_written(wplan, pos, kw) if wplan is not None else None
                    out = natives.call(node.op.name, pos, kw, dev) if native else fn(*pos, **kw)
                    flat = _tensors(out)
                    if len(flat) != len(outs):
                        raise ReflopError(cpb.ERROR_INTERNAL, f"{node.op.name}: produced {len(flat)} outputs, "
                                          f"validated {len(outs)}", E3, node.index, node.op.id)
                    if ranged:
                        propagate_range(node, pos, flat)
                    if post is not None:
                        post(node, pos, kw, flat)
                    for t, (s, dt, shape, used, lay) in zip(flat, outs):
                        # V4 gives every output the shape and dtype the device's
                        # kernel returns (outmeta.py). Anything consumed must
                        # match; an unused output that does not is never read.
                        if used and (t.dtype != dt or t.shape != shape):  # torch.Size is a tuple
                            raise ReflopError(cpb.ERROR_INTERNAL, f"{node.op.name}: output is {t.dtype}"
                                              f"{list(t.shape)}, validated {dt}{list(shape)}", E3,
                                              node.index, node.op.id)
                        if lay is not None and t.stride() != lay[0]:
                            t = _relayout(node, t, lay)
                        if uninit:
                            t.zero_()  # never return stale memory (I13)
                        env[s] = t
                    if written:
                        writes.adopt(node, written, env, moved, E3)
                    for s in free:
                        env[s] = None
                # No device sync here: the next execute's Python dispatch overlaps
                # with this one's kernels. RETURN outputs sync when copied out;
                # asynchronous kernel faults surface on the next sync and are
                # treated as fatal (SESSION_LOST).
        except ReflopError:
            raise
        except torch.OutOfMemoryError as e:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            raise ReflopError(cpb.ERROR_OUT_OF_MEMORY, f"out of device memory: {oom_message(e)}", E3) from None
        except Exception as e:  # noqa: BLE001 - every kernel error becomes a structured error
            if is_cuda_fatal(e):
                raise FatalError(f"CUDA context lost: {e}") from None
            idx = node.index if node is not None else None
            op_id = node.op.id if node is not None else 0
            raise ReflopError(cpb.ERROR_EXECUTION, f"{str(e)[:500]}", E3, idx, op_id) from None

    def finish(self, prog: Program, ex: cpb.Execute, outs: list, moved: dict, t0: float) -> cpb.ExecuteResult:
        """Commit: point handles at the written copies, then store, rebind or
        return the outputs (outs[k] is the value of program output k)."""
        res = cpb.ExecuteResult()
        from .safetensors import resolved

        # Before the outputs, so that an output stored or rebound to the
        # same handle replaces the written copy.
        old = writes.commit(moved, self.handles)
        wait, t_wait = self.host_wait, 0.0
        for spec, v in zip(ex.outputs, outs):
            # Handles hold plain values: a conj() or _neg_view() output would
            # keep its lazy bit, and later raw copies (reads, snapshots) drop it.
            t = resolved(v)
            kind = spec.kind
            if kind == _OUT_STORE:
                self.handles.put_new(spec.handle, t)
            elif kind == _OUT_REBIND:
                old.append(self.handles.replace(spec.handle, t))
            elif kind == _OUT_RETURN:
                from .safetensors import tensor_bytes

                first = wait is not None and t.is_cuda
                if first:
                    t_wait = time.perf_counter()
                    wait.before()
                res.returned.append(cpb.TensorData(
                    meta=gpb.TensorMeta(dtype=dtypes.TORCH_TO_PB[t.dtype], shape=list(t.shape)),
                    data=tensor_bytes(t)))
                if first:
                    wait.after(time.perf_counter() - t_wait)
                    wait = None
        if old and self.graphs is not None:
            # A graph that reads a rebound tensor in place would keep it alive.
            self.graphs.released(old)
        if ex.timed and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        res.duration_us = int((time.perf_counter() - t0) * 1e6)
        res.flops = prog.flops
        res.peak_memory_bytes = prog.peak_bytes
        return res


def graph_hash(g: gpb.Graph) -> bytes:
    """Server-computed hash; a client-claimed hash is never trusted (§7.3)."""
    data = g.SerializeToString(deterministic=True)
    return hashlib.sha256(b"reflop-graph-v1\x00" + g.opset_version.to_bytes(4, "big") + data).digest()
