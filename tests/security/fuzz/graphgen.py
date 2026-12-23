# SPDX-License-Identifier: Apache-2.0
"""Structure-aware generators for worker graph fuzzing (GH#4, ADR-044).

The kinds of case, each a worker request (and its execute, if any):

- `random_case`: a Graph built from the opset by schema type, with unknown
  and out-of-range op ids, wrong arities, wrong argument kinds, dangling and
  forward references, odd dtypes, shapes and enum values. Mostly exercises
  decode, structure and schema (V1-V3).
- `composed_case`: one to four parity seeds (recorded PyTorch calls and
  their mutations) chained into one graph, a later node reading an earlier
  node's output where dtype and shape allow. Passes V4 often enough to
  exercise V5, bindings, runtime checks and execution. Some calls are varied
  first (`_vary`): integers out of the seed's range, a size of zero or a
  larger one in any position, other dtypes, long lists.
- `sdpa_case`, `rnn_case`, `rnn_stack_case`, `rnn_bidir_case`: the worker's
  own attention and recurrent operators around their limits. A few in every
  run; REFLOP_FUZZ_GEN=sdpa or rnn makes nothing else, with larger sizes.
- `bytes_case`: a serialized worker envelope with bytes flipped, inserted,
  dropped or truncated (V1 decode).

Every case comes from (seed, index) alone, so a failure replays exactly.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field

import torch
from parity import SPEC, Call, _retensor, encode, infer_outputs
from reflop_worker._pb import capabilities_pb2 as kpb
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb
from reflop_worker._pb import worker_pb2 as wpb
from reflop_worker.core import Session
from reflop_worker.dtypes import PB_TO_TORCH, TORCH_TO_PB
from reflop_worker.graph import _base
from reflop_worker.ops_generated import OPS

# Every case's memory stays under this: V5 rejects bigger graphs with a
# quota error, so a fuzzed size never reaches the allocator.
DEVICE_QUOTA = 256 << 20
OP_IDS = sorted(OPS)
# Every dtype the wire has; the common ones more often.
DTYPES = sorted(PB_TO_TORCH) + 2 * [TORCH_TO_PB[d] for d in (
    torch.float32, torch.float64, torch.float16, torch.bfloat16, torch.int64, torch.int32, torch.bool, torch.uint8,
    torch.complex64)]
INT_DTYPES = (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8)
FLOAT_DTYPES = (torch.float32, torch.float64, torch.float16, torch.bfloat16, torch.complex64, torch.complex128,
                torch.float8_e4m3fn, torch.float8_e5m2)
DIMS = (0, 1, 1, 2, 3, 4, 5)
# At DIMS' sizes every kernel temporary fits in the allowance of property 4
# (fuzzrun.allowance); at these it does not.
WIDE = (17, 64, 257, 1025)
MAX_BOUND = 1 << 16  # elements of a tensor the fuzzer sends
INTS = (-(2**63), -(2**31), -5, -2, -1, 0, 0, 1, 1, 2, 3, 4, 7, 2**31, 2**62)
FLOATS = (0.0, 1.0, -1.0, 0.5, 1e-12, 1e30, math.inf, -math.inf, math.nan)


def make_session(device: str = "cpu", tuned: bool = False) -> Session:
    """tuned (CUDA only): a session with what a Guest can turn on, given the
    Owner's allowances: cuDNN's benchmark mode, TunableOp (which times
    candidate GEMMs on copies of the operands) and a memory fraction."""
    from reflop.connection import default_limits

    init = wpb.WorkerInit(seed=0, device_memory_quota_bytes=DEVICE_QUOTA, host_memory_budget_bytes=DEVICE_QUOTA)
    if tuned:
        init.numerics.cudnn_benchmark = True
        init.owner_allowed.extend(("gpu-info", "sleep", "tuning"))
        init.tuning_key = bytes(range(32))
    init.device.kind = gpb.DEVICE_CPU if device == "cpu" else gpb.DEVICE_CUDA
    init.limits.CopyFrom(default_limits(kpb))
    # Returned outputs are copied to host bytes whole (V5 counts the device
    # side only); keep that host copy small too.
    init.limits.max_fetch_bytes = 64 << 20
    sess = Session(init)
    if tuned:
        S = cpb.SessionRuntime
        for m in (S(op=S.OP_SET_MEMORY_FRACTION, memory_fraction=0.5),
                  S(op=S.OP_SET_TUNING, tuning=cpb.TuningSettings(
                      tunableop_enabled=True, tunableop_tuning=True, tunableop_max_tuning_duration_ms=2,
                      tunableop_max_tuning_iterations=2, tunableop_rotating_buffer_mb=2,
                      tunableop_numerical_check=True, tunableop_atol=1e-2, tunableop_rtol=1e-2,
                      cudnn_benchmark_limit=2))):
            sess.runtime(m)
    return sess


@dataclass
class Case:
    kind: str                       # "random" | "composed" | "bytes"
    graph: gpb.Graph | None = None
    inputs: list = field(default_factory=list)  # one binding source per graph input (tensor, scalar or None)
    outputs: list = field(default_factory=list)  # cpb.OutputSpec kinds
    raw: bytes | None = None        # for "bytes": a serialized WorkerEnvelope


def rng_for(seed: int, index: int) -> random.Random:
    return random.Random(seed * 1_000_003 + index)


# ------------------------------------------------------------------ random


def _meta(r: random.Random) -> gpb.TensorMeta:
    dt = r.choice(DTYPES) if r.random() < 0.97 else r.choice((0, 99, 2**20))
    rank = r.choice((0, 1, 1, 2, 2, 3, 4))
    shape = [r.choice(DIMS) for _ in range(rank)]
    if rank and r.random() < 0.1:
        shape[r.randrange(rank)] = r.choice(WIDE)
    if r.random() < 0.03:
        shape.append(r.choice((-1, 2**40, 2**63 - 1)))
    if r.random() < 0.02:
        shape = [1] * r.choice((9, 40))
    return gpb.TensorMeta(dtype=dt, shape=shape)


def _ref(r: random.Random, n_inputs: int, n_nodes: int) -> gpb.ValueRef:
    roll = r.random()
    if roll < 0.04:
        return gpb.ValueRef()  # empty
    if roll < 0.08:
        return gpb.ValueRef(graph_input=n_inputs + r.choice((0, 1, 2**31)))  # dangling
    if roll < 0.12:
        return gpb.ValueRef(node_output=gpb.NodeOutput(node=n_nodes + r.choice((0, 1)), output=0))  # forward
    if n_nodes and roll < 0.6:
        return gpb.ValueRef(node_output=gpb.NodeOutput(node=r.randrange(n_nodes),
                                                       output=r.choice((0, 0, 0, 1, 2, 7))))
    if n_inputs:
        return gpb.ValueRef(graph_input=r.randrange(n_inputs))
    return gpb.ValueRef(graph_input=0)


def _arg(r: random.Random, spec_type: str, n_inputs: int, n_nodes: int, sess) -> gpb.Arg:
    t = _base(spec_type)
    opt = t.endswith("?")
    core = t.rstrip("?")
    if r.random() < 0.05:  # a value of the wrong kind
        return r.choice((gpb.Arg(i=1), gpb.Arg(f=0.5), gpb.Arg(b=True), gpb.Arg(none=True),
                         gpb.Arg(tensor=_ref(r, n_inputs, n_nodes)), gpb.Arg(ints=gpb.Int64List(values=[1, 2])),
                         gpb.Arg(dtype=gpb.DTYPE_FLOAT32), gpb.Arg(enum_code=3), gpb.Arg()))
    if opt and r.random() < 0.3:
        return gpb.Arg(none=True)
    if core == "Tensor":
        if r.random() < 0.1:
            return r.choice((gpb.Arg(i=r.choice(INTS)), gpb.Arg(f=r.choice(FLOATS)), gpb.Arg(b=True)))
        return gpb.Arg(tensor=_ref(r, n_inputs, n_nodes))
    if core in ("Tensor[]", "Tensor?[]"):
        items = [gpb.ValueRef() if core == "Tensor?[]" and r.random() < 0.2 else _ref(r, n_inputs, n_nodes)
                 for _ in range(r.choice((0, 1, 2, 3)))]
        return gpb.Arg(tensors=gpb.TensorList(items=items))
    if core in ("int", "SymInt"):
        return gpb.Arg(i=r.choice(INTS))
    if core.startswith(("int[", "SymInt[")):
        if r.random() < 0.02:  # as long as a list gets, and past it
            return gpb.Arg(ints=gpb.Int64List(values=[r.choice((0, 1, 2))] * r.choice((17, 1000, 65536, 65537))))
        ints = INTS if r.random() < 0.1 else INTS[2:-2]
        return gpb.Arg(ints=gpb.Int64List(values=[r.choice(ints) for _ in range(r.choice((0, 1, 2, 3, 4)))]))
    if core == "float":
        return gpb.Arg(f=r.choice(FLOATS))
    if core.startswith("float["):
        return gpb.Arg(floats=gpb.DoubleList(values=[r.choice(FLOATS) for _ in range(r.choice((0, 1, 2)))]))
    if core == "bool":
        return gpb.Arg(b=r.random() < 0.5)
    if core.startswith("bool["):
        return gpb.Arg(bools=gpb.BoolList(values=[r.random() < 0.5 for _ in range(r.choice((1, 2, 3, 4)))]))
    if core == "Scalar":
        return r.choice((gpb.Arg(i=r.choice(INTS)), gpb.Arg(f=r.choice(FLOATS)), gpb.Arg(b=False),
                         gpb.Arg(complex=gpb.ComplexValue(real=1.0, imag=-1.0)),
                         gpb.Arg(tensor=_ref(r, n_inputs, n_nodes))))
    if core == "Scalar[]":
        return gpb.Arg(floats=gpb.DoubleList(values=[r.choice(FLOATS) for _ in range(r.choice((0, 1, 2)))]))
    if core == "ScalarType":
        return gpb.Arg(dtype=r.choice(DTYPES) if r.random() < 0.9 else 77)
    if core == "Layout":
        return gpb.Arg(layout=r.choice((gpb.LAYOUT_STRIDED, gpb.LAYOUT_STRIDED, 5)))
    if core == "Device":
        if r.random() < 0.85:
            return gpb.Arg(device=sess.gdevice)
        return gpb.Arg(device=gpb.Device(kind=r.choice((gpb.DEVICE_CPU, gpb.DEVICE_CUDA)), index=r.choice((0, 3))))
    if core == "MemoryFormat":
        return gpb.Arg(memory_format=r.choice((1, 2, 3, 4, 9)))
    if core == "str":
        return gpb.Arg(enum_code=r.choice((0, 1, 2, 3, 99)))
    return gpb.Arg(none=True)


def random_case(r: random.Random, sess) -> Case:
    g = gpb.Graph(opset_version=1 if r.random() < 0.97 else r.choice((0, 2)), device=sess.gdevice)
    if r.random() < 0.02:
        g.device.index = 5
    K = gpb.GraphInput
    for _ in range(r.choice((0, 1, 2, 2, 3, 4))):
        roll = r.random()
        if roll < 0.8:
            g.inputs.append(K(kind=K.KIND_TENSOR, meta=_meta(r)))
        elif roll < 0.95:
            g.inputs.append(K(kind=K.KIND_SCALAR, meta=gpb.TensorMeta(
                dtype=r.choice((gpb.DTYPE_INT64, gpb.DTYPE_FLOAT64, gpb.DTYPE_BOOL, gpb.DTYPE_COMPLEX128,
                                gpb.DTYPE_FLOAT32)))))
        else:
            g.inputs.append(K(kind=r.choice((K.KIND_DATASET_REF, 9)), meta=_meta(r)))
    for i in range(r.choice((1, 1, 2, 3, 5))):
        roll = r.random()
        op_id = r.choice(OP_IDS) if roll < 0.95 else r.choice((0, max(OP_IDS) + 1, 2**31))
        op = OPS.get(op_id)
        specs = list(op.args) if op is not None else []
        n = len(specs)
        if r.random() < 0.05:
            n += r.choice((-1, 1))
        args = [_arg(r, specs[k].type if k < len(specs) else "Tensor", len(g.inputs), i, sess)
                for k in range(max(n, 0))]
        g.nodes.append(gpb.Node(op_id=op_id, args=args))
    last = len(g.nodes) - 1
    for k in range(r.choice((1, 1, 1, 2))):
        g.outputs.append(gpb.ValueRef(node_output=gpb.NodeOutput(node=last, output=k)) if r.random() < 0.95
                         else _ref(r, len(g.inputs), len(g.nodes)))
    _set_output_meta(r, sess, g)
    return Case("random", g, _sources_for(r, g), _output_kinds(r, len(g.outputs)))


def _set_output_meta(r, sess, g):
    """The inferred output metadata most of the time, so a graph that is
    otherwise valid gets past V4; random metadata otherwise."""
    from reflop_worker import meta
    from reflop_worker.errors import ReflopError
    from reflop_worker.graph import Ref

    del g.output_meta[:]
    inferred = None
    if r.random() < 0.85:
        probe = gpb.Graph()
        probe.CopyFrom(g)
        del probe.outputs[:]
        probe.outputs.append(gpb.ValueRef(node_output=gpb.NodeOutput(node=max(len(g.nodes) - 1, 0), output=0)))
        probe.output_meta.append(gpb.TensorMeta(dtype=gpb.DTYPE_FLOAT32, shape=[1]))
        try:
            prog = sess.builder.build(probe)
            prog.outputs, prog.output_meta = [], []
            meta.infer(prog, sess.limits)
            inferred = prog.metas
        except (ReflopError, Exception):  # noqa: BLE001 - any failure: fall back to random metadata
            inferred = None
    for o in g.outputs:
        m = None
        if inferred is not None and o.WhichOneof("ref") == "node_output":
            m = inferred.get(Ref(o.node_output.node, o.node_output.output))
        elif inferred is not None and o.WhichOneof("ref") == "graph_input":
            m = inferred.get(Ref(-1, o.graph_input))
        if isinstance(m, torch.Tensor) and m.dtype in TORCH_TO_PB:
            g.output_meta.append(gpb.TensorMeta(dtype=TORCH_TO_PB[m.dtype], shape=list(m.shape)))
        else:
            g.output_meta.append(_meta(r))
    if r.random() < 0.02 and g.output_meta:
        del g.output_meta[-1]


def _sources_for(r, g):
    """A binding source per input: a tensor that matches its metadata (with
    integer values around index bounds), a scalar, or None (no binding)."""
    out = []
    K = gpb.GraphInput
    sizes = [n for gi in g.inputs for n in gi.meta.shape]
    for gi in g.inputs:
        if gi.kind == K.KIND_TENSOR and gi.meta.dtype in PB_TO_TORCH:
            shape = tuple(gi.meta.shape)
            if all(n >= 0 for n in shape) and len(shape) <= 8 and math.prod(max(n, 1) for n in shape) <= MAX_BOUND:
                out.append(_tensor(r, PB_TO_TORCH[gi.meta.dtype], shape, sizes))
                continue
        if gi.kind == K.KIND_SCALAR:
            out.append(r.choice((1, -1, 0, 2.5, math.nan, True, complex(1, 2), 2**40)))
            continue
        out.append(None)
    return out


def _edges(dt: torch.dtype, sizes) -> list[int]:
    """Integers around every bound a kernel may have for dt: the dtype's
    limits, int32's (an index a kernel narrows wraps there), and the sizes of
    the operands."""
    info = torch.iinfo(dt)
    vals = {info.min, info.min + 1, info.max - 1, info.max, -1, -2, 0, -(2**31) - 1, -(2**31), 2**31 - 1, 2**31, 2**32,
            2**32 + 1, 2**62}
    for n in sizes:
        vals |= {n - 1, n, n + 1, 2 * n, -n, -n - 1}
    return sorted(v for v in vals if info.min <= v <= info.max)


def _with_edge(r: random.Random, t: torch.Tensor, sizes) -> torch.Tensor:
    """t, a tensor of integers, with one element or all of them at an edge."""
    v = r.choice(_edges(t.dtype, sizes))
    if r.random() < 0.3:
        return torch.full_like(t, v)
    t = t.clone()
    t.view(-1)[r.choice((0, -1, r.randrange(t.numel())))] = v
    return t


def _tensor(r, dt, shape, sizes=()):
    g = torch.Generator().manual_seed(r.randrange(2**31))
    if dt == torch.bool:
        return torch.rand(shape, generator=g) > 0.5
    if dt.is_floating_point:
        t = torch.randn(shape, generator=g)
        if t.numel() and r.random() < 0.1:
            t.view(-1)[0] = r.choice((math.nan, math.inf, -math.inf))
        return t.to(dt)
    if dt.is_complex:
        return torch.randn(shape, generator=g, dtype=dt)
    info = torch.iinfo(dt)
    lo, hi = r.choice(((0, 3), (-3, 6), (0, 1), (info.min, info.max)))
    if hi == info.max:  # randint's own bounds are int64
        lo, hi = lo // 2, hi // 2
    t = torch.randint(max(lo, info.min), hi + 1, shape, generator=g).to(dt)
    return _with_edge(r, t, sizes) if t.numel() and r.random() < 0.2 else t


def _output_kinds(r, n):
    K = cpb.OutputSpec
    return [r.choice((K.KIND_RETURN, K.KIND_RETURN, K.KIND_RETURN, K.KIND_DISCARD, K.KIND_STORE)) for _ in range(n)]


# ------------------------------------------------------------------ composed


class _Pool:
    def __init__(self) -> None:
        from parity import all_cases

        cuda = os.environ.get("REFLOP_FUZZ_DEVICE") == "cuda"
        self.calls = all_cases(cuda=cuda)
        self.seeds = [c for c in self.calls if c.label == "seed"]


_POOL: _Pool | None = None


def _pool() -> _Pool:
    global _POOL
    if _POOL is None:
        _POOL = _Pool()
    return _POOL


def _tensors_in(v) -> list:
    return [t for x in v for t in (x if isinstance(x, list) else [x]) if isinstance(t, torch.Tensor)]


def _map_tensors(v, fn):
    return [_map_tensors(x, fn) if isinstance(x, list) else fn(x) if isinstance(x, torch.Tensor) else x for x in v]


def _vary(r: random.Random, call: Call) -> Call:
    """call with one property changed that the parity mutations keep: they
    draw integers from the seed's own range, put a zero only in the last
    dimension, and stay at the seed's sizes and mostly its dtype. A size
    changes wherever it appears, so the call stays consistent often enough
    to reach the kernel."""
    ts = _tensors_in(call.args)
    sizes = [n for t in ts for n in t.shape]
    kind = r.choice(("ints", "ints", "size", "size", "one size", "dtype", "list"))
    args = call.args
    if kind == "ints":
        picked = [t for t in ts if t.dtype in INT_DTYPES and t.numel()]
        if picked:
            it = r.choice(picked)
            args = _map_tensors(args, lambda t: _with_edge(r, t, sizes) if t is it else t)
    elif kind in ("size", "one size") and sizes:
        old, new = r.choice(sizes), r.choice((0, 0, 1, 2, 7, *WIDE))
        only = r.choice([t for t in ts if old in t.shape]) if kind == "one size" else None

        def resize(t):
            shape = [new if n == old else n for n in t.shape]
            if shape == list(t.shape) or only is not None and t is not only or math.prod(shape) > MAX_BOUND:
                return t
            return _retensor(t, shape)

        args = _map_tensors(args, resize)
        if only is None and r.random() < 0.5:  # a size argument (view, expand, output_size) with it
            args = [[new if type(x) is int and x == old else x for x in v] if isinstance(v, list) else v for v in args]
    elif kind == "dtype" and ts:
        old = r.choice(ts).dtype
        new = r.choice(INT_DTYPES if old in INT_DTYPES else FLOAT_DTYPES)
        args = _map_tensors(args, lambda t: t.to(new) if t.dtype == old and old != torch.bool else t)
    elif kind == "list":
        at = [k for k, v in enumerate(args) if isinstance(v, list) and v and all(type(x) is int for x in v)]
        if at:
            k = r.choice(at)
            args = list(args)
            args[k] = args[k] * r.choice((2, 17, 1000)) if r.random() < 0.5 else [r.choice(INTS)] + args[k][1:]
    return Call(call.op, args, f"{call.label} varied", transposed=call.transposed, lifted=call.lifted)


def composed_case(r: random.Random, sess) -> Case:
    """Chain parity seeds, natives too: node j's tensor arguments come from
    graph inputs (the seed's own tensors), from a strided view of a graph
    input holding them (_view_of), or, where an earlier node output has the
    same dtype and shape, from that output."""
    # Mostly unmutated seeds (valid calls), so chains get past V4 and run.
    pool = _pool()
    calls = [r.choice(pool.seeds if r.random() < 0.7 else pool.calls) for _ in range(r.choice((1, 2, 2, 3, 4)))]
    g = gpb.Graph(opset_version=1, device=sess.gdevice)
    sources: list = []
    produced: list = []  # (node index, output index, dtype, shape)
    for call in calls:
        if r.random() < 0.25:
            call = _vary(r, call)
        try:
            inputs, nodes = encode(sess, call)
        except Exception:  # noqa: BLE001 - a seed the encoder cannot express
            continue
        remap_inputs = {}
        for k, t in enumerate(inputs):
            if isinstance(t, float):  # a lifted float (Call.lifted)
                remap_inputs[k] = len(g.inputs)
                g.inputs.append(gpb.GraphInput(kind=gpb.GraphInput.KIND_SCALAR,
                                               meta=gpb.TensorMeta(dtype=gpb.DTYPE_FLOAT64)))
                sources.append(t)
                continue
            match = [p for p in produced if p[2] == t.dtype and p[3] == tuple(t.shape)]
            if match and r.random() < 0.6:
                remap_inputs[k] = r.choice(match)
            elif t.dim() and r.random() < 0.25:
                remap_inputs[k] = _view_of(r, g, sources, t)
            else:
                remap_inputs[k] = len(g.inputs)
                g.inputs.append(gpb.GraphInput(kind=gpb.GraphInput.KIND_TENSOR,
                                               meta=gpb.TensorMeta(dtype=TORCH_TO_PB[t.dtype], shape=list(t.shape))))
                sources.append(t)
        node_base = len(g.nodes)
        for n in nodes:
            n = _relink(n, remap_inputs, node_base)
            g.nodes.append(n)
        last = len(g.nodes) - 1
        outs, err = infer_outputs(sess, call)
        if err is None:
            produced += [(last, k, dt, tuple(shape)) for k, (dt, shape) in enumerate(outs)]
    if not g.nodes:
        return random_case(r, sess)
    last = len(g.nodes) - 1
    picks = [(last, 0)] + [(p[0], p[1]) for p in r.sample(produced, min(len(produced), r.choice((0, 1, 2))))]
    for n, k in dict.fromkeys(picks):
        g.outputs.append(gpb.ValueRef(node_output=gpb.NodeOutput(node=n, output=k)))
    _set_output_meta(r, sess, g)
    return Case("composed", g, sources, _output_kinds(r, len(g.outputs)))


def _view_of(r: random.Random, g: gpb.Graph, sources: list, t: torch.Tensor) -> tuple:
    """A node whose output is a non-contiguous view of t's shape and dtype
    over a new graph input: expanded (rows of t repeated), transposed or
    every other row (both hold t's values). Kernels and natives that assume
    contiguous input read out of bounds on these (BUGS.md #89)."""
    kinds = ["slice"] + (["transpose"] if t.dim() >= 2 else []) + (["expand"] if any(d > 1 for d in t.shape) else [])
    kind = r.choice(kinds)
    if kind == "expand":
        d = r.choice([i for i, n in enumerate(t.shape) if n > 1])
        src = t.narrow(d, 0, 1).contiguous()
        args = [gpb.Arg(ints=gpb.Int64List(values=list(t.shape))), gpb.Arg(b=False)]
        op = "aten.expand.default"
    elif kind == "transpose":
        src = t.transpose(0, -1).contiguous()
        args = [gpb.Arg(i=0), gpb.Arg(i=-1)]
        op = "aten.transpose.int"
    else:
        src = torch.stack([t, t], 1).flatten(0, 1)
        args = [gpb.Arg(i=0), gpb.Arg(i=0), gpb.Arg(none=True), gpb.Arg(i=2)]
        op = "aten.slice.Tensor"
    gi = len(g.inputs)
    g.inputs.append(gpb.GraphInput(kind=gpb.GraphInput.KIND_TENSOR,
                                   meta=gpb.TensorMeta(dtype=TORCH_TO_PB[src.dtype], shape=list(src.shape))))
    sources.append(src)
    g.nodes.append(gpb.Node(op_id=SPEC[op].id, args=[gpb.Arg(tensor=gpb.ValueRef(graph_input=gi)), *args]))
    return (len(g.nodes) - 1, 0)


def _relink(n: gpb.Node, remap_inputs: dict, node_base: int) -> gpb.Node:
    out = gpb.Node()
    out.CopyFrom(n)

    def fix(ref: gpb.ValueRef):
        which = ref.WhichOneof("ref")
        if which == "graph_input":
            tgt = remap_inputs[ref.graph_input]
            if isinstance(tgt, tuple):
                ref.Clear()
                ref.node_output.node, ref.node_output.output = tgt[0], tgt[1]
            else:
                ref.graph_input = tgt
        elif which == "node_output":
            ref.node_output.node += node_base

    for a in out.args:
        if a.WhichOneof("value") == "tensor":
            fix(a.tensor)
        elif a.WhichOneof("value") == "tensors":
            for it in a.tensors.items:
                if it.WhichOneof("ref"):
                    fix(it)
    return out


# ------------------------------------------------------------------ bytes


def bytes_case(r: random.Random, sess) -> Case:
    base = (random_case if r.random() < 0.5 else composed_case)(r, sess)
    env = wpb.WorkerEnvelope(client=cpb.Envelope(request_id=1, register_graph=cpb.RegisterGraph(graph=base.graph)))
    data = bytearray(env.SerializeToString())
    for _ in range(r.choice((1, 1, 2, 4, 8))):
        op = r.random()
        if not data:
            break
        i = r.randrange(len(data))
        if op < 0.4:
            data[i] ^= 1 << r.randrange(8)
        elif op < 0.6:
            data[i] = r.choice((0x00, 0xFF, 0x7F, 0x80))
        elif op < 0.75:
            data[i:i] = bytes(r.randrange(256) for _ in range(r.choice((1, 2, 5))))
        elif op < 0.9:
            del data[i:i + r.choice((1, 2, 8))]
        else:
            del data[i:]
    return Case("bytes", raw=bytes(data))


# ------------------------------------------------------------------ reflop.sdpa

_SEQ = (0, 1, 2, 7, 8, 9, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1000)
_HEAD = (0, 1, 7, 8, 12, 16, 24, 40, 64, 72, 128, 136, 248, 256, 257, 264)
_SDPA_SCALES = (0.125, 1.0, 1e-30, 0.0, -0.5, 1e30, math.inf, -math.inf, math.nan)


def sdpa_case(r: random.Random, sess, most: int = 1 << 18) -> Case:
    """reflop.sdpa and its backward (ADR-070, ADR-071) around the CUDA
    allowlist's edges: head dims either side of a multiple of 8 and of 256,
    sequences either side of the kernels' block sizes, batch or heads at the
    65535 grid limit, every dtype, shapes one off, scales the kernels get
    wrong, a scale as a runtime input (V4 sees 1.0), and NaN/inf values.
    Some inputs arrive through view ops, in the layouts the worker hands
    the kernels as they are or copies (ADR-122, GH#187): a contiguous view
    one or more elements into its storage, and (B, L, H*E + pad) rows
    sliced, viewed as (B, L, H, E) and transposed."""
    dt = r.choice((torch.float16, torch.bfloat16, torch.float32, torch.float32, torch.float16, torch.bfloat16, torch.float64,
                   torch.int64, torch.bool))
    big = r.random() < 0.05
    b = r.choice((65535, 65536)) if big and r.random() < 0.5 else r.choice((1, 1, 2, 3))
    h = r.choice((65535, 65536)) if big and b < 4 else r.choice((1, 2, 3, 4))
    L, S = (r.choice((1, 2, 8)), r.choice((1, 2, 8))) if big else (r.choice(_SEQ), r.choice(_SEQ))
    if r.random() < 0.3:
        S = L
    E = r.choice((8, 16)) if big else r.choice(_HEAD)
    Ev = E if r.random() < 0.6 else r.choice(_HEAD)
    shapes = [[b, h, L, E], [b, h, S, E], [b, h, S, Ev]]
    if r.random() < 0.1:  # one dim off, a dim missing or extra
        t = r.choice(shapes)
        roll = r.random()
        if roll < 0.6:
            d = r.randrange(4)
            t[d] = max(t[d] + r.choice((-1, 1)), 0)
        elif roll < 0.8:
            t.pop(0)
        else:
            t.insert(0, 1)
    backward = r.random() < 0.5
    if backward:
        shapes.insert(0, [b, h, L, Ev] if r.random() < 0.95 else [b, h, L, Ev + 1])
    if big:
        most = max(most, 1 << 22)  # 65536 * 8 elements an input: halved, they would miss the limit
    while sum(math.prod(t) for t in shapes) > most:  # keep inline bindings small
        t = max(shapes, key=math.prod)  # halve its largest dim; terminates, every step shrinks the total
        d = max(range(len(t)), key=t.__getitem__)
        t[d] //= 2
    dts = [dt] * len(shapes)
    if r.random() < 0.05:
        dts[r.randrange(len(dts))] = r.choice((torch.float16, torch.float32, torch.float64))
    g = gpb.Graph(opset_version=1, device=sess.gdevice)
    K = gpb.GraphInput
    sources = []
    ins = []
    for d, shape in zip(dts, shapes):
        layout = r.choice(("offset", "rows")) if len(shape) == 4 and r.random() < 0.3 else None
        n = math.prod(shape)
        if layout == "offset":
            off = r.choice((1, 2, 3, 4, 7, 8))
            stored = [n + off]
        elif layout == "rows":
            b_, h_, l_, e_ = shape
            pad = r.choice((0, 1, 3, 8, 2 * h_ * e_))
            stored = [b_, l_, h_ * e_ + pad]
        else:
            stored = shape
        g.inputs.append(K(kind=K.KIND_TENSOR, meta=gpb.TensorMeta(dtype=TORCH_TO_PB[d], shape=stored)))
        ref = gpb.Arg(tensor=gpb.ValueRef(graph_input=len(g.inputs) - 1))

        def node(name, *args):
            g.nodes.append(gpb.Node(op_id=_OP_ID[name], args=list(args)))
            return gpb.Arg(tensor=gpb.ValueRef(node_output=gpb.NodeOutput(node=len(g.nodes) - 1, output=0)))

        if layout == "offset":
            ref = node("aten.slice.Tensor", ref, gpb.Arg(i=0), gpb.Arg(i=off), gpb.Arg(i=off + n), gpb.Arg(i=1))
            ref = node("aten.view.default", ref, gpb.Arg(ints=gpb.Int64List(values=shape)))
        elif layout == "rows":
            ref = node("aten.slice.Tensor", ref, gpb.Arg(i=2), gpb.Arg(i=0), gpb.Arg(i=h_ * e_), gpb.Arg(i=1))
            ref = node("aten.view.default", ref, gpb.Arg(ints=gpb.Int64List(values=[b_, l_, h_, e_])))
            ref = node("aten.transpose.int", ref, gpb.Arg(i=1), gpb.Arg(i=2))
        ins.append(ref)
        roll = r.random()
        if d.is_floating_point:
            x = torch.randn(stored, generator=torch.Generator().manual_seed(r.randrange(1 << 30))).to(d)
            if roll < 0.05:
                x = x * 6e4
            elif roll < 0.08:
                x.view(-1)[: max(x.numel() // 7, 1) if x.numel() else 0] = r.choice((math.nan, math.inf, -math.inf))
            elif roll < 0.1:
                x.zero_()
        else:
            x = torch.zeros(stored, dtype=d)
        sources.append(x)
    roll = r.random()
    if roll < 0.4:
        scale = NONE_ARG
    elif roll < 0.7:
        scale = gpb.Arg(f=r.choice(_SDPA_SCALES))
    else:  # a runtime scalar: V4 sees 1.0, the kernel the real value
        g.inputs.append(K(kind=K.KIND_SCALAR, meta=gpb.TensorMeta(dtype=gpb.DTYPE_FLOAT64)))
        sources.append(r.choice(_SDPA_SCALES))
        scale = gpb.Arg(tensor=gpb.ValueRef(graph_input=len(g.inputs) - 1))
    name = "reflop.sdpa_backward.default" if backward else "reflop.sdpa.default"
    g.nodes.append(gpb.Node(op_id=_OP_ID[name], args=[*ins, gpb.Arg(b=r.random() < 0.5), scale]))
    for k in range(3 if backward else 1):
        g.outputs.append(gpb.ValueRef(node_output=gpb.NodeOutput(node=len(g.nodes) - 1, output=k)))
    _set_output_meta(r, sess, g)
    return Case("sdpa", g, sources, _output_kinds(r, len(g.outputs)))


NONE_ARG = gpb.Arg(none=True)
_OP_ID = {o.name: i for i, o in OPS.items()}


def rnn_stack_case(r: random.Random, sess) -> Case:
    """reflop.lstm_stack/gru_stack and their backwards (ADR-078): 0-17
    layers, the layers' weights with one a dim off or missing, has_biases
    against the weight count, no masks or the wrong number, bool or float
    masks, a dropout of 0, 1 or NaN, and forged states."""
    cell = r.choice(("lstm", "gru"))
    backward = r.random() < 0.5
    L = r.choice((2, 2, 2, 3, 4)) if r.random() > 0.05 else r.choice((0, 1, 16, 17))
    T, B, I, H = (r.choice(_RNN_DIM) if r.random() > 0.03 else 0 for _ in range(4))
    G = (4 if cell == "lstm" else 3) * H
    W = G if cell == "lstm" else 5 * H
    dt = r.choice((torch.float32,) * 3 + (torch.float64, torch.float16, torch.bfloat16))
    bias = r.random() < 0.7
    shapes = {"input": [T, B, I], "hx": [L, B, H], "cx": [L, B, H], "grad_output": [T, B, H], "grad_hy": [L, B, H],
              "grad_cy": [L, B, H], "output": [T, B, H], "ys": [max(L - 1, 0), T, B, H], "cs": [L, T, B, H],
              "workspace": [L, T, B, W]}
    weights = []
    for k in range(L):
        weights += [[G, I if k == 0 else H], [G, H]] + ([[G], [G]] if bias else [])
    nmask = max(L - 1, 0) if r.random() < 0.5 else 0
    if r.random() < 0.05:
        nmask = r.choice((0, 1, L, L + 1))
    masks = [[T, B, H] for _ in range(nmask)]
    if r.random() < 0.1:  # one shape off
        pool = list(shapes.values()) + weights + masks
        t = r.choice(pool)
        if t:
            d = r.randrange(len(t))
            t[d] = max(t[d] + r.choice((-1, 1)), 0)
    if r.random() < 0.05 and weights:
        weights.pop(r.randrange(len(weights)))
    if backward:
        names = (["grad_output", "grad_hy"] + (["grad_cy"] if cell == "lstm" else []) + ["input", "hx"]
                 + (["cx"] if cell == "lstm" else []) + ["W", "bias", "p", "M", "output", "ys"]
                 + (["cs"] if cell == "lstm" else []) + ["workspace"])
    else:
        names = ["input", "hx"] + (["cx"] if cell == "lstm" else []) + ["W", "bias", "p", "M"]
    total = sum(math.prod(t) for t in list(shapes.values()) + weights + masks)
    if total > (1 << 22):
        return rnn_case(r, sess)
    g = gpb.Graph(opset_version=1, device=sess.gdevice)
    K = gpb.GraphInput
    sources, args = [], []

    def add(shape, d, forged=False):
        g.inputs.append(K(kind=K.KIND_TENSOR, meta=gpb.TensorMeta(dtype=TORCH_TO_PB[d], shape=shape)))
        if d == torch.bool:
            x = torch.rand(shape, generator=torch.Generator().manual_seed(r.randrange(1 << 30))) > 0.5
        elif forged and r.random() < 0.15:
            x = torch.full(shape, r.choice((math.nan, math.inf, -3e38))).to(d)
        else:
            x = torch.randn(shape, generator=torch.Generator().manual_seed(r.randrange(1 << 30))).to(d)
        sources.append(x)
        return gpb.ValueRef(graph_input=len(g.inputs) - 1)

    for n in names:
        if n == "W":
            args.append(gpb.Arg(tensors=gpb.TensorList(items=[add(w, dt) for w in weights])))
        elif n == "M":
            md = torch.bool if r.random() > 0.05 else dt
            args.append(gpb.Arg(tensors=gpb.TensorList(items=[add(m, md) for m in masks])))
        elif n == "bias":
            args.append(gpb.Arg(b=bias if r.random() > 0.05 else not bias))
        elif n == "p":
            args.append(gpb.Arg(f=r.choice((0.0, 0.25, 0.5)) if r.random() > 0.05 else r.choice((1.0, -0.5, math.nan))))
        elif n.startswith("grad_") and r.random() < 0.3:
            args.append(NONE_ARG)
        else:
            args.append(gpb.Arg(tensor=add(shapes[n], dt, forged=n in ("cs", "workspace", "ys", "output"))))
    name = f"reflop.{cell}_stack{'_backward' if backward else ''}.default"
    g.nodes.append(gpb.Node(op_id=_OP_ID[name], args=args))
    n_out = (3 + len(weights) if cell == "lstm" else 2 + len(weights)) if backward else (6 if cell == "lstm" else 4)
    for k in range(n_out):
        g.outputs.append(gpb.ValueRef(node_output=gpb.NodeOutput(node=0, output=k)))
    _set_output_meta(r, sess, g)
    return Case("rnn_stack", g, sources, _output_kinds(r, len(g.outputs)))


def rnn_bidir_case(r: random.Random, sess) -> Case:
    """reflop.lstm_bidir/gru_bidir and their backwards (GH#107): 0-3
    directions in hx, the directions' weights with one a dim off (the reverse
    one's w_ih as a stack's upper layer would have it) or missing, has_biases
    against the weight count, output gradients as None, and forged states."""
    cell = r.choice(("lstm", "gru"))
    backward = r.random() < 0.5
    D = 2 if r.random() > 0.05 else r.choice((0, 1, 3))
    T, B, I, H = (r.choice(_RNN_DIM) if r.random() > 0.03 else 0 for _ in range(4))
    G = (4 if cell == "lstm" else 3) * H
    W = G if cell == "lstm" else 5 * H
    dt = r.choice((torch.float32,) * 3 + (torch.float64, torch.float16, torch.bfloat16))
    bias = r.random() < 0.7
    shapes = {"input": [T, B, I], "hx": [D, B, H], "cx": [D, B, H], "grad_output": [T, B, 2 * H],
              "grad_hy": [D, B, H], "grad_cy": [D, B, H], "output": [T, B, 2 * H], "cs": [D, T, B, H],
              "workspace": [D, T, B, W]}
    weights = []
    for _ in range(2):
        weights += [[G, I], [G, H]] + ([[G], [G]] if bias else [])
    if r.random() < 0.1:  # one shape off
        t = r.choice(list(shapes.values()) + weights)
        if t:
            d = r.randrange(len(t))
            t[d] = max(t[d] + r.choice((-1, 1)), 0)
    if r.random() < 0.05:
        weights[4 if bias else 2][1] = H  # the reverse w_ih as a stack's upper layer: (G, H)
    if r.random() < 0.05:
        weights.pop(r.randrange(len(weights)))
    if backward:
        names = (["grad_output", "grad_hy"] + (["grad_cy"] if cell == "lstm" else []) + ["input", "hx"]
                 + (["cx"] if cell == "lstm" else []) + ["W", "bias", "output"]
                 + (["cs"] if cell == "lstm" else []) + ["workspace"])
    else:
        names = ["input", "hx"] + (["cx"] if cell == "lstm" else []) + ["W", "bias"]
    if sum(math.prod(t) for t in list(shapes.values()) + weights) > (1 << 22):
        return rnn_case(r, sess)
    g = gpb.Graph(opset_version=1, device=sess.gdevice)
    K = gpb.GraphInput
    sources, args = [], []

    def add(shape, forged=False):
        g.inputs.append(K(kind=K.KIND_TENSOR, meta=gpb.TensorMeta(dtype=TORCH_TO_PB[dt], shape=shape)))
        if forged and r.random() < 0.15:
            x = torch.full(shape, r.choice((math.nan, math.inf, -3e38))).to(dt)
        else:
            x = torch.randn(shape, generator=torch.Generator().manual_seed(r.randrange(1 << 30))).to(dt)
        sources.append(x)
        return gpb.ValueRef(graph_input=len(g.inputs) - 1)

    for n in names:
        if n == "W":
            args.append(gpb.Arg(tensors=gpb.TensorList(items=[add(w) for w in weights])))
        elif n == "bias":
            args.append(gpb.Arg(b=bias if r.random() > 0.05 else not bias))
        elif n.startswith("grad_") and r.random() < 0.3:
            args.append(NONE_ARG)
        else:
            args.append(gpb.Arg(tensor=add(shapes[n], forged=n in ("cs", "workspace", "output"))))
    name = f"reflop.{cell}_bidir{'_backward' if backward else ''}.default"
    g.nodes.append(gpb.Node(op_id=_OP_ID[name], args=args))
    n_out = (3 + len(weights) if cell == "lstm" else 2 + len(weights)) if backward else (5 if cell == "lstm" else 3)
    for k in range(n_out):
        g.outputs.append(gpb.ValueRef(node_output=gpb.NodeOutput(node=0, output=k)))
    _set_output_meta(r, sess, g)
    return Case("rnn_bidir", g, sources, _output_kinds(r, len(g.outputs)))


# ------------------------------------------------------------------ reflop.lstm / reflop.gru

_RNN_DIM = (1, 1, 2, 3, 7, 8, 16, 33, 64)


def rnn_case(r: random.Random, sess) -> Case:
    """reflop.lstm/gru and their backwards (ADR-077): every dim at 0, 1 and
    small sizes, one tensor a dim off or of another rank or dtype, biases or
    output gradients as None, one bias missing, the backward's cell states
    and workspace forged (NaN, inf, huge) or swapped for each other."""
    cell = r.choice(("lstm", "gru"))
    backward = r.random() < 0.5
    T, B, I, H = (r.choice(_RNN_DIM) if r.random() > 0.03 else 0 for _ in range(4))
    G = (4 if cell == "lstm" else 3) * H
    W = G if cell == "lstm" else 5 * H
    dt = r.choice((torch.float32,) * 3 + (torch.float64, torch.float16, torch.bfloat16)) if r.random() > 0.04 \
        else torch.int64
    if backward:
        names = (["grad_output", "grad_hy"] + (["grad_cy"] if cell == "lstm" else []) + ["input", "hx"]
                 + (["cx"] if cell == "lstm" else []) + ["w_ih", "w_hh", "output"]
                 + (["cs"] if cell == "lstm" else []) + ["workspace"])
    else:
        names = ["input", "hx"] + (["cx"] if cell == "lstm" else []) + ["w_ih", "w_hh", "b_ih", "b_hh"]
    want = {"input": [T, B, I], "hx": [B, H], "cx": [B, H], "w_ih": [G, I], "w_hh": [G, H], "b_ih": [G],
            "b_hh": [G], "grad_output": [T, B, H], "grad_hy": [B, H], "grad_cy": [B, H], "output": [T, B, H],
            "cs": [T, B, H], "workspace": [T, B, W]}
    shapes = {n: list(want[n]) for n in names}
    if r.random() < 0.08:  # one dim off, a dim missing or extra, or cs and workspace swapped
        n = r.choice(names)
        t = shapes[n]
        roll = r.random()
        if roll < 0.6 and t:
            d = r.randrange(len(t))
            t[d] = max(t[d] + r.choice((-1, 1)), 0)
        elif roll < 0.8 and t:
            t.pop(0)
        elif roll < 0.9:
            t.insert(0, 1)
        elif "workspace" in shapes and "cs" in shapes:
            shapes["workspace"], shapes["cs"] = shapes["cs"], shapes["workspace"]
    none = set()
    for n in ("grad_output", "grad_hy", "grad_cy", "b_ih", "b_hh"):
        if n in shapes and r.random() < 0.3:
            none.add(n)
    if {"b_ih", "b_hh"} & set(shapes) and r.random() < 0.9:  # both or neither, mostly
        none = (none | {"b_ih", "b_hh"}) if "b_ih" in none or "b_hh" in none else none - {"b_ih", "b_hh"}
    while sum(math.prod(t) for t in shapes.values()) > (1 << 22):
        t = max(shapes.values(), key=math.prod)
        d = max(range(len(t)), key=t.__getitem__)
        t[d] //= 2
    g = gpb.Graph(opset_version=1, device=sess.gdevice)
    K = gpb.GraphInput
    sources, args = [], []
    for n in names:
        if n in none:
            args.append(NONE_ARG)
            continue
        d = dt if r.random() > 0.02 else r.choice((torch.float32, torch.float64, torch.float16))
        g.inputs.append(K(kind=K.KIND_TENSOR, meta=gpb.TensorMeta(dtype=TORCH_TO_PB[d], shape=shapes[n])))
        if d.is_floating_point:
            x = torch.randn(shapes[n], generator=torch.Generator().manual_seed(r.randrange(1 << 30))).to(d)
            roll = r.random()
            if roll < 0.1 and n in ("cs", "workspace", "output"):
                x = torch.full(shapes[n], r.choice((math.nan, math.inf, -math.inf, 3e38, -0.0))).to(d)
            elif roll < 0.15:
                x = x * 6e4
        else:
            x = torch.zeros(shapes[n], dtype=d)
        sources.append(x)
        args.append(gpb.Arg(tensor=gpb.ValueRef(graph_input=len(g.inputs) - 1)))
    name = f"reflop.{cell}{'_backward' if backward else ''}.default"
    g.nodes.append(gpb.Node(op_id=_OP_ID[name], args=[*args, gpb.Arg(b=r.random() < 0.5)]))
    n_out = (7 if cell == "lstm" else 6) if backward else (5 if cell == "lstm" else 3)
    for k in range(n_out):
        g.outputs.append(gpb.ValueRef(node_output=gpb.NodeOutput(node=0, output=k)))
    _set_output_meta(r, sess, g)
    return Case("rnn", g, sources, _output_kinds(r, len(g.outputs)))


def case(seed: int, index: int, sess) -> Case:
    r = rng_for(seed, index)
    only = os.environ.get("REFLOP_FUZZ_GEN")
    if only not in (None, "", "sdpa", "rnn"):
        raise ValueError(f"REFLOP_FUZZ_GEN={only!r}: expected sdpa or rnn")
    if only == "sdpa":
        return sdpa_case(r, sess, 1 << 25)
    roll = r.random()
    if only == "rnn" or roll >= 0.96:
        roll = r.random()
        return rnn_stack_case(r, sess) if roll < 0.35 else rnn_bidir_case(r, sess) if roll < 0.7 else rnn_case(r, sess)
    if roll < 0.42:
        return random_case(r, sess)
    if roll < 0.82:
        return composed_case(r, sess)
    if roll < 0.93:
        return bytes_case(r, sess)
    return sdpa_case(r, sess)


_ = Call  # re-exported for corpus tools
