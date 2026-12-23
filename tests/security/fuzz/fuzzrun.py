# SPDX-License-Identifier: Apache-2.0
"""Run fuzz cases against an in-process worker Session and check the
properties of GH#4 (ADR-044):

1. Decode (V1) of a corrupted frame fails only with a decode or protocol
   error, as the worker's control loop expects.
2. No exception escapes `Session.handle`: every request ends in exactly one
   final response, a result or a structured error with a stage set. An
   `INTERNAL` error is a bug, except the known E3 fail-closed check (a
   kernel's output shape differs from what V4 validated).
3. A result matches what registration promised: the returned outputs have
   the registered output metadata.
4. Execution holds no more memory than V5 computed (`peak_memory_bytes`),
   within a small allowance for transient copies (see `allowance`). On
   CUDA the caching allocator's own peak is checked too (`DeviceBytes`):
   it also sees what a kernel allocates inside, which `LiveBytes` cannot.
   Not for a convolution under cuDNN's benchmark mode, which may pick an
   algorithm with a larger workspace than V5 counts.
5. The worker keeps serving after every case.
6. On CUDA, no request leaves an asynchronous kernel fault behind (the
   device is synchronized after each one, so a fault is pinned to the
   request that caused it).
7. Only a failed reflop.guard fences the session, and a fenced session
   refuses an execute until ClearGuardFence (ADR-124). The fence is then
   cleared, as the client does, so it does not carry over into the next
   case on a shared session (GH#217).

Cases are written as replay files (framed WorkerEnvelopes, the worker's
own wire format) so a failure can be added to `corpus/`."""

from __future__ import annotations

import math
import os
import struct
import weakref
from pathlib import Path

import graphgen
import torch
from google.protobuf.message import DecodeError
from graphgen import Case
from reflop_worker import wire
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb
from reflop_worker._pb import worker_pb2 as wpb
from reflop_worker.dtypes import PB_TO_TORCH, TORCH_TO_PB
from reflop_worker.errors import FatalError
from reflop_worker.ops_generated import OPS
from reflop_worker.safetensors import tensor_bytes
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

CORPUS = Path(__file__).resolve().parent / "corpus"
CONVOLUTIONS = frozenset(op_id for op_id, spec in OPS.items() if "convolution" in spec.name)


class LiveBytes(TorchDispatchMode):
    """Bytes of tensor storage alive at once, for storages created by aten
    calls made while the mode is active (all of a worker execute: bindings,
    node outputs, runtime checks, output copies). Storages in exclude (by
    data pointer) existed before and are not counted."""

    def __init__(self, exclude: set[int] | frozenset = frozenset()) -> None:
        super().__init__()
        self.exclude = exclude
        self.live = 0
        self.peak = 0
        self._refs: dict[int, list] = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tree_flatten(out)[0]:
            if isinstance(t, torch.Tensor) and t.device.type != "meta":
                st = t.untyped_storage()
                ptr, nb = st.data_ptr(), st.nbytes()
                if nb == 0 or ptr in self.exclude:
                    continue
                e = self._refs.get(ptr)
                if e is None:
                    e = self._refs[ptr] = [0, nb]
                    self.live += nb
                    self.peak = max(self.peak, self.live)
                e[0] += 1
                weakref.finalize(t, self._drop, ptr)
        return out

    def _drop(self, ptr: int) -> None:
        e = self._refs.get(ptr)
        if e is None:
            return
        e[0] -= 1
        if e[0] == 0:
            del self._refs[ptr]
            self.live -= e[1]


class DeviceBytes:
    """The CUDA caching allocator's peak during an execute, above what was
    allocated before it: every allocation, including the ones a kernel makes
    inside (mm's contiguous copy of an expanded input, cdist's buffers),
    which LiveBytes cannot see (BUGS #89 item 2). On the CPU there is no
    allocator counter to read, so only LiveBytes runs there."""

    # The allocator rounds each block up to 512 bytes: a few blocks per node,
    # and one per tensor the graph takes or returns (fused optimizers take
    # lists of them). cuBLAS's 32 MiB workspace per GEMM call is V5's own to
    # count (cost.CUBLAS).
    ROUNDING = 512 * 8

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.base = 0
        self.peak = 0

    def __enter__(self):
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        self.base = torch.cuda.memory_allocated(self.device)
        return self

    def __exit__(self, *exc):
        torch.cuda.synchronize(self.device)
        self.peak = torch.cuda.max_memory_allocated(self.device) - self.base
        return False

    def slack(self, nodes: int, tensors: int = 0) -> int:
        return self.ROUNDING * max(nodes, 1) + 512 * tensors


def allowance(registered: cpb.GraphRegistered, ex: cpb.Execute) -> int:
    """Transient memory V5 does not count, by design: a contiguous copy of
    each returned output while it is serialized, and a runtime check's
    temporary over its input (both at most one tensor of the graph). Read
    from the request, so corpus replays, which have no Case, are checked
    too."""
    largest = max([_nbytes(m) for m in registered.output_meta] +
                  [_nbytes(b.inline.meta) for b in ex.bindings if b.HasField("inline")] + [0])
    return 2 * largest + 4096


def _nbytes(m: gpb.TensorMeta) -> int:
    return math.prod(m.shape) * PB_TO_TORCH[m.dtype].itemsize if m.dtype in PB_TO_TORCH else 0


def _handle(i: int) -> bytes:
    return bytes([0x10]) + i.to_bytes(15, "big")


def execute_request(case: Case) -> cpb.Execute:
    ex = cpb.Execute()
    K = gpb.GraphInput
    for gi, src in zip(case.graph.inputs, case.inputs):
        b = cpb.Binding()
        if isinstance(src, torch.Tensor):
            b.inline.meta.CopyFrom(gpb.TensorMeta(dtype=TORCH_TO_PB[src.dtype], shape=list(src.shape)))
            b.inline.data = tensor_bytes(src)
        elif gi.kind == K.KIND_SCALAR and src is not None:
            if isinstance(src, bool):
                b.scalar.b = src
            elif isinstance(src, int) and -(2**63) <= src < 2**63:
                b.scalar.i = src
            elif isinstance(src, complex):
                b.scalar.c.real, b.scalar.c.imag = src.real, src.imag
            elif isinstance(src, float):
                b.scalar.f = src
        ex.bindings.append(b)
    for k, kind in enumerate(case.outputs):
        spec = cpb.OutputSpec(kind=kind)
        if kind == cpb.OutputSpec.KIND_STORE:
            spec.handle = _handle(k + 1)
        ex.outputs.append(spec)
    return ex


def frames(case: Case) -> list[bytes]:
    """The case as the frames the worker would read (register, then execute
    with an empty graph_hash that replay fills in)."""
    if case.kind == "bytes":
        return [case.raw]
    reg = wpb.WorkerEnvelope(client=cpb.Envelope(request_id=1, register_graph=cpb.RegisterGraph(graph=case.graph)))
    out = [reg.SerializeToString()]
    if case.graph.outputs:
        out.append(wpb.WorkerEnvelope(client=cpb.Envelope(request_id=2, execute=execute_request(case)))
                   .SerializeToString())
    return out


def save(case: Case, path: Path) -> None:
    save_frames(frames(case), path)


def save_frames(frs: list[bytes], path: Path) -> None:
    with open(path, "wb") as f:
        for fr in frs:
            f.write(struct.pack(">I", len(fr)) + fr)


def load(path: Path) -> list[bytes]:
    data = path.read_bytes()
    out, i = [], 0
    while i < len(data):
        (n,) = struct.unpack(">I", data[i:i + 4])
        out.append(data[i + 4:i + 4 + n])
        i += 4 + n
    return out


def decode(frame: bytes):
    """What the worker's control loop does with a frame (wire.Channel.recv)."""
    msg = wpb.WorkerEnvelope()
    msg.ParseFromString(frame)
    wire.check_frame(msg)
    return msg


def run_frames(sess, frs: list[bytes]) -> list[str]:
    """Run decoded frames through the session; the findings, if any."""
    findings: list[str] = []
    registered, nodes, tensors = None, 0, 0
    for fr in frs:
        try:
            env = decode(fr)
        except (DecodeError, wire.ProtocolError, RecursionError):
            return findings
        except Exception as e:  # noqa: BLE001 - property 1
            return [f"decode raised {type(e).__name__}: {e}"]
        if env.WhichOneof("body") != "client":
            return findings
        req = env.client
        which = req.WhichOneof("body")
        if which == "execute":
            if registered is None:
                return findings
            req.execute.graph_hash = registered.graph_hash
        meter = LiveBytes() if which == "execute" else None
        dmeter = DeviceBytes(sess.device) if meter is not None and sess.device.type == "cuda" else None
        out: list = []
        try:
            if meter is None:
                sess.handle(req, out.append)
            elif dmeter is None:
                with meter:
                    sess.handle(req, out.append)
            else:
                with dmeter, meter:
                    sess.handle(req, out.append)
        except FatalError as e:
            return [f"{which}: worker lost its device: {e}"]
        except Exception as e:  # noqa: BLE001 - property 2
            return [f"{which}: {type(e).__name__} escaped Session.handle: {str(e)[:300]}"]
        fault = device_fault(sess)
        if fault:
            return [f"{which}: {fault}"]
        finals = [o for o in out if o.end]
        if len(finals) != 1:
            return [f"{which}: {len(finals)} final responses"]
        r = finals[0]
        body = r.WhichOneof("body")
        guard_failed = body == "error" and r.error.code == cpb.ERROR_GUARD_FAILED
        if sess.fenced and not guard_failed:
            return [f"{which}: the session is fenced, but no reflop.guard failed"]
        if body == "error":
            e = r.error
            if e.code == cpb.ERROR_INTERNAL:
                findings.append(f"{which}: INTERNAL error: {e.message[:300]}")
            if e.stage == cpb.STAGE_NONE and e.code not in (cpb.ERROR_PROTOCOL, cpb.ERROR_UNKNOWN_GRAPH):
                findings.append(f"{which}: error without a stage: {cpb.ErrorCode.Name(e.code)} {e.message[:200]}")
            if guard_failed:
                findings += check_fence(sess, req)
            return findings
        if which == "register_graph":
            if body != "graph_registered":
                return [f"register answered {body}"]
            g = req.register_graph.graph
            registered, nodes = r.graph_registered, len(g.nodes)
            tensors = len(g.inputs) + len(g.outputs)
        elif which == "execute":
            if body != "execute_result":
                return [f"execute answered {body}"]
            res = r.execute_result
            returned = [m for m, s in zip(registered.output_meta, req.execute.outputs)
                        if s.kind == cpb.OutputSpec.KIND_RETURN]
            got = [t.meta for t in res.returned]
            if [(m.dtype, list(m.shape)) for m in got] != [(m.dtype, list(m.shape)) for m in returned]:
                findings.append(f"returned {[(m.dtype, list(m.shape)) for m in got]}, registered "
                                f"{[(m.dtype, list(m.shape)) for m in returned]}")
            for t in res.returned:
                if len(t.data) != _nbytes(t.meta):
                    findings.append(f"returned {len(t.data)} bytes for {t.meta.dtype}{list(t.meta.shape)}")
            limit = registered.peak_memory_bytes + allowance(registered, req.execute)
            if meter.peak > limit:
                findings.append(f"execute held {meter.peak} bytes; V5 computed {registered.peak_memory_bytes}")
            searched = torch.backends.cudnn.benchmark and any(n.op_id in CONVOLUTIONS for n in g.nodes)
            if dmeter is not None and not searched and dmeter.peak > limit + dmeter.slack(nodes, tensors):
                findings.append(f"execute allocated {dmeter.peak} device bytes; V5 computed "
                                f"{registered.peak_memory_bytes}")
            _free_stored(sess, req.execute)
    return findings


def check_fence(sess, req: cpb.Envelope) -> list[str]:
    """After a failed reflop.guard the session refuses device work until the
    client sends ClearGuardFence (ADR-124). Check that it does, then clear
    the fence as the client would, so the fence does not carry over into the
    cases that run after this one on the same session (GH#217)."""
    if not sess.fenced:
        return ["execute: a reflop.guard failed, but the session is not fenced"]
    out: list = []
    sess.handle(cpb.Envelope(request_id=4, execute=req.execute), out.append)
    if len(out) != 1 or out[0].WhichOneof("body") != "error" or out[0].error.code != cpb.ERROR_GUARD_FENCED:
        return [f"fenced session answered an execute with {[o.WhichOneof('body') for o in out]}"]
    out = []
    sess.handle(cpb.Envelope(request_id=5, clear_guard_fence=cpb.ClearGuardFence()), out.append)
    if len(out) != 1 or out[0].WhichOneof("body") != "guard_fence_cleared" or sess.fenced:
        return [f"clear_guard_fence answered {[o.WhichOneof('body') for o in out]}"]
    return []


def _free_stored(sess, ex: cpb.Execute) -> None:
    hs = [o.handle for o in ex.outputs if o.kind == cpb.OutputSpec.KIND_STORE]
    if hs:
        sess.handle(cpb.Envelope(request_id=3, free=cpb.Free(handles=hs)), lambda _e: None)


def still_serving(sess) -> str | None:
    g = gpb.Graph(opset_version=1, device=sess.gdevice)
    g.inputs.append(gpb.GraphInput(kind=gpb.GraphInput.KIND_TENSOR,
                                   meta=gpb.TensorMeta(dtype=gpb.DTYPE_FLOAT32, shape=[2])))
    from helpers import NAME

    g.nodes.append(gpb.Node(op_id=NAME["aten.neg.default"],
                            args=[gpb.Arg(tensor=gpb.ValueRef(graph_input=0))]))
    g.outputs.append(gpb.ValueRef(node_output=gpb.NodeOutput(node=0, output=0)))
    g.output_meta.append(gpb.TensorMeta(dtype=gpb.DTYPE_FLOAT32, shape=[2]))
    case = Case("random", g, [torch.ones(2)], [cpb.OutputSpec.KIND_RETURN])
    out: list = []
    sess.handle(cpb.Envelope(request_id=8, register_graph=cpb.RegisterGraph(graph=g)), out.append)
    if out[-1].WhichOneof("body") != "graph_registered":
        return f"worker stopped serving: {out[-1]}"
    ex = execute_request(case)
    ex.graph_hash = out[-1].graph_registered.graph_hash
    out = []
    sess.handle(cpb.Envelope(request_id=9, execute=ex), out.append)
    if out[-1].WhichOneof("body") != "execute_result":
        return f"worker stopped serving: {out[-1]}"
    return None


def device_fault(sess) -> str | None:
    """A kernel fault the last request left on the device (property 6)."""
    if sess.device.type != "cuda":
        return None
    try:
        torch.cuda.synchronize(sess.device)
    except Exception as e:  # noqa: BLE001 - any failure here is the finding
        return f"device fault: {type(e).__name__}: {str(e)[:300]}"
    return None


def fuzz_graphs(sess, seed: int, start: int, end: int, *, first: bool = False, progress=None,
                suffix: str = "") -> list[str]:
    """Cases start..end of a seed on one session; the failures. With first,
    stop at the first one (a CUDA child process, whose context a fault may
    have killed). progress(i) is called before case i runs."""
    out = artifact_dir()
    tag = "" if sess.device.type == "cpu" else f"{sess.device.type}-"
    failures = []
    for i in range(start, end):
        if progress is not None:
            progress(i)
        c = graphgen.case(seed, i, sess)
        if out is not None:
            save(c, out / f"{tag}current.bin")
        findings = run_frames(sess, frames(c))
        if not findings and i % 50 == 0:
            gone = still_serving(sess)
            findings = [gone] if gone else []
        if findings:
            failures.append(f"seed {seed} case {i} ({c.kind}): " + "; ".join(findings))
            if out is not None:
                save(c, out / f"{tag}seed{seed}-case{i}{suffix}.bin")
            if first:
                break
    return failures


def retarget(frs: list[bytes], device: gpb.Device) -> list[bytes]:
    """Replay frames recorded on a CPU session with their graphs (and
    device arguments naming the CPU) moved to device, so the corpus also
    runs on CUDA. A frame that is not a canonical WorkerEnvelope (corrupt
    bytes, a file) is kept as it is."""
    cpu = gpb.Device(kind=gpb.DEVICE_CPU)
    out = []
    for fr in frs:
        env = wpb.WorkerEnvelope()
        try:
            env.ParseFromString(fr)
        except DecodeError:
            out.append(fr)
            continue
        if env.SerializeToString() != fr or env.client.WhichOneof("body") != "register_graph":
            out.append(fr)
            continue
        g = env.client.register_graph.graph
        if g.device == cpu:
            g.device.CopyFrom(device)
        for n in g.nodes:
            for a in n.args:
                if a.WhichOneof("value") == "device" and a.device == cpu:
                    a.device.CopyFrom(device)
        out.append(env.SerializeToString())
    return out


def tuned(seed: int) -> bool:
    """Whether a seed's CUDA session has the optional features on
    (graphgen.make_session): every other seed, or as REFLOP_FUZZ_TUNED says
    (0 or 1), which also sets it for the corpus replay."""
    v = os.environ.get("REFLOP_FUZZ_TUNED")
    return seed % 2 == 1 if v is None else v == "1"


def fuzz_device() -> str:
    """REFLOP_FUZZ_DEVICE: cpu (the default, and CI's) or cuda."""
    d = os.environ.get("REFLOP_FUZZ_DEVICE", "cpu")
    if d not in ("cpu", "cuda"):
        raise ValueError(f"REFLOP_FUZZ_DEVICE={d!r}: expected cpu or cuda")
    if d == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("REFLOP_FUZZ_DEVICE=cuda, but CUDA is not available")
    return d


def artifact_dir() -> Path | None:
    d = os.environ.get("REFLOP_FUZZ_OUT")
    if not d:
        return None
    p = Path(d)
    p.mkdir(parents=True, exist_ok=True)
    return p
