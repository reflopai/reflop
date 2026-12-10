# SPDX-License-Identifier: Apache-2.0
"""Validated rewrites of how a program runs (E7, ADR-122).

A rewrite changes how the worker runs a validated program, never what it
computes: every value a later node, a handle or the Guest can see has the
same contents, dtype, shape and strides as without it. The wire graph, its
hash and every validation stage stay as they are; the plan is made once per
registered graph (Session.register, after V4 and before V5) and only
execute.Executor.compile reads it.

Copy elision. A clone whose argument is read for the last time by it, is not
a program output and comes from a node (not a graph input) is planned as
"elidable". At run time it returns its argument itself instead of a copy,
but only when that argument already has the clone's validated strides, is
the only tensor on its storage (the storage use count, as buffer donation
checks it, ADR-120), starts at offset 0 and fills its storage exactly. Then
nothing else can see the memory, and a copy would hold the same bytes in
the same layout. Otherwise the clone copies as before.

Attention outputs in the kernel's layout. reflop.sdpa and
reflop.sdpa_backward return contiguous tensors (their meta), which costs a
copy of each fused kernel output. An output whose only reader is a
transpose or permute, read only by an elidable clone to contiguous_format,
is handed on in the kernel's own layout: nothing reads its strides but the
view, and the clone either finds the view already contiguous (the copy is
elided) or copies it into the contiguous layout V4 gave it.

Attention state kept for the backward. A reflop.sdpa_backward that reads
the same query, key and value values and the same is_causal and scale as a
reflop.sdpa earlier in the same program takes the fused kernel's output and
logsumexp from that node instead of running the forward kernel again. The
state is the worker's own, from this execute: it never comes from the
Guest and never outlives the execute. It is held from the forward node to
the backward node, and V5 counts it there (held_bytes).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from . import natives
from .graph import Program, Ref

CLONE = "aten.clone.default"
SDPA = "reflop.sdpa.default"
SDPA_BACKWARD = "reflop.sdpa_backward.default"
# Views that work on any strides: their output's actual layout follows the
# input's without a check that could fail.
LAYOUT_FREE_VIEWS = frozenset({"aten.transpose.int", "aten.permute.default"})


@dataclass(frozen=True)
class Rewrites:
    elide: frozenset = frozenset()          # clone node indices
    raw: dict = field(default_factory=dict)  # attention node index -> output indices kept in the kernel's layout
    keep: dict = field(default_factory=dict)  # forward node index -> backward node index
    reuse: dict = field(default_factory=dict)  # backward node index -> forward node index
    held: dict = field(default_factory=dict)  # forward node index -> (backward node index, bytes held)


NONE = Rewrites()


def _refs(a):
    if isinstance(a, Ref):
        yield a
    elif isinstance(a, list):
        for x in a:
            if isinstance(x, Ref):
                yield x


def _same_constant(a, b) -> bool:
    """Equal values of the same type (1 and 1.0 and True differ); refs to the
    same scalar input are equal dataclasses."""
    return type(a) is type(b) and a == b


def _up(x: int, m: int) -> int:
    return -(-x // m) * m


def held_bytes(prog: Program, fwd) -> int:
    """What the forward keeps for its backward: the kernel's output and its
    logsumexp (float32, per query row; the efficient kernel pads the rows to
    32, counted as 128), each rounded up to the caching allocator's 2 MiB
    blocks. The flash kernel's seed and offset are a few bytes; the rest of
    its state is None for dense inputs."""
    q, v = prog.metas[fwd.args[0]], prog.metas[fwd.args[2]]
    b, h, l_, _ = q.shape
    out = b * h * l_ * v.shape[-1] * q.element_size()
    lse = b * h * _up(l_, 128) * 4
    return _up(out, 2 << 20) + _up(lse, 2 << 20) + (2 << 20)


def plan(prog: Program, device_type: str) -> Rewrites:
    users: dict = {}
    for n in prog.nodes:
        for a in n.args:
            for r in _refs(a):
                users.setdefault(r, []).append(n)
    outputs = set(prog.outputs)

    elide = set()
    for n in prog.nodes:
        if n.op.name != CLONE or not n.args or not isinstance(n.args[0], Ref):
            continue
        r = n.args[0]
        m = prog.metas.get(r)
        # Integer tensors carry verified value ranges (validators.set_range)
        # through RANGE_PRESERVING ops on a longer path; they keep the copy.
        if (r.node < 0 or r in outputs or prog.last_use.get(r) != n.index or not isinstance(m, torch.Tensor)
                or not (m.dtype.is_floating_point or m.dtype.is_complex)):
            continue
        elide.add(n.index)

    raw: dict = {}
    for n in prog.nodes:
        if n.op.name not in (SDPA, SDPA_BACKWARD):
            continue
        ks = []
        for k in range(n.outputs):
            r = Ref(n.index, k)
            us = users.get(r, [])
            if r in outputs or len(us) != 1 or us[0].op.name not in LAYOUT_FREE_VIEWS:
                continue
            view = us[0]
            if view.args[0] != r or any(r in _refs(a) for a in view.args[1:]):
                continue
            v = Ref(view.index, 0)
            vs = users.get(v, [])
            if v in outputs or len(vs) != 1 or vs[0].index not in elide or vs[0].args[0] != v:
                continue
            fmt = vs[0].args[1] if len(vs[0].args) > 1 else None
            if fmt is not torch.contiguous_format:
                continue
            ks.append(k)
        if ks:
            raw[n.index] = frozenset(ks)

    keep, reuse, held = {}, {}, {}
    forwards: dict = {}
    for n in prog.nodes:
        if n.op.name == SDPA and len(n.args) == 5 and all(isinstance(a, Ref) for a in n.args[:3]):
            forwards[tuple(n.args[:3])] = n
        elif n.op.name == SDPA_BACKWARD and len(n.args) == 6:
            f = forwards.get(tuple(n.args[1:4]))
            if (f is None or f.index in keep or not all(_same_constant(a, b) for a, b in zip(f.args[3:], n.args[4:]))):
                continue
            q, k, v = (prog.metas[r] for r in f.args[:3])
            if natives.kernel(q, k, v, f.args[3], device_type) == "math":
                continue  # the math path keeps no state
            keep[f.index] = n.index
            reuse[n.index] = f.index
            held[f.index] = (n.index, held_bytes(prog, f))
    if not (elide or raw or keep):
        return NONE
    return Rewrites(frozenset(elide), raw, keep, reuse, held)
