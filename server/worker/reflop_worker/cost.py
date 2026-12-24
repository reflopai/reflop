# SPDX-License-Identifier: Apache-2.0
"""Stage V5: cost and peak-memory estimates (PLAN.md §9.2, §9.6).

The FLOP estimate feeds the optional per-execute FLOP quota and the audit
log. Every op is charged at least the largest tensor it reads (at its
expanded size) or the outputs it writes; ops that do more (convolutions,
distances, pools, FFTs, linalg) have their own rules, and only gathers and
views are charged by their outputs alone. The peak-memory estimate (liveness analysis over meta sizes, plus the
contiguous copies kernels make of non-contiguous inputs and the WORKSPACE a
few kernels allocate beyond their outputs) is checked against
the device's total memory: a graph that cannot fit fails fast, before any
allocation.
"""

from __future__ import annotations

import functools
import math
import platform

import torch

from ._pb import graph_pb2 as gpb
from .graph import Program, Ref
from .outmeta import _smf


def _numel(t) -> int:
    return int(t.numel()) if isinstance(t, torch.Tensor) else 0


def _bytes(t) -> int:
    if not isinstance(t, torch.Tensor):
        return 0
    return int(t.numel()) * t.element_size()


def _linear(ins, outs) -> int:
    """Every element the kernel reads or writes, at least once: the largest
    input (an expanded one at its full size) or all of the outputs. A loss
    reads its whole input and returns one number."""
    largest = max((_numel(t) for t in ins), default=0)
    return max(largest, sum(_numel(t) for t in outs))


def _batch(t) -> int:
    return math.prod(t.shape[:-2])


def _conv_macs(inp, w, out, transposed) -> int:
    """Multiply-adds of a convolution: each output element (each input
    element when transposed) meets in/groups (out/groups) channels of the
    kernel."""
    k = math.prod(w.shape[2:]) if w.dim() > 2 else 1
    c = w.shape[1] if w.dim() > 1 else 1
    return (inp if transposed else out).numel() * c * k


def _conv_forward_flops(node, ins, outs) -> int:
    return 2 * _conv_macs(ins[0], ins[1], outs[0], node.args[6] is True)


def _conv_backward_flops(node, ins, outs) -> int:
    """Grad input and grad weight each cost one forward; grad bias reads
    grad_output once."""
    go, inp, w = ins[0], ins[1], ins[2]
    mask = node.args[10]
    f = 2 * _conv_macs(inp, w, go, node.args[7] is True) * (bool(mask[0]) + bool(mask[1]))
    return f + (go.numel() if mask[2] else 0)


def _cdist_flops(scale):
    def f(node, ins, outs) -> int:
        off = 1 if node.op.name == "aten._cdist_backward.default" else 0
        bt, r1, r2, m, _ = _cdist_sizes(ins[off], ins[off + 1])
        return scale * bt * r1 * r2 * m
    return f


def _pdist_flops(scale):
    def f(node, ins, outs) -> int:
        x = ins[1] if node.op.name == "aten._pdist_backward.default" else ins[0]
        n, m = x.shape[0], x.shape[1]
        return scale * n * (n - 1) // 2 * m
    return f


def _pool_flops(grad_first: bool, dims: int):
    """Every output element (grad_output element, backward) visits its whole
    window: kernel_size is the argument after the tensors, one int for every
    spatial dim or one for all of them."""
    def f(node, ins, outs) -> int:
        k = node.args[2 if grad_first else 1]
        window = k[0] ** dims if len(k) == 1 else math.prod(k)
        return (_numel(ins[0]) if grad_first else _numel(outs[0])) * window
    return f


def _embedding_bag_flops(node, ins, outs) -> int:
    """One row of the embedding dim per index: the indices, not the bags."""
    return _numel(ins[1]) * ins[0].shape[-1]


def _fft_flops(node, ins, outs) -> int:
    """5 n log2 n for each transform of n points over the FFT dims."""
    x, y = ins[0], outs[0]
    n = math.prod(max(x.shape[d], y.shape[d]) for d in node.args[1])
    return 5 * max(_numel(x), _numel(y)) * max(1, math.ceil(math.log2(max(n, 2))))


def _search_flops(seq_arg: int):
    """A binary search per value: only log2 of the boundaries is read."""
    def f(node, ins, outs) -> int:
        seq = ins[seq_arg]
        steps = max(1, math.ceil(math.log2(seq.shape[-1] + 1))) if seq.dim() else 1
        return max(_numel(outs[0]), _numel(ins[1 - seq_arg])) * steps
    return f


def _matrix_exp_matmuls(dtype) -> int:
    """The most matmuls linalg_matrix_exp can run: up to 5 for its
    polynomial, then one squaring per doubling of the norm past the
    polynomial's range. The count depends on the values, which V5 does not
    see, so charge the largest finite norm the dtype holds. On the
    CPU (torch 2.15) that took 21, 133, 132 and 1029 matmuls for float16,
    bfloat16, float32 and float64; an ordinary matrix takes 6 to 23."""
    try:
        top = torch.finfo(dtype).max
    except TypeError:
        top = torch.finfo(torch.float64).max
    return math.ceil(math.log2(top)) + 5


def _matrix_exp_flops(node, ins, outs) -> int:
    a = ins[0]
    return _batch(a) * _matrix_exp_matmuls(a.dtype) * 2 * a.shape[-1] ** 3


# Linalg ops whose square matrix is not their first argument.
CUBIC_MATRIX = {"aten.cholesky_solve.default": 1, "aten.triangular_solve.default": 1}


def _cubic_flops(node, ins, outs) -> int:
    """n^3 to factor the matrix in every (broadcast) batch, and 2 n per
    element of each right-hand side to solve against it."""
    a = ins[CUBIC_MATRIX.get(node.op.name, 0)]
    if not isinstance(a, torch.Tensor) or a.dim() < 2:
        return 0
    rhs = [t for t in ins if isinstance(t, torch.Tensor) and t is not a and t.dim() >= 2]
    try:
        bt = math.prod(torch.broadcast_shapes(a.shape[:-2], *(t.shape[:-2] for t in rhs)))
    except RuntimeError:
        bt = max([_batch(a)] + [_batch(t) for t in rhs])
    n = max(a.shape[-1], a.shape[-2])
    return bt * n ** 3 + 2 * n * sum(_numel(t) for t in rhs)



def _resize_sizes(node, ins, outs):
    """(input, output) spatial sizes of a resize or its backward, and
    whether scales were given with the sizes."""
    x, y = ins[0], outs[0]
    if "_backward" in node.op.name:
        x, y = y, x
    given = not node.op.name.endswith(".vec") and any(isinstance(a, float) for a in node.args)
    return tuple(x.shape[2:]), tuple(y.shape[2:]), given


def _antialias_flops(node, ins, outs) -> int:
    """The antialiased resize works one axis at a time, so its work grows
    with input height x output width, which neither tensor has: a column of
    8192 resized to a row of 8192 visits 2**26 elements. The filter covers
    about 2 max(1, n / m) of the n inputs for each of the m outputs; a given
    scale can widen it to n + m (prechecks._scales)."""
    src, dst, given = _resize_sizes(node, ins, outs)
    return 4 * math.prod(ins[0].shape[:2]) * math.prod(n + m if given else max(n, m) for n, m in zip(src, dst))


# Ops that cost more than the elements they read and write (each is also
# charged at least _linear).
FLOPS = {"aten.convolution.default": _conv_forward_flops,
         "aten.convolution_backward.default": _conv_backward_flops,
         "aten._cdist_forward.default": _cdist_flops(2), "aten._cdist_backward.default": _cdist_flops(4),
         "aten._pdist_forward.default": _pdist_flops(2), "aten._pdist_backward.default": _pdist_flops(4),
         "aten.avg_pool1d.default": _pool_flops(False, 1),
         "aten.avg_pool2d.default": _pool_flops(False, 2),
         "aten.avg_pool3d.default": _pool_flops(False, 3),
         "aten.max_pool2d_with_indices.default": _pool_flops(False, 2),
         "aten.max_pool3d_with_indices.default": _pool_flops(False, 3),
         "aten.avg_pool2d_backward.default": _pool_flops(True, 2),
         "aten.avg_pool3d_backward.default": _pool_flops(True, 3),
         "aten._embedding_bag.default": _embedding_bag_flops,
         "aten._embedding_bag_backward.default": _embedding_bag_flops,
         "aten._embedding_bag_dense_backward.default": _embedding_bag_flops,
         "aten._fft_r2c.default": _fft_flops, "aten._fft_c2r.default": _fft_flops,
         "aten._fft_c2c.default": _fft_flops,
         "aten.linalg_matrix_exp.default": _matrix_exp_flops,
         **{f"aten._upsample_bilinear2d_aa{o}": _antialias_flops for o in (".vec", ".default", "_backward.default")},
         # A comparison, a NaN check and an index for each element.
         "aten.cummax.default": lambda node, ins, outs: 3 * _numel(ins[0]),
         "aten.cummin.default": lambda node, ins, outs: 3 * _numel(ins[0]),
         # Every tensor of the list, not the largest one.
         "aten._foreach_norm.Scalar": lambda node, ins, outs: sum(_numel(t) for t in ins)}

# Ops charged by their outputs alone, however large an input is: gathers,
# which read one element per element they return, a binary search, and ops
# that read only an input's shape. Views (OpOverload.is_view) are charged
# the same way.
OUTPUT_SIZED = {"aten.index.Tensor", "aten._unsafe_index.Tensor", "aten.index_select.default",
                "aten.gather.default", "aten.take.default", "aten.embedding.default",
                "aten.select_copy.int", "aten.slice_copy.Tensor", "aten.diagonal_copy.default",
                "reflop.dataset_gather.default", "aten.resize_.default",
                "aten.new_zeros.default", "aten.new_ones.default", "aten.new_full.default",
                "aten.new_empty.default", "aten.new_empty_strided.default",
                "aten.sym_size.int", "aten.sym_stride.int", "aten.sym_numel.default",
                "aten.sym_storage_offset.default", "aten.sym_is_contiguous.default"}
SEARCH = {"aten.searchsorted.Tensor": _search_flops(0), "aten.bucketize.Tensor": _search_flops(1)}


def _attention_flops(name, ins) -> int:
    """2 L S E for the scores and 2 L S Ev for the output, in every batch and
    head. A backward computes the scores again and four products like them;
    reflop.sdpa_backward runs the whole forward again (ADR-070). Every
    backward takes grad_out before q, k and v."""
    backward = "backward" in name
    q, k, v = ins[1:4] if backward else ins[:3]
    # The widest of each batch and head dim: they broadcast, and with
    # enable_gqa several heads of q share one of k and v.
    n = max(t.dim() for t in (q, k, v)) - 2
    dims = zip(*([1] * (n + 2 - t.dim()) + list(t.shape[:-2]) for t in (q, k, v)))
    lead = math.prod(0 if 0 in d else max(d) for d in dims)
    f = 2 * lead * q.shape[-2] * k.shape[-2] * (q.shape[-1] + v.shape[-1])
    if not backward:
        return f
    return 3 * f if name.startswith("reflop.") else 5 * f // 2


def node_flops(node, ins: list, outs: list) -> int:
    kind = node.op.cost
    name = node.op.name
    out0 = outs[0] if outs else None
    f = FLOPS.get(name)
    if f is not None:
        return max(f(node, ins, outs), _linear(ins, outs))
    if name in SEARCH:
        return SEARCH[name](node, ins, outs)
    if kind == "matmul":
        tens = [t for t in ins if isinstance(t, torch.Tensor)]
        if name.startswith(("aten.mm", "aten._int_mm", "aten.addmm", "aten._addmm_activation", "aten._scaled_mm")):
            a, b = [t for t in tens if t.dim() == 2][-2:]
            return 2 * a.shape[0] * a.shape[1] * b.shape[1]
        if name.startswith(("aten.bmm", "aten.baddbmm", "aten.addbmm")):
            a, b = [t for t in tens if t.dim() == 3][-2:]
            return 2 * a.shape[0] * a.shape[1] * a.shape[2] * b.shape[2]
        if name.startswith(("aten.dot", "aten.vdot")):
            return 2 * _numel(tens[0])
        if name.startswith(("aten.mv", "aten.addmv")):
            m = [t for t in tens if t.dim() == 2][0]
            return 2 * m.numel()
        return _numel(out0)
    if kind == "attention":
        return max(_attention_flops(name, ins), _linear(ins, outs))
    if kind == "rnn":
        return rnn_flops(name, ins)
    if kind == "reduce":
        return sum(_numel(t) for t in ins if isinstance(t, torch.Tensor))
    if kind == "sort":
        n = _numel(ins[0])
        return int(n * max(1.0, math.log2(max(n, 2))))
    if kind == "cubic":
        return _cubic_flops(node, ins, outs)
    if name in OUTPUT_SIZED or getattr(getattr(node.op, "fn", None), "is_view", False):
        return sum(_numel(t) for t in outs)
    return _linear(ins, outs)


def _affine_grid_workspace(node, ins, outs, device_type) -> int:
    # The kernels build a base grid with one more coordinate than the output
    # from one linspace per spatial size, and an empty grid still builds its
    # linspaces: [2, 1, 0, 2**31] asked for 8 GB past the quota.
    out, spatial = outs[0], node.args[1][2:]
    k = len(spatial)
    n = math.prod(out.shape[:-1]) * (k + 1) + sum(s for s in spatial if s > 1)
    return n * out.element_size()


def _up(x: int, m: int) -> int:
    return -(-x // m) * m


def _sdpa_workspace(backward):
    """reflop.sdpa(_backward) (ADR-070, ADR-071) keeps everything it computes
    inside the node, where the decomposition had the (B, H, L, S) scores as
    node outputs, so V5 counts it here, for the kernel the worker will pick
    (natives.kernel: shapes, dtypes, is_causal, device and numerics, never
    the runtime scale)."""
    def ws(node, ins, outs, device_type) -> int:
        from . import natives

        ts = [t for t in ins if isinstance(t, torch.Tensor)]
        q, k, v = ts[-3], ts[-2], ts[-1]
        causal = ins[len(ts)] if len(ins) > len(ts) and isinstance(ins[len(ts)], bool) else True
        b, h, l_, e = q.shape
        s = k.shape[2]
        kind = natives.kernel(q, k, v, causal, device_type)
        if kind in ("flash", "efficient"):
            # Measured on an RTX 5070 over 85 shapes (ADR-071), at most 0.75
            # of this: the worker's contiguous copies of q, k, v and grad_out,
            # out before its contiguous copy, logsumexp per 128-row block, and
            # for the backward float32 dq/dk/dv accumulators, the kernel's
            # gradients before their copies, and the softmax row sums; plus
            # PyTorch's caching allocator rounding each of ~12 temporaries up
            # to 2 MiB.
            el = q.element_size()
            nq, nk, nv = (_numel(t) for t in (q, k, v))
            no = b * h * l_ * v.shape[-1]
            lse = b * h * _up(l_, 128) * 4
            w = (nq + nk + nv + no) * el + lse
            if backward:
                w += no * el + b * h * _up(l_, 128) * _up(e, 64) * 4 + (nk + nv) * 4 + (nq + nk + nv) * el + 2 * lse
            return int(w * 1.5) + (32 << 20)
        # The math path (and CPU flash, sized the same): scores, the causal
        # mask's add, _safe_softmax's result and masks (one bool), the
        # backward's dP and dS, a float32 copy of each input for
        # float16/bfloat16, and matmul's copies of the inputs; on CUDA also
        # the workspace cuBLAS takes for each of those matmuls (one at a time).
        ea = max(q.element_size(), 4)
        scores = b * h * l_ * s
        tensors = sum(_numel(t) for t in ts)
        return (scores * ((5 if backward else 4) * ea + 1) + l_ * s * (2 + ea)
                + tensors * ea * (3 if backward else 2) + sum(_numel(t) for t in outs) * ea
                + (gemm_workspace() if device_type == "cuda" else 0))
    ws.inner_gemm = True  # tuning_bytes: TunableOp tunes the GEMMs inside

    def floor(node, ins, outs, device_type) -> int:
        # Every math-path GEMM (q k^T, P v and the backward's four) holds a
        # tensor in the scores' shape; the fused kernels run no GEMM.
        from . import natives

        ts = [t for t in ins if isinstance(t, torch.Tensor)]
        q, k, v = ts[-3], ts[-2], ts[-1]
        causal = ins[len(ts)] if len(ins) > len(ts) and isinstance(ins[len(ts)], bool) else True
        if natives.kernel(q, k, v, causal, device_type) in ("flash", "efficient"):
            return 0
        return math.prod(q.shape[:-1]) * k.shape[-2] * q.element_size()
    ws.gemm_floor = floor
    return ws


GEMM_WORKSPACE = 32 << 20
# Ops whose CUDA kernels call cuBLAS (directly, or inside cuSOLVER's batched
# and triangular paths): PyTorch takes the cuBLAS workspace from the caching
# allocator for each such call and gives it back afterwards. reflopd starts
# workers with CUBLAS_WORKSPACE_CONFIG=:4096:8, which is GEMM_WORKSPACE.
# Measured for every seed of the parity corpus on an RTX 5070 (torch 2.15);
# cuBLASLt's paths (_addmm_activation, _scaled_mm) take its own workspace,
# 1 MiB unless the Guest sets it. The Guest may set either size under
# reflop run (ADR-168): each call is charged the larger of the two the
# session uses now (gemm_workspace). reflop's RNN natives and cdist count it
# in their WORKSPACE entries.
#
# While TunableOp tunes, a GEMM whose shape is not tuned yet allocates more
# (tuning_bytes; measured on an RTX 5070, torch 2.15): with a rotating
# buffer of R bytes, copies of its operands and result filling R, up to
# R + A + B + C; without one, a copy of the result C; with the numerical
# check on, about 7.5 more copies of C, whatever the number of candidates.
_gemm_workspace = GEMM_WORKSPACE
_tuning: tuple[int, bool] | None = None  # (rotating buffer bytes, numerical check) while TunableOp tunes
_version = 0
NUMERICAL_CHECK_COPIES = 8


def gemm_workspace() -> int:
    """The cuBLAS workspace V5 charges each cuBLAS call of this worker."""
    return _gemm_workspace


def tuning_bytes(operands: int, result: int, smallest: int = 0) -> int:
    """What tuning a GEMM with these operand and result bytes allocates
    besides its workspace, while TunableOp tunes (0 otherwise).

    With a rotating buffer TunableOp makes rotating / (A + B + C) + 1 copies
    of the operands and the result, each tensor allocated on its own and so
    rounded up to the caching allocator's 512 bytes: a tiny GEMM's copies
    take far more than the buffer (ADR-189).

    For the GEMMs inside an op (attention, RNNs, cdist) the sizes given are
    an upper bound, and smallest is a lower bound on A + B + C. The copies'
    bytes, (rotating / p + 1) * (p + 3 blocks), are convex in p, so the
    larger of the two ends bounds every GEMM in between."""
    if _tuning is None:
        return 0
    rotating, check = _tuning
    if rotating > 0 and operands + result == 0:
        extra = rotating  # no tensors: the buffer itself
    elif rotating > 0:
        param = operands + result
        # A and B rounded up each: at most their sum's rounding plus one block.
        per_copy = _up(operands, _ALLOC_ROUND) + _ALLOC_ROUND + _up(result, _ALLOC_ROUND)
        extra = (rotating // param + 1) * per_copy
        if 0 < smallest < param:
            extra = max(extra, (rotating // smallest + 1) * (smallest + 3 * _ALLOC_ROUND))
    else:
        extra = result
    return extra + (NUMERICAL_CHECK_COPIES * result if check else 0)


_ALLOC_ROUND = 512  # the CUDA caching allocator's smallest block


def charge_version() -> int:
    """Changes whenever the cuBLAS charge does (Program.charge_version)."""
    return _version


def set_gemm_charge(cublas: int, cublaslt: int, tuning: tuple[int, bool] | None = None) -> None:
    """The session changed its cuBLAS or cuBLASLt workspace size, or how
    TunableOp tunes (ADR-168). Programs analyzed for another charge are
    analyzed again before their next execute or registration."""
    global _gemm_workspace, _tuning, _version
    new = (max(cublas, cublaslt), tuning)
    if new != (_gemm_workspace, _tuning):
        _gemm_workspace, _tuning = new
        _version += 1

CUBLAS = frozenset({
    "aten.mm.default", "aten.bmm.default", "aten.addmm.default", "aten.addbmm.default", "aten.baddbmm.default",
    "aten.addmv.default", "aten.mv.default", "aten.dot.default", "aten.vdot.default",
    "aten._addmm_activation.default", "aten._scaled_mm.default", "aten._int_mm.default",
    "aten.affine_grid_generator.default", "aten.cholesky_solve.default", "aten.triangular_solve.default",
    "aten.linalg_solve_triangular.default", "aten.linalg_cholesky_ex.default", "aten.linalg_lu_factor_ex.default",
    "aten.linalg_lu_solve.default", "aten._linalg_solve_ex.default", "aten.linalg_inv_ex.default",
    "aten._linalg_det.default", "aten._linalg_slogdet.default", "aten.linalg_qr.default", "aten._linalg_svd.default",
    "aten._linalg_eigh.default", "aten.linalg_pinv.atol_rtol_tensor", "aten.linalg_matrix_exp.default",
})


def _smallest_gemm(node, ins, outs) -> int:
    """A lower bound on the operands and result, together, of the GEMMs a
    CUBLAS op runs, for tuning_bytes: 0 for the factorizations and solves,
    whose cuSOLVER and cuBLAS calls TunableOp does not tune. The op's own
    inputs can be more than a GEMM's: addmm's self is not an operand,
    addbmm multiplies one matrix of the batch at a time, and matrix_exp
    groups its batch by norm, down to one matrix."""
    name = node.op.name.split(".")[1]
    t = [x for x in ins if isinstance(x, torch.Tensor)]
    out = sum(_bytes(m) for m in outs)
    if name in ("mm", "bmm", "_int_mm", "_scaled_mm"):
        return _bytes(t[0]) + _bytes(t[1]) + out
    if name in ("addmm", "_addmm_activation", "baddbmm"):
        return _bytes(t[1]) + _bytes(t[2]) + out
    if name == "addbmm":
        return (_bytes(t[1]) + _bytes(t[2])) // max(t[1].shape[0], 1) + out
    if name == "affine_grid_generator":
        k = outs[0].shape[-1]
        return out // k * (k + 1) + _bytes(t[0]) + out  # the base grid, theta and the grid
    if name == "linalg_matrix_exp":
        return 3 * t[0].shape[-1] ** 2 * t[0].element_size()
    if name == "linalg_pinv":
        m, n = t[0].shape[-2:]
        return (min(m, n) * (m + n) + m * n) * math.prod(t[0].shape[:-2]) * t[0].element_size()
    return 0


def _mats(t):
    """(matrices, rows, columns, element size) of a (..., m, n) tensor."""
    return math.prod(t.shape[:-2]), t.shape[-2], t.shape[-1], t.element_size()


_Mi = 1 << 20


# GPUs whose QR workspaces were measured to fit _qr_words's smaller bound:
# H100 (sm_90), B200 (sm_100) and RTX 5070 (sm_120). T4, A100 and L4
# (sm_75, sm_80, sm_89) take the larger one, and so does any GPU not
# measured (GH#251).
_QR_COMPACT = frozenset({(9, 0), (10, 0), (12, 0)})


def _capability():
    """The worker's GPU's compute capability; None without CUDA (V5 run
    for a CUDA graph in a CPU-only test), which gets the larger bounds."""
    return torch.cuda.get_device_capability() if torch.cuda.is_available() else None


def _qr_words(m: int, n: int, cc) -> int:
    """cuSOLVER's geqrf/orgqr workspace in elements for an m x n matrix on a
    GPU of compute capability cc, as a bound, once per call whatever the
    batch. Measured, plus a quarter. Every GPU measured takes 48 Mi
    elements up to 256 rows, plus 8192 per column past 2048 columns (a
    1 x 262144 float32 matrix asks for 8 GiB). On the GPUs in _QR_COMPACT
    that is all up to 256 rows; above it they take 20 Mi plus about 2 m * n
    up to 1024 rows, then 20 Mi plus m * n, and 48 Mi again past 65536 rows.
    The others take the wide-matrix term at every row count, plus m * n:
    a 257 x 65536 float32 matrix took 2.1 GiB there, 160 MiB on an H100."""
    wide = 40 * _Mi + 10240 * max(n, 2048)
    if cc not in _QR_COMPACT:
        return wide + 5 * m * n // 4
    if m <= 256:
        return wide
    if m <= 1024:
        return 25 * _Mi + 3 * m * n
    return 25 * _Mi + 5 * m * n // 4 + (35 * _Mi if m > 65536 else 0)


def _svd_words(b: int, m: int, n: int, cc) -> int:
    """An SVD factors a rectangular matrix through its QR first, then runs
    on about five copies of the matrix; very tall or wide ones also take
    about 256 elements per row or column."""
    return _qr_words(max(m, n), min(m, n), cc) + 5 * b * m * n + 256 * max(m, n)


def _eigh_bytes(t) -> int:
    """cuSOLVER's eigh workspace (syevd one matrix at a time, syevj batched),
    per matrix: 64 Ki elements plus about 5 n^2 and 300 n measured, here
    80 Ki, 6 n^2 and 1024 n."""
    b, _m, n, el = _mats(t)
    return b * el * ((80 << 10) + 6 * n * n + 1024 * n)


def _linalg_workspace(kind):
    """What a CUDA linalg kernel allocates for the call besides its outputs
    and the cuBLAS workspace (CUBLAS): cuSOLVER's workspaces and the
    kernel's own temporaries, which V5 counted as nothing. Measured for
    float32 to complex128, unbatched sizes 1 to 262144 a side, batches of 2
    to 1024 and every mode, on an RTX 5070 (torch 2.15), and QR again on a
    T4, L4, A100, H100 and B200 (GH#251); each bound covers every
    measurement with a margin, and 1 MiB covers the small temporaries
    of the rest. The CPU kernels' LAPACK workspaces are host memory, which
    the RAM rail watches, and are not counted."""
    def ws(node, ins, outs, device_type) -> int:
        if device_type != "cuda":
            return 0
        ts = [t for t in ins if isinstance(t, torch.Tensor)]
        a = ts[0]
        b, m, n, el = _mats(a) if a.dim() >= 2 else (1, 1, 1, a.element_size())
        size = _bytes(a)
        cc = _capability()
        if kind == "qr":
            w = el * _qr_words(m, n, cc)
        elif kind == "svd":
            w = el * _svd_words(b, m, n, cc)
        elif kind == "pinv":
            hermitian = len(node.args) > 3 and node.args[3] is True
            w = _eigh_bytes(a) + 4 * size if hermitian else el * (_svd_words(b, m, n, cc) + 4 * b * m * n)
        elif kind == "eigh":
            w = _eigh_bytes(a)
        elif kind == "inv":
            w = 3 * size
        elif kind == "matrix_exp":
            w = 15 * size
        elif kind == "solve":   # _linalg_solve_ex, lu_solve and cholesky_solve copy their inputs
            w = sum(_bytes(t) for t in ts) * 5 // 4
        else:
            w = 0
        return w + (1 << 20)
    return ws


LINALG = {"aten.linalg_qr.default": "qr", "aten._linalg_svd.default": "svd",
          "aten.linalg_pinv.atol_rtol_tensor": "pinv", "aten._linalg_eigh.default": "eigh",
          "aten.linalg_inv_ex.default": "inv", "aten.linalg_matrix_exp.default": "matrix_exp",
          "aten._linalg_solve_ex.default": "solve", "aten.linalg_lu_solve.default": "solve",
          "aten.cholesky_solve.default": "solve", "aten.linalg_cholesky_ex.default": "small",
          "aten.linalg_lu_factor_ex.default": "small", "aten._linalg_det.default": "small",
          "aten._linalg_slogdet.default": "small", "aten.linalg_solve_triangular.default": "small",
          "aten.triangular_solve.default": "small"}


def rnn_dims(name, ins):
    """(backward, lstm, T, B, I, H, gate width, layers, bidir) of a
    reflop.lstm/gru node, a stack (reflop.lstm_stack/gru_stack: hx is (L, B,
    H)) or a bidirectional layer (reflop.lstm_bidir/gru_bidir: hx is (2, B,
    H), counted as two layers that both read the input)."""
    backward = name.endswith("_backward.default")
    lstm = name.startswith("reflop.lstm")
    bidir = "_bidir" in name
    off = (3 if lstm else 2) if backward else 0
    x, hx = ins[off], ins[off + 1]
    T, B, i = x.shape
    H = hx.shape[-1]
    L = hx.shape[0] if hx.dim() == 3 else 1
    return backward, lstm, T, B, i, H, (4 if lstm else 3) * H, L, bidir


def rnn_flops(name, ins) -> int:
    backward, _, T, B, i, H, G, L, bidir = rnn_dims(name, ins)
    # Per layer (or direction) the matmuls (input projection, h W_hhᵀ per
    # step; the backward's dh, dx, dW_ih, dW_hh) and ~10 elementwise ops per
    # gate element; stack layers after the first take H features.
    f = 0
    for k in range(L):
        mm = 2 * T * B * G * ((i if k == 0 or bidir else H) + H)
        f += (2 * mm + 12 * T * B * G) if backward else (mm + 10 * T * B * G)
    return f


def _rnn_workspace(node, ins, outs, device_type) -> int:
    """reflop.lstm/gru(_backward) (ADR-077) and their stacks (ADR-078): what
    natives.py's loop holds besides its outputs, for every layer at once (a
    captured stack runs its layers together). Forward: a chunk's input
    projection (counted as all T steps), each step's outputs until they are
    stacked, and in a stack the layer below's chunk and its dropout.
    Backward: the copy of grad_output, the gate gradients per chunk and
    joined (GRU: input and hidden gates), the input gradient per chunk, the
    h_{t-1} stack and the layer's input again with its dropout. Both: a
    contiguous copy of every argument that is not contiguous, one step's
    temporaries (the written-out cells make ~20 of (B, G)), and the caching
    allocator rounding a few large blocks up to 2 MiB, per layer. On a GPU
    also the 32 MiB workspace PyTorch's cuBLAS allocates for each GEMM call
    while it runs (torch 2.15; measured in test_rnn_sequence_cuda.py), once
    per layer of a stack, which may each run on a stream of its own.
    A bidirectional layer counts as two layers that both read the input,
    which a capture runs at the same time, and also holds each direction's
    slice of the output (and of its gradient) as a copy of its own, and,
    in the backward, both directions' input gradients before they are added."""
    backward, lstm, T, B, i, H, G, L, bidir = rnn_dims(node.op.name, ins)
    ts = [t for t in ins if isinstance(t, torch.Tensor)]
    el = ts[0].element_size()
    n = 0
    for k in range(L):
        width = i if k == 0 or bidir else H
        if backward:
            n += 3 * T * B * H + (2 if lstm else 4) * T * B * G + T * B * width
            if bidir:
                n += 2 * T * B * H + T * B * i
        else:
            n += T * B * G + T * B * (H + (G + H if lstm else 5 * H)) + (2 * T * B * H if k and not bidir else 0)
            if bidir:
                n += T * B * H
    copies = sum(_bytes(t) for t in ts if not t.is_contiguous())
    step = 24 * B * max(G, 5 * H) * L
    return (n + step) * el + copies + L * ((16 << 20) + (gemm_workspace() if device_type == "cuda" else 0))


def _cdist_sizes(x1, x2):
    """The broadcast batch, the row counts and the width of a cdist call,
    and the bytes of the contiguous copies ATen makes of x1 and x2 when one
    is not contiguous or its batch is broadcast."""
    bt = math.prod(torch.broadcast_shapes(x1.shape[:-2], x2.shape[:-2]))
    r1, r2, m = x1.shape[-2], x2.shape[-2], x1.shape[-1]
    copies = sum(bt * t.shape[-2] * m * t.element_size() for t in (x1, x2)
                 if not t.is_contiguous() or math.prod(t.shape[:-2]) != bt)
    return bt, r1, r2, m, copies


def _cdist_workspace(node, ins, outs, device_type) -> int:
    """aten._cdist_forward. For p = 2 on more than 25 rows (or
    compute_mode 1), ATen's _euclidean_dist pads each input with its squared
    norms and a column of ones and multiplies the two: x1 * -2 and padded x1
    at once, then padded x1 and padded x2 together, plus cuBLAS's workspace.
    Measured on an RTX 5070 (torch 2.15) to the MiB."""
    x1, x2, p = ins[0], ins[1], ins[2]
    mode = ins[3] if len(ins) > 3 and ins[3] is not None else 0
    bt, r1, r2, m, copies = _cdist_sizes(x1, x2)
    if not bt * r1 * r2 * m:
        return 0
    if p == 2 and (mode == 1 or (mode == 0 and (r1 > 25 or r2 > 25))):
        el = x1.element_size()
        copies += max(2 * bt * r1 * m, bt * (r1 + r2) * (m + 2)) * el
        copies += gemm_workspace() if device_type == "cuda" else 0
    return copies


def _cdist_backward_workspace(node, ins, outs, device_type) -> int:
    """aten._cdist_backward copies grad and cdist when they are not
    contiguous, and x1 and x2 as in the forward. The CUDA kernel also fills a
    (batch, r2, r1, m) buffer before it sums it: (1024, 1024, 65536) float32
    asked for 256 GiB from 512 MiB of inputs."""
    grad, x1, x2, p, cd = ins[:5]
    bt, r1, r2, m, copies = _cdist_sizes(x1, x2)
    copies += sum(_bytes(t) for t in (grad, cd) if not t.is_contiguous())
    if device_type == "cuda" and p != 0 and bt * r1 * r2 * m:
        copies += bt * r2 * r1 * m * x1.element_size()
    return copies


def _pdist_backward_workspace(node, ins, outs, device_type) -> int:
    """aten._pdist_backward: the CUDA kernel fills an (n - 1, n, m) buffer
    before it sums it."""
    x, p = ins[1], ins[2]
    n, m = x.shape[0], x.shape[1]
    if device_type != "cuda" or p == 0 or n < 2 or not m:
        return 0
    return (n - 1) * n * m * x.element_size()


def _fused_optim_workspace(node, ins, outs, device_type) -> int:
    """reflop.fused_*: the dense copy of the grads natives.py makes when they
    are strided or carry grad_scale. Input metas are always contiguous here,
    so it is counted always. Grads match params (natives._like_params), and
    the params are the first outputs."""
    return sum(_bytes(o) for o in outs[:len(node.args[0])])


def _histc_workspace(node, ins, outs, device_type) -> int:
    """execute._histc's float32 copy of a float16 or bfloat16 input and its
    float32 result; on the CPU, PyTorch's linspace of bins + 1 edges and one
    histogram per thread, summed at the end."""
    x, bins = ins[0], outs[0].numel()
    low = x.dtype in (torch.float16, torch.bfloat16)
    n = (x.numel() + bins) * 4 if low else 0
    if device_type == "cpu":
        n += (torch.get_num_threads() * bins + bins + 1) * (4 if low else x.element_size())
    return n


# The CPU grid_sampler_2d kernels (GridSamplerKernel.cpp) index the input
# with an integer as wide as the dtype, int16 for float16 and bfloat16, and
# PyTorch's scalar fallback for offsets past it covers float32 only. Under
# border and reflection padding they clip coordinates to dtype(size - 1)
# and skip the bounds mask; once size - 1 is not exact in the dtype it can
# round up to size. Either way the kernel reads past the input, and the
# backward adds past grad_input. A strided grid is gathered with the same
# integer, at most this many lanes wide (more than any Vectorized<Half>).
_GATHER_LANES = 64


def _rounds_up(n: int, dt: torch.dtype) -> bool:
    return float(torch.tensor(n, dtype=torch.float64).to(dt)) > n


def grid_sampler_dtype(inp, grid, padding_mode, device_type: str):
    """The dtype the worker runs CPU grid_sampler_2d and its backward in
    (execute.KERNELS), or None for the input's own: float32 for float16 and
    bfloat16, float64 for float32, when the kernel in the input's dtype
    could index past the input."""
    if device_type != "cpu" or not isinstance(inp, torch.Tensor) or inp.dim() != 4:
        return None
    h, w = inp.shape[2], inp.shape[3]

    def fits(dt):
        if dt == torch.float64:
            return True
        if padding_mode != 0 and (_rounds_up(h - 1, dt) or _rounds_up(w - 1, dt)):
            return False
        if dt == torch.float32:
            return True
        reach = max((h - 1) * inp.stride(2) + (w - 1) * inp.stride(3), h * w - 1,
                    grid.stride(2) * (_GATHER_LANES - 1))
        return reach <= 32767

    if inp.dtype not in (torch.float16, torch.bfloat16, torch.float32) or fits(inp.dtype):
        return None
    return torch.float32 if inp.dtype != torch.float32 and fits(torch.float32) else torch.float64


# The CUDA grid sampler kernels unnormalize a float32, float16 or bfloat16
# grid coordinate in float32 and take one equal to 2^31 as in range
# (safe_downgrade_to_int_range compares with INT_MAX - 1, which rounds to
# 2^31); under zeros padding nothing clips it first, and the corner index
# wraps around. Border and reflection padding clip the coordinate to the
# input, and float64 grids are compared in float64.
_GRID_TOP = 2**31 - 2**12        # no clamped coordinate unnormalizes past this
_GRID_CLAMPED = (torch.float32, torch.float16, torch.bfloat16)


def _unnormalize(g: float, size: int, align_corners: bool) -> float:
    return (g + 1) / 2 * (size - 1) if align_corners else ((g + 1) * size - 1) / 2


def _step(v: float, dt: torch.dtype, up: bool) -> float:
    """The next value of dtype dt above (or below) a finite v of dt. A bound
    is negative for an extent past about 2^31 (align_corners=False), where a
    step down takes a larger magnitude."""
    bits = {torch.float32: torch.int32, torch.float16: torch.int16, torch.bfloat16: torch.int16}[dt]
    if v == 0:
        tiny = float(torch.tensor([1], dtype=bits).view(dt))  # the smallest subnormal
        return tiny if up else -tiny
    away = (v > 0) == up  # a step away from zero adds one to the magnitude's bits
    return float((torch.tensor([v], dtype=dt).view(bits) + (1 if away else -1)).view(dt))


def grid_clamp(inp, grid, padding_mode, align_corners, device_type: str):
    """What execute._safe_grid clamps a CUDA grid to: None (nothing), one
    bound for every coordinate, or a list with one per coordinate (x, y[, z]).

    Each coordinate's bound unnormalizes to at least size - 1 + 8 + size /
    2^20: past the last pixel by more than bicubic's two taps and float32's
    rounding, so a clamped coordinate samples nothing, as it did before.
    One bound, the largest, serves every coordinate when it unnormalizes to
    at most _GRID_TOP along each (one clamp); otherwise, with one extent
    small and another very large, each coordinate gets its own."""
    if (device_type != "cuda" or not isinstance(inp, torch.Tensor) or not isinstance(grid, torch.Tensor)
            or padding_mode != 0 or grid.dtype not in _GRID_CLAMPED or inp.dim() not in (4, 5)):
        return None
    return _grid_clamp(tuple(reversed(inp.shape[2:])), grid.dtype, bool(align_corners))  # x is the last dim


@functools.lru_cache(maxsize=256)
def _grid_clamp(sizes: tuple, dtype: torch.dtype, align_corners: bool):
    bounds = grid_bounds(sizes, dtype, align_corners)
    one = max(bounds)
    if one == math.inf:
        return None if all(b == math.inf for b in bounds) else bounds
    if all(_unnormalize(one, n, align_corners) <= _GRID_TOP for n in sizes):
        return one
    return bounds


@functools.lru_cache(maxsize=256)
def grid_band(sizes: tuple, dtype: torch.dtype, align_corners: bool) -> list[tuple[float, float]]:
    """For bicubic: per coordinate (x first), the values (b, c] that
    execute._safe_grid moves to b. Past c a coordinate unnormalizes to
    about 2^32 or more, which the kernels already send outside (or, past
    float32's range, to infinity, whose bicubic weights are NaN in PyTorch),
    so it is left as it is. b is grid_bounds'; c is rounded down in the
    grid's dtype and at most its largest finite value."""
    out = []
    for n, b in zip(sizes, grid_bounds(sizes, dtype, align_corners)):
        if b == math.inf:
            out.append((b, b))
            continue
        g = 2 * 2.0**32 / (n - 1) - 1 if align_corners else (2 * 2.0**32 + 1) / n - 1
        c = min(float(torch.tensor(g, dtype=dtype)), torch.finfo(dtype).max)
        if c > g:
            c = _step(c, dtype, up=False)
        out.append((b, max(b, c)))
    return out


@functools.lru_cache(maxsize=256)
def grid_band_one(sizes: tuple, dtype: torch.dtype, align_corners: bool):
    """One (b, c) for every coordinate, or None: the largest b and the
    smallest c, when c still unnormalizes past 2^31 along every coordinate,
    which holds for inputs about as wide as they are high."""
    band = grid_band(sizes, dtype, align_corners)
    if any(b == math.inf for b, _ in band):
        return None
    b, c = max(x for x, _ in band), min(y for _, y in band)
    if c < b or any(_unnormalize(b, n, align_corners) > _GRID_TOP for n in sizes):
        return None
    if any(_unnormalize(c, n, align_corners) <= 2**31 + 2**12 for n in sizes) and c < torch.finfo(dtype).max:
        return None
    return b, c


def grid_bounds(sizes, dtype: torch.dtype, align_corners: bool) -> list[float]:
    """The largest value of each grid coordinate (x first) that a CUDA kernel
    may see for an input of these spatial sizes. It is rounded up in the
    grid's dtype, then stepped down only if it would unnormalize past
    _GRID_TOP, which only an extent within 2^12 of 2^31 can need."""
    out = []
    for n in sizes:
        if align_corners and n <= 1:
            out.append(math.inf)  # every coordinate unnormalizes to 0
            continue
        u = min(n - 1 + 8 + n / 2**20, _GRID_TOP - 2**12)
        g = 2 * u / (n - 1) - 1 if align_corners else (2 * u + 1) / n - 1
        b = float(torch.tensor(g, dtype=dtype))
        if b < g:
            b = _step(b, dtype, up=True)
        # One rounding is at most an ulp off, so a few steps suffice; -1
        # unnormalizes to 0 or -0.5, which is always safe.
        for _ in range(64):
            if _unnormalize(b, n, align_corners) <= _GRID_TOP:
                break
            b = _step(b, dtype, up=False)
        else:
            b = -1.0
        out.append(b)
    return out


def _grid_sampler_workspace(node, ins, outs, device_type) -> int:
    """execute._grid_sampler_2d's copies, in grid_sampler_dtype, of every
    tensor argument and every result; on CUDA, the clamped grid
    (execute._safe_grid)."""
    back = node.op.name.endswith("_backward.default")
    inp, grid, mode, padding, align = ins[1:6] if back else ins[0:5]
    n = 0
    if grid_clamp(inp, grid, padding, align, device_type) is not None:
        # The clamped grid; under bicubic also the clamp's result and the
        # band's condition alive with it (execute._safe_grid).
        n = grid.numel() * (2 * grid.element_size() + 2 if mode == 2 else grid.element_size())
    dt = grid_sampler_dtype(inp, grid, padding, device_type)
    if dt is None:
        return n
    return n + dt.itemsize * sum(t.numel() for t in (*ins, *outs) if isinstance(t, torch.Tensor))


def _bincount_workspace(node, ins, outs, device_type) -> int:
    """natives.bincount_static: int64 copies of the values and float64
    copies of weights in another dtype."""
    t, w = ins[0], ins[1]
    n = 0 if t.dtype == torch.int64 else t.numel() * 8
    if isinstance(w, torch.Tensor) and w.dtype not in (torch.float32, torch.float64):
        n += w.numel() * 8
    return n


# Bytes a kernel allocates for the call's duration besides its outputs,
# where they are not bounded by the outputs' size.
_rnn_workspace.inner_gemm = True
_cdist_workspace.inner_gemm = True


def _rnn_gemm_floor(node, ins, outs, device_type) -> int:
    # Each GEMM of the loop holds a weight-shaped tensor (G x I or G x H: a
    # weight, its gradient, or the gates against a layer's input) and a
    # gate-shaped one of at least one step (B x G).
    _b, _l, _t, B, i, H, G, _n, _d = rnn_dims(node.op.name, ins)
    el = next(t for t in ins if isinstance(t, torch.Tensor)).element_size()
    return G * (min(i, H) + B) * el


def _cdist_gemm_floor(node, ins, outs, device_type) -> int:
    # The one GEMM: the padded inputs and the distances' squares (0 when the
    # call takes no GEMM: then only the op's own sizes bound it).
    x1, x2, p = ins[0], ins[1], ins[2]
    mode = ins[3] if len(ins) > 3 and ins[3] is not None else 0
    bt, r1, r2, m, _ = _cdist_sizes(x1, x2)
    if p == 2 and (mode == 1 or (mode == 0 and (r1 > 25 or r2 > 25))):
        return bt * (r1 * (m + 2) + r2 * (m + 2) + r1 * r2) * x1.element_size()
    return 0


_rnn_workspace.gemm_floor = _rnn_gemm_floor
_cdist_workspace.gemm_floor = _cdist_gemm_floor
# Kernel temporaries measured on an RTX 5070 (torch 2.15, CUDA 13.2) at 4M
# and 16M elements for every dtype class (G13, ADR-189). Each rule is the
# largest bytes per element measured, rounded up, plus _SLACK for the
# allocator's rounding and cub's scratch. The CPU kernels take less; they are
# charged the same.
_SLACK = 1 << 20


def _tensors(ins):
    return [t for t in ins if isinstance(t, torch.Tensor)]


def _bcast(*ts) -> int:
    return math.prod(torch.broadcast_shapes(*(t.shape for t in ts))) if ts else 0


def _index_put_workspace(node, ins, outs, device_type) -> int:
    # The indices broadcast to the size the kernel walks (an (N,1) and a
    # (1,N) index walk N*N). Without accumulate, each index not already an
    # int64 tensor of that size is expanded to one (8 bytes an element);
    # with accumulate the kernel also linearizes, sorts and permutes them
    # and expands the values: up to 48 bytes an element, measured.
    t = _tensors(ins)
    if len(t) < 3:
        return 0
    self_, idx, values = t[0], t[1:-1], t[-1]
    try:
        n = _bcast(*idx)
    except RuntimeError:  # masks (one index per true element), refused later
        n = max(i.numel() for i in idx)
    if node.args[3] is True:
        # Each indexed position takes a slice of the dims no index covers
        # (a None leaves its dim; a mask covers as many as it has); the
        # values are expanded to all of them.
        indexed, pos, it = set(), 0, iter(idx)
        for a in node.args[1] if isinstance(node.args[1], list) else ():
            if isinstance(a, Ref):
                t = next(it, None)
                d = t.dim() if t is not None and t.dtype in (torch.bool, torch.uint8) else 1
                indexed.update(range(pos, pos + d))
                pos += d
            else:
                pos += 1
        rest = math.prod(n_ for k, n_ in enumerate(self_.shape) if k not in indexed)
        return 52 * n + n * rest * values.element_size() + _SLACK
    return sum(8 * n for i in idx if i.numel() != n or i.dtype != torch.int64)


def _loss_workspace(per_elem_copies):
    # With a reduction, the elementwise loss is a temporary in the broadcast
    # shape of input and target, in the result dtype: mse and smooth_l1 keep
    # two, huber one. Without one, it is the output.
    def ws(node, ins, outs, device_type) -> int:
        t = _tensors(ins)
        if len(t) < 2 or node.args[2] == 0:
            return 0
        return per_elem_copies * _bcast(t[0], t[1]) * torch.promote_types(t[0].dtype, t[1].dtype).itemsize
    return ws


def _per_elem(base, per_item=0, arg=0):
    # base + per_item * element size bytes for every element of the arg-th
    # tensor argument.
    def ws(node, ins, outs, device_type) -> int:
        t = _tensors(ins)
        if len(t) <= arg:
            return 0
        x = t[arg]
        return (base + per_item * x.element_size()) * x.numel() + _SLACK
    return ws


def _mode_workspace(node, ins, outs, device_type) -> int:
    # Along a dim of a 2-D or larger input each slice is sorted in place
    # (about one element size an element); a 1-D input is sorted whole.
    t = _tensors(ins)
    if not t:
        return 0
    x = t[0]
    if x.dim() > 1 and x.numel() > 0 and x.shape[node.args[1] % x.dim()] < x.numel():
        return (8 + x.element_size()) * x.numel() + _SLACK
    return (17 + 2 * x.element_size()) * x.numel() + _SLACK


def _randperm_workspace(node, ins, outs, device_type) -> int:
    o = outs[0] if outs else None
    return (25 + 2 * o.element_size()) * o.numel() + _SLACK if isinstance(o, torch.Tensor) else 0


def _cumsum_workspace(node, ins, outs, device_type) -> int:
    # An integer input narrower than int64 is first cast to int64.
    t = _tensors(ins)
    if t and t[0].dtype in (torch.bool, torch.int8, torch.uint8, torch.int16, torch.int32):
        return 8 * t[0].numel() + _SLACK
    return 0


def _scatter_reduce_workspace(node, ins, outs, device_type) -> int:
    # "mean" keeps a count per source element.
    t = _tensors(ins)
    if len(t) < 3 or node.args[4] != "mean":
        return 0
    return max(4, t[2].element_size()) * t[2].numel() + _SLACK


def _smooth(n: int) -> bool:
    for p in (2, 3, 5, 7):
        while n > 1 and n % p == 0:
            n //= p
    return n == 1


def _fft_workspace(real_input, c2r=False):
    # cuFFT's plan workspace is about the input; an odd length takes 4 times
    # it for a real input, and a length with a prime factor over 7 (a
    # Bluestein transform) 10 times a real input or 4 times a complex one.
    def ws(node, ins, outs, device_type) -> int:
        t = _tensors(ins)
        if not t:
            return 0
        x = t[0]
        dims = [d % max(x.dim(), 1) for d in node.args[1]] if isinstance(node.args[1], list) else []
        sizes = [x.shape[d] for d in dims] or [x.numel()]
        if c2r and sizes and isinstance(node.args[3], int):
            # The last dim's transform has the real output's length, not the
            # half spectrum's: measured as a real one, 11 input sizes for a
            # prime length, 5 for an odd smooth one.
            sizes[-1] = node.args[3]
        if not all(_smooth(n) for n in sizes):
            factor = 11 if real_input else 5
        elif real_input and any(n % 2 for n in sizes):
            factor = 5
        else:
            factor = 2
        return factor * _bytes(x) + _SLACK
    return ws


def _aa_weights(n: int, m: int, align: bool, given: bool) -> int:
    """Weights the antialiased (linear) filter has for m outputs of n inputs:
    2 ceil(scale) + 1 for each, where scale is n / m, or (n - 1) / (m - 1) with
    align_corners, or at most 1 + n / m when given (prechecks._scales)."""
    m = max(m, 1)
    if align:
        scale = (n - 1) / (m - 1) if m > 1 else 0
    else:
        scale = n / m + given
    return m * (2 * math.ceil(max(scale, 1) * (1 + 2**-22)) + 1)  # the kernel divides in float32


def _resize_workspace(node, ins, outs, device_type) -> int:
    # The CPU kernels build tables of the input positions and weights of
    # every output index along each axis, whatever the batch: a batch of 0
    # resized to a width of 2**31 has an empty output and 50 GB of tables.
    # The CUDA kernels compute them as they go.
    if device_type == "cuda":
        return 0
    name, x = node.op.name, ins[0]
    aa, size = "_aa" in name, x.element_size()
    src, dst, given = _resize_sizes(node, ins, outs)
    align = any(a is True for a in node.args)
    if "_backward" in name and aa:
        # One filter for each axis in every thread; threads split the images.
        threads = min(torch.get_num_threads(), max(x.shape[0] * x.shape[1], 1))
        return threads * size * sum(_aa_weights(n, m, align, given) // max(m, 1) for n, m in zip(src, dst)) + _SLACK
    if "_backward" in name:
        # A float32 copy of what a half-precision backward accumulates.
        return 4 * _numel(outs[0]) + _SLACK if x.dtype in (torch.float16, torch.bfloat16) else _SLACK
    # Axis at a time, with the image between the two passes in memory:
    # input height x output width, which can exceed both by any factor.
    passes = aa or (x.dtype == torch.uint8 and "2d" in name and "nearest" not in name)
    if not passes:
        points = 1 if "nearest" in name else 4 if "bicubic" in name else 2
        return points * (8 + max(size, 4)) * sum(dst) + _SLACK
    # An axis that keeps its size takes no pass. A scale in the call may ask
    # for one all the same.
    given = given or (name.endswith(".vec") and len(node.args) > 3 and node.args[3] is not None)
    axes = [(n, m) for n, m in zip(src, dst) if n != m or given]
    # Five int64 tables, and a filter: 2 ceil(r) + 1 weights with r = 1
    # (linear) or 2 (cubic), more when antialiased.
    weights = sum(_aa_weights(n, m, align, given) if aa else (5 if "bicubic" in name else 3) * m for n, m in axes)
    tables = 40 * sum(m for _, m in axes)
    n, c = x.shape[:2]
    if x.dtype == torch.uint8:
        # Weights in float64 and in int16. The kernels for AVX2 and for ARM
        # unpack the pixels to four channels, the one for an older x86 CPU
        # works on the channels there are.
        packed = torch.backends.cpu.get_cpu_capability() != "DEFAULT" or platform.machine() not in ("x86_64", "AMD64")
        between = n * (max(c, 4) if packed else c) * (math.prod(src) + src[0] * dst[1] + math.prod(dst))
        return 10 * weights + tables + between + _SLACK
    between = n * c * src[0] * dst[1] * size if len(axes) > 1 else 0
    return size * weights + tables + between + _SLACK


_RESIZE = tuple(f"aten.{base}{k}{end}" for base, dims in
                (("upsample_nearest", "123"), ("_upsample_nearest_exact", "123"), ("upsample_linear", "1"),
                 ("upsample_bilinear", "2"), ("upsample_bicubic", "2"), ("upsample_trilinear", "3"))
                for k in (d + "d" for d in dims) for end in (".vec", ".default", "_backward.default")) + tuple(
                    f"aten._upsample_bilinear2d_aa{end}" for end in (".vec", ".default", "_backward.default"))

KERNEL_TEMPORARIES = {
    **{name: _resize_workspace for name in _RESIZE},
    "aten.index_put.default": _index_put_workspace, "aten._unsafe_index_put.default": _index_put_workspace,
    "aten.mse_loss.default": _loss_workspace(2), "aten.smooth_l1_loss.default": _loss_workspace(2),
    "aten.huber_loss.default": _loss_workspace(1),
    "aten.median.default": _per_elem(25, 2), "aten.nanmedian.default": _per_elem(25, 2),
    "aten.mode.default": _mode_workspace,
    "aten.sort.default": _per_elem(17, 1), "aten.sort.stable": _per_elem(17, 1),
    "aten.randperm.default": _randperm_workspace,
    "reflop.nonzero_count.default": _per_elem(9), "reflop.mask_count.default": _per_elem(9),
    "reflop.randperm_seeded.default": _randperm_workspace,
    "aten.cumsum.default": _cumsum_workspace,
    "aten.masked_scatter.default": _per_elem(9, 0, 1),
    "aten.multinomial.default": _per_elem(4, 1),
    "aten.embedding_renorm.default": _per_elem(49, 0, 1),
    "aten.embedding_dense_backward.default": _per_elem(41, 0, 1),
    "aten.scatter_reduce.two": _scatter_reduce_workspace,
    "aten._fft_r2c.default": _fft_workspace(True), "aten._fft_c2c.default": _fft_workspace(False),
    "aten._fft_c2r.default": _fft_workspace(True, c2r=True),
}

def _conv_blocked(kernel, dilation, a, b, groups, half) -> bool:
    """Whether oneDNN has a kernel for this convolution that works on blocks
    of channels, on the CPU this runs on. a and b are the weight's channels
    in one group. Otherwise it unfolds the input for a GEMM."""
    cpu = torch.backends.cpu.get_cpu_capability()
    block = 16 if cpu.startswith("AVX512") else 8 if cpu == "AVX2" else 0
    if not block:
        return False
    if groups > 1 and a == b == 1:
        return max(kernel) <= 7 and max(dilation) == 1 and not half
    if groups > 1 and (a % block or b % block):
        return False
    if block == 8:
        return max(kernel) <= 7 and max(dilation) == 1
    return max(kernel) <= 11 and (max(dilation) == 1 or max(kernel) <= 3)


def _conv_workspace(backward):
    """What the CPU kernels of a convolution hold beyond its outputs, by the
    backend PyTorch picks (measured with torch 2.15, ADR-206).

    oneDNN (float32, and bfloat16 and float16 where the CPU has them)
    reorders input, weight and output into layouts that round channels up to
    a block of 16, and a gradient can hold a second copy. The other kernels
    unfold the input: every output position (every input position,
    transposed) gets a copy of its whole window, 49 times the input for a
    7x7 kernel. Some of oneDNN's do the same, a sample per thread."""
    def ws(node, ins, outs, device_type) -> int:
        if device_type != "cpu":
            return 0
        i = 3 if backward else 2  # the arguments after the tensors, bias left out
        x, w = ins[i - 2], ins[i - 1]
        y = ins[0] if backward else outs[0]
        stride, padding, dilation, transposed, output_padding, groups = node.args[i + 1:i + 7]
        n, el = w.dim() - 2, x.element_size()
        stride, padding, dilation, output_padding = (
            list(a) * n if len(a) == 1 else list(a) for a in (stride, padding, dilation, output_padding))
        # One element expanded to the shapes. A 1-D convolution is asked for as
        # the 2-D one it becomes: PyTorch would copy its input whole here,
        # before V5 has compared anything with the quota.
        one, flat = torch.empty(1, dtype=x.dtype), [1] * (n == 1)
        name = torch._C._select_conv_backend(
            one.expand([*x.shape[:2], *flat, *x.shape[2:]]), one.expand([*w.shape[:2], *flat, *w.shape[2:]]), None,
            flat + stride, [0] * len(flat) + padding, flat + dilation, transposed, [0] * len(flat) + output_padding,
            groups, None).name
        kernel = list(w.shape[2:])
        batch, threads, at = x.shape[0], torch.get_num_threads(), x if transposed else y
        # One sample's windows, of the channels of one group.
        sample = w.shape[1] * math.prod(kernel) * math.prod(at.shape[2:]) * el
        # The GEMMs that write into windows sum float16 and bfloat16 in
        # float32.
        half = 2 if el == 2 else 0
        copies = 0
        if _smf(x) != torch.contiguous_format or _smf(w) != torch.contiguous_format:
            # One channels-last argument makes the kernels copy the others
            # too; V5 counts those that are not contiguous itself.
            copies = sum(_bytes(t) for t in (x, w, y) if t.is_contiguous())
        if name.startswith("Slow"):
            many = min(batch, threads)
            if name == "Slow3d":  # takes all groups at once
                sample *= groups
            if backward and not any(node.args[10][:2]):
                held = 0  # the bias alone: a sum over the gradient
            elif "Dilated" in name:
                held = sample * (1 + half)
            elif transposed:
                # One set of windows for each gradient, or for the output.
                held = sample * sum(node.args[10][:2]) if backward else sample * (batch + half * many)
            elif backward:
                # Beside the unfolded batch, each thread's buffers for the
                # input's gradient: freed by then, but in a process that has
                # run for a while malloc can keep them.
                held = sample * (batch + many * (1 + half))
                if name == "Slow3d" and all(node.args[10][:2]):
                    held += sample * batch  # a second set, for the other gradient
            else:
                held = sample * batch
            if groups > 1 and name != "Slow3d":
                # Each group runs alone on copies of its slices; the results
                # are then joined. malloc can keep one group's windows and
                # not fit the next group's into them.
                held += held + _bytes(x) + _bytes(w) + _bytes(y) + sum(_bytes(t) for t in outs)
            if backward and node.args[10][2] and "Dilated" not in name:
                # The bias's gradient sums y, in float32 for a half type,
                # while the windows are still held.
                held += half * _bytes(y) // (1 if name == "Slow3d" else groups)
            return held + copies

        def blocked(t):
            return _up(t.shape[1], 16) * t.shape[0] * math.prod(t.shape[2:]) * el

        src, dst = (blocked(y), blocked(x)) if transposed else (blocked(x), blocked(y))
        a, b = w.shape[0] // groups, w.shape[1]
        wc = (_up(groups, 16) if a == b == 1 else groups * _up(a, 16) * _up(b, 16)) * math.prod(kernel) * el
        if backward:
            # Another copy of src when the input's and the weight's gradient
            # are both asked for: malloc can keep the first one's.
            held = (2 + bool(half) + all(node.args[10][:2])) * src + dst + 2 * wc
        else:
            # A CPU with float16 kernels held up to 0.7 of a second dst (CI).
            held = (2 if transposed else 1) * src + (2 if half else 1) * dst + wc
        if (backward or transposed or half or groups > 1) and not _conv_blocked(kernel, dilation, a, b, groups, half):
            # A half-precision gradient unfolds all groups at once. oneDNN
            # gives this up for a kernel without buffers past 32 times the
            # tensors for each thread.
            if half and backward:
                windows = min(batch, threads) * groups
            else:
                windows = min(batch * groups, threads)
            held += min(windows * sample * (1 + half), 32 * threads * (_bytes(x) + _bytes(w) + _bytes(y)))
        return held + copies
    return ws


WORKSPACE = {**KERNEL_TEMPORARIES,
             "aten.convolution.default": _conv_workspace(False),
             "aten.convolution_backward.default": _conv_workspace(True),
             "aten.affine_grid_generator.default": _affine_grid_workspace,
             "aten.histc.default": _histc_workspace, "reflop.bincount_static.default": _bincount_workspace,
             "aten.grid_sampler_2d.default": _grid_sampler_workspace,
             "aten.grid_sampler_2d_backward.default": _grid_sampler_workspace,
             "aten.grid_sampler_3d.default": _grid_sampler_workspace,
             "aten.grid_sampler_3d_backward.default": _grid_sampler_workspace,
             **{f"reflop.fused_{o}.{ov}": _fused_optim_workspace for o in ("adam", "adamw", "sgd", "adagrad")
                for ov in ("default", "tensor_lr")},
             "reflop.sdpa.default": _sdpa_workspace(False),
             "reflop.sdpa_backward.default": _sdpa_workspace(True),
             "reflop.lstm.default": _rnn_workspace, "reflop.lstm_backward.default": _rnn_workspace,
             "reflop.gru.default": _rnn_workspace, "reflop.gru_backward.default": _rnn_workspace,
             "reflop.lstm_stack.default": _rnn_workspace, "reflop.lstm_stack_backward.default": _rnn_workspace,
             "reflop.gru_stack.default": _rnn_workspace, "reflop.gru_stack_backward.default": _rnn_workspace,
             "reflop.lstm_bidir.default": _rnn_workspace, "reflop.lstm_bidir_backward.default": _rnn_workspace,
             "reflop.gru_bidir.default": _rnn_workspace, "reflop.gru_bidir_backward.default": _rnn_workspace,
             "aten._cdist_forward.default": _cdist_workspace,
             "aten._cdist_backward.default": _cdist_backward_workspace,
             "aten._pdist_backward.default": _pdist_backward_workspace,
             **{name: _linalg_workspace(kind) for name, kind in LINALG.items()}}
# Ops whose WORKSPACE entry already counts the copies they make of their inputs.
COPIES_IN_WORKSPACE = frozenset(WORKSPACE) - set(KERNEL_TEMPORARIES) - {"aten.affine_grid_generator.default", "aten._pdist_backward.default",
                                              "aten.convolution.default", "aten.convolution_backward.default",
                                              "aten.histc.default", "reflop.bincount_static.default",
                                              "aten.grid_sampler_2d.default",
                                              "aten.grid_sampler_2d_backward.default",
                                              "aten.grid_sampler_3d.default",
                                              "aten.grid_sampler_3d_backward.default"} - set(LINALG)


def input_copy_bytes(ins) -> int:
    """A contiguous copy of every non-contiguous tensor argument, alive while
    the kernel runs. Many kernels make one (mm, addmm, bmm, convolution,
    cdist, ...), and an expanded input's copy has its full virtual size: a
    1-element tensor expanded to [1024, 262144] became a 1 GiB copy inside
    mm that nothing counted. Counted for every op that is not a view; most
    non-contiguous arguments are small, so the estimate barely moves."""
    return sum(_bytes(t) for t in ins if isinstance(t, torch.Tensor) and not t.is_contiguous())


_BUILD_LAYOUTS = frozenset({torch.ops.aten._fft_r2c.default, torch.ops.aten._fft_c2r.default, torch.ops.aten._fft_c2c.default})


def held_copy_bytes(node, metas) -> int:
    """The contiguous copies execute.CONTIGUOUS makes of a node's arguments
    before the kernel: unlike a kernel's own copies, they stay held until
    the node's outputs are relaid out."""
    from .execute import CONTIGUOUS

    names = CONTIGUOUS.get(node.op.name, ())
    n = 0
    for spec, a in zip(node.op.args, node.args):
        if spec.name in names and isinstance(a, Ref):
            m = metas.get(a)
            if isinstance(m, torch.Tensor) and not m.is_contiguous():
                n += _bytes(m)
    return n


def _row_major(t) -> bool:
    """Whether t has the strides of a new contiguous tensor. is_contiguous
    ignores those of size-1 dims, which TensorIterator reads: [5, 1, 1]
    transposed to [1, 1, 5] has strides 1, 1, 1, and a [4, 5] tensor times
    it comes out column by column."""
    n = 1
    for size, stride in zip(reversed(t.shape), reversed(t.stride())):
        if stride != n:
            return False
        n *= max(size, 1)
    return True


def relayouts(node, metas) -> bool:
    """Whether the executor may copy this node's outputs into the layouts V4
    inferred (GH#123, ADR-088): a node that returns new tensors and reads a
    tensor that is not contiguous, or has other strides than a new one. Kernels follow their inputs' layouts
    (channels_last convolutions, pads, pixel_shuffle, ...) where the meta
    kernels often do not; with contiguous inputs they agree (outmeta.py
    covers the exceptions), and a mismatch there is an error. The FFT
    kernels' layouts depend on the build (MKL or pocketfft on the CPU), so
    they always may."""
    fn = node.op.fn
    if not isinstance(fn, torch._ops.OpOverload) or any(r.alias_info is not None for r in fn._schema.returns):
        return False
    if fn in _BUILD_LAYOUTS:
        return True
    for a in node.args:
        for r in (a if isinstance(a, list) else (a,)):
            if isinstance(r, Ref):
                m = metas.get(r)
                if isinstance(m, torch.Tensor) and not _row_major(m):
                    return True
    return False


def analyze(prog: Program, input_bytes: int = 0) -> None:
    """Fill prog.flops and prog.peak_bytes, for the cuBLAS charge of the
    worker now (prog.charge_version)."""
    metas = prog.metas
    device_type = "cuda" if prog.device.kind == gpb.DEVICE_CUDA else "cpu"
    prog.charge_version = charge_version()
    gemm = gemm_workspace()
    flops = 0
    # Batch norm running statistics may be copied together at the first
    # batch norm node of a run (writes.precopied, GH#209): charged from the
    # start, and not again at their node.
    from . import writes

    pre = writes.precopied(prog)
    live = input_bytes + sum(_bytes(metas[Ref(-1, i)]) for ins in pre.values() for i in ins)
    peak = live
    # Bytes for every node output; views alias their input, and keep it
    # alive as long as they live.
    out_bytes: dict = {}
    last_use = alias_last_use(prog)
    # Attention state a forward node keeps for its backward (rewrites.py,
    # ADR-122): alive from the forward to the end of the backward.
    held = prog.rewrites.held if prog.rewrites is not None else {}
    releasing: dict[int, int] = {}
    expiring: dict[int, list] = {}
    for r, last in last_use.items():
        expiring.setdefault(last, []).append(r)
    for node in prog.nodes:
        ins = []
        for a in node.args:
            if isinstance(a, Ref):
                ins.append(metas.get(a))
            elif isinstance(a, list):
                ins.extend(metas.get(x) for x in a if isinstance(x, Ref))
            else:
                ins.append(a)
        outs = [metas[Ref(node.index, k)] for k in range(node.outputs)]
        flops += node_flops(node, ins, outs)
        is_view = views(node, metas)
        for k, m in enumerate(outs):
            b = 0 if is_view else _bytes(m)
            out_bytes[Ref(node.index, k)] = b
            live += b
        # Copies of the tensors the kernel writes (writes.py) live until the
        # execute commits.
        live += written_bytes(node, metas, pre.get(node.index, ()))
        w = WORKSPACE.get(node.op.name)
        ws = w(node, ins, outs, device_type) if w else 0
        temps = ws  # the op's own temporaries, before the copies counted below
        # A copying view's copy is its output, counted above.
        if not getattr(node.op.fn, "is_view", False) and node.op.name not in COPIES_IN_WORKSPACE:
            ws += input_copy_bytes(ins)
        cublas = node.op.name in CUBLAS
        if device_type == "cuda" and (cublas or getattr(w, "inner_gemm", False)):
            # A GEMM's operands and result are among the op's inputs, outputs
            # and temporaries (affine_grid's base grid, cdist's padded copies
            # and its output, an RNN backward's weight gradients): charge as
            # if all of them were one GEMM's.
            # Inside such an op the sizes above bound its GEMMs from above;
            # _smallest_gemm, or the op's gemm_floor (what every one of its
            # GEMMs holds), from below.
            floor = getattr(w, "gemm_floor", None)
            if cublas:
                smallest = _smallest_gemm(node, ins, outs) if _tuning is not None else 0
            else:
                smallest = floor(node, ins, outs, device_type) if floor else 0
            ws += (gemm if cublas else 0) + tuning_bytes(
                temps + sum(_bytes(t) for t in ins if isinstance(t, torch.Tensor)),
                temps + sum(_bytes(m) for m in outs), smallest)
        if relayouts(node, metas):
            # The executor's copies of outputs laid out other than V4 says,
            # made after the kernel has freed its workspace but while the
            # contiguous copies of its inputs (execute.CONTIGUOUS) are still
            # held: a CPU flash attention forward given a permuted query has
            # both (ADR-179).
            ws = max(ws, held_copy_bytes(node, metas) + sum(_bytes(m) for m in outs))
        peak = max(peak, live + ws)
        if node.index in held:
            end, b = held[node.index]
            live += b
            releasing[end] = releasing.get(end, 0) + b
            peak = max(peak, live)
        live -= releasing.pop(node.index, 0)
        for r in expiring.get(node.index, []):
            if r.node >= 0:
                live -= out_bytes.get(r, 0)
        # Outputs nobody reads are dropped right away.
        for k in range(node.outputs):
            r = Ref(node.index, k)
            if r not in last_use:
                live -= out_bytes[r]
    # A graph output that is a non-contiguous view (x.t(), x.expand(...)) is
    # copied whole when it is returned (.contiguous() before the host copy)
    # or later fetched; until then it costs nothing. Count that copy at the
    # end of the graph, when every output is alive (GH#4: a 0-d tensor
    # expanded to [2**31, 2] took 17 GB past every rail).
    prog.view_output_bytes = view_output_bytes(prog, out_bytes)
    prog.flops = flops
    prog.peak_bytes = max(peak, live + prog.view_output_bytes)


def written_bytes(node, metas, precopied: tuple = ()) -> int:
    """Bytes of the copies writes.copy_written makes for this node: every
    tensor argument the kernel may write, unless a literal false gates it,
    but for the graph inputs in precopied (charged from the start)."""
    from . import writes

    w = writes.written(node.op.id)
    if w is None:
        return 0
    targets, gate = w
    if gate is not None and node.args[gate] is False:
        return 0
    seen, n = set(), 0
    for i in targets:
        a = node.args[i]
        for b in (a if isinstance(a, list) else [a]):
            if isinstance(b, Ref) and b not in seen and not (b.node < 0 and b.index in precopied):
                seen.add(b)
                n += _bytes(metas[b])
    return n


def views(node, metas) -> bool:
    """Whether node's outputs share an input's memory. reshape, flatten and
    contiguous are views by schema but copy an input they cannot view (a
    transpose): their meta output then has a storage of its own, and the
    kernel allocates it."""
    if not getattr(node.op.fn, "is_view", False):
        return False
    bases = {metas[b].untyped_storage()._cdata for a in node.args for b in (a if isinstance(a, list) else [a])
             if isinstance(b, Ref) and isinstance(metas.get(b), torch.Tensor)}
    return all(metas[Ref(node.index, k)].untyped_storage()._cdata in bases for k in range(node.outputs))


def alias_last_use(prog: Program) -> dict:
    """prog.last_use with each view's base kept until the view's own last
    use: the view shares the base's memory (GH#4). Walk backwards so chains
    of views extend their first base."""
    last = dict(prog.last_use)
    for node in reversed(prog.nodes):
        if not views(node, prog.metas):
            continue
        ends = [last[r] for k in range(node.outputs) if (r := Ref(node.index, k)) in last]
        if not ends:
            continue
        end = max(ends)
        for a in node.args:
            for b in (a if isinstance(a, list) else [a]):
                if isinstance(b, Ref) and last.get(b, -1) < end:
                    last[b] = end
    return last


def view_output_bytes(prog: Program, out_bytes: dict) -> int:
    total = 0
    for r in dict.fromkeys(prog.outputs):
        m = prog.metas.get(r)
        if r.node >= 0 and out_bytes.get(r, 0) == 0 and isinstance(m, torch.Tensor) and not m.is_contiguous():
            total += _bytes(m)
    return total


def input_bytes(prog: Program) -> int:
    return sum(_bytes(prog.metas[Ref(-1, i)]) for i, s in enumerate(prog.inputs)
               if s.kind == gpb.GraphInput.KIND_TENSOR)
