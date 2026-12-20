# SPDX-License-Identifier: Apache-2.0
"""Trusted server implementations of reflop-native operators (PLAN.md §8.5).

The table below maps literal names to functions defined in this file. The
generated op table refers to these names; nothing is looked up from client
data.
"""

from __future__ import annotations

import math

import torch

aten = torch.ops.aten


def is_native(op) -> bool:
    return isinstance(op.fn, tuple) and op.fn[0] == "native"


def _short(name: str) -> str:
    return name.split(".")[1]


def _clone_list(ts):
    return [t.clone() for t in ts]


# ---------------------------------------------------------------- implementations


def dataset_gather(dataset, indices):
    return dataset.gather(indices)


def bounds_check(index, size, sentinel=None):
    return index  # the check itself runs in validators (E2)


def guard(t, expected):
    return t  # the comparison runs in validators (E2)


def nonzero_count(t):
    return torch.count_nonzero(t).to(torch.int64)


def mask_count(mask):
    return mask.to(torch.bool).sum(dtype=torch.int64)


def bincount_size(t, minlength=0):
    """max(t) + 1, at least minlength: the length of aten.bincount's result,
    which the client reads to record bincount_static (ADR-012). The values
    were checked to be non-negative and below INT64_MAX (E2)."""
    if t.numel() == 0:
        return torch.tensor(minlength, dtype=torch.int64, device=t.device)
    return (t.max().to(torch.int64) + 1).clamp_min(minlength)


# PyTorch's CUDA bincount finds a value's bin as value * size / size in
# int64, which overflows past this size and writes before the output.
CUDA_BINCOUNT_MAX = 1 << 31


def bincount_static(t, weights, size):
    """aten.bincount with its length fixed in advance; every value is in
    [0, size) (E2), so the result has exactly size elements. On the CPU,
    weighted counts take scatter_add_, which was faster there than the
    bincount kernel; elsewhere the kernel was faster or as fast. Above
    CUDA_BINCOUNT_MAX, CUDA takes scatter_add_ too."""
    if t.numel() == 0:
        return torch.zeros(size, dtype=torch.int64, device=t.device)
    cpu = t.device.type == "cpu"
    if (weights is not None and cpu) or (not cpu and size > CUDA_BINCOUNT_MAX):
        if weights is None:
            w = torch.ones((), dtype=torch.int64, device=t.device).expand(t.numel())
        else:
            w = weights if weights.dtype == torch.float32 else weights.to(torch.float64)
        return torch.zeros(size, dtype=w.dtype, device=t.device).scatter_add_(0, t.to(torch.int64), w)
    return torch.bincount(t, weights, minlength=size)


def randperm_seeded(n, seed, dtype=torch.int64, *, device=None):
    g = torch.Generator(device=device or "cpu")
    g.manual_seed(seed)
    return torch.randperm(n, generator=g, dtype=dtype, device=device or "cpu")


def _scalar_tensor(v, like):
    return torch.tensor(v, dtype=torch.float32, device=like.device)


# The fused optimizer kernels assume every tensor is contiguous (ADR-079),
# so they get contiguous tensors only. cost.WORKSPACE counts the grads'
# copies.


def _dense(ts):
    return [t.clone(memory_format=torch.contiguous_format) for t in ts]


def _grads(grads, grad_scale):
    # With grad_scale the kernels unscale the grads in place: copy them, so
    # the Guest's tensors are not changed (ADR-058).
    return _dense(grads) if grad_scale is not None else [g.contiguous() for g in grads]


def fused_adam(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, lr, beta1, beta2,
               weight_decay, eps, amsgrad, maximize, grad_scale=None, found_inf=None, *, _adamw=False):
    p, m, v, mx, st = (_dense(params), _dense(exp_avgs), _dense(exp_avg_sqs), _dense(max_exp_avg_sqs),
                       _dense(state_steps))
    if not p:
        return p, m, v, mx, st
    f = torch._fused_adamw_ if _adamw else torch._fused_adam_
    f(p, _grads(grads, grad_scale), m, v, mx, st, lr=lr, beta1=beta1, beta2=beta2, weight_decay=weight_decay,
      eps=eps, amsgrad=amsgrad, maximize=maximize, grad_scale=grad_scale, found_inf=found_inf)
    return p, m, v, mx, st


def fused_adamw(*args, **kwargs):
    return fused_adam(*args, _adamw=True, **kwargs)


def fused_sgd(params, grads, momentum_buffers, weight_decay, momentum, lr, dampening, nesterov, maximize,
              is_first_step, grad_scale=None, found_inf=None):
    p, mb = _dense(params), _dense(momentum_buffers)
    if p:
        torch._fused_sgd_(p, _grads(grads, grad_scale), mb, weight_decay=weight_decay, momentum=momentum, lr=lr,
                          dampening=dampening, nesterov=nesterov, maximize=maximize, is_first_step=is_first_step,
                          grad_scale=grad_scale, found_inf=found_inf)
    return p, mb


def fused_adagrad(params, grads, state_sums, state_steps, lr, lr_decay, weight_decay, eps, maximize,
                  grad_scale=None, found_inf=None):
    p, ss, st = _dense(params), _dense(state_sums), _dense(state_steps)
    if p:
        torch._fused_adagrad_(p, _grads(grads, grad_scale), ss, st, lr=lr, lr_decay=lr_decay, weight_decay=weight_decay,
                              eps=eps, maximize=maximize, grad_scale=grad_scale, found_inf=found_inf)
    return p, ss, st


def amp_unscale_and_check(grads, found_inf, inv_scale):
    g = _clone_list(grads)
    fi = found_inf.clone()
    if g:
        torch._amp_foreach_non_finite_check_and_unscale_(g, fi, inv_scale)
    return g, fi


def amp_update_scale(scale, growth_tracker, found_inf, growth_factor, backoff_factor, growth_interval):
    s, gt = scale.clone(), growth_tracker.clone()
    torch._amp_update_scale_(s, gt, found_inf, growth_factor, backoff_factor, growth_interval)
    return s, gt


# ---------------------------------------------------------------- attention (ADR-070, ADR-071)
#
# reflop.sdpa is F.scaled_dot_product_attention without a mask, dropout or
# GQA, and the worker picks the kernel. The backward takes only grad_out and
# the inputs, never an out or logsumexp from the Guest: a kernel that needs
# them gets them from a forward the worker runs again itself. The math path
# is PyTorch's _scaled_dot_product_attention_math written out (bit-identical
# forward and gradients, tests/security/corpus/test_sdpa_native.py), because
# the worker runs without autograd (PLAN.md §9.3).
#
# The choice depends on shapes, dtypes, is_causal (a constant), the device and
# the session's numerics only, never on the runtime scale, so V5 sizes the
# kernel that runs (cost._sdpa_workspace).

_LOW = (torch.float16, torch.bfloat16)
FUSED_OPS = ("reflop.sdpa.default", "reflop.sdpa_backward.default")
# What PyTorch's own checks allow on this worker's GPU (core.detect_capabilities
# probes it once, before any Guest input): {"flash": bool, "efficient":
# frozenset of the dtypes the efficient kernel takes}.
CUDA_FUSED: dict = {}
# The CUDA allowlist (ADR-071): head dims a multiple of 8 and at most 256.
MAX_HEAD_DIM = 256


def _sdpa_scale(e: int, scale) -> float:
    if scale is not None:
        return float(scale)
    return 1.0 / math.sqrt(e) if e else math.inf  # PyTorch's calculate_scale divides in C++ floats


def kernel(q, k, v, is_causal, device_type: str) -> str:
    """"flash", "efficient", "cpu_flash" or "math" for these shapes (meta or
    real tensors)."""
    if torch.are_deterministic_algorithms_enabled():
        return "math"
    if not all(n > 0 for n in (*q.shape, *k.shape, *v.shape)):
        return "math"  # empty sequences: SIGFPE in the CPU flash kernel (BUGS.md #37)
    e, ev = q.shape[-1], v.shape[-1]
    if device_type == "cpu":
        return "cpu_flash" if e == ev else "math"
    if device_type != "cuda" or q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return "math"
    if e % 8 or ev % 8 or e > MAX_HEAD_DIM or ev > MAX_HEAD_DIM:
        return "math"
    b, h, l_ = q.shape[:3]
    if max(q.numel(), k.numel(), v.numel(), b * h * l_ * ev) >= 1 << 31:
        return "math"  # PyTorch refuses these strides; never rely on it (V5 refuses math this big)
    # Flash's causal mask is aligned bottom-right when L != S; is_causal means
    # top-left, so that call takes efficient (as PyTorch's own choice does).
    # Flash's grid puts batch and heads in CUDA grid dims y and z, at most
    # 65535 ("invalid argument" at 65536); efficient takes them.
    if (CUDA_FUSED.get("flash") and q.dtype in _LOW and e == ev and b <= 65535 and h <= 65535
            and (not is_causal or q.shape[-2] == k.shape[-2])):
        return "flash"
    return "efficient" if q.dtype in CUDA_FUSED.get("efficient", ()) else "math"


def _positive_scale(q, scale):
    """(q', scale', sign): the fused kernels need scale > 0 (CUDA flash gives
    NaN otherwise, CPU flash with is_causal too). softmax(s q kᵀ) equals
    softmax(|s| (-q) kᵀ) for s < 0, and softmax(1 (0 q) kᵀ) for s = 0;
    dq = sign · dq'. A non-finite scale is passed on as it is."""
    s = _sdpa_scale(q.shape[-1], scale)
    if s > 0 or not math.isfinite(s):
        return q, scale, 1.0
    if s < 0:
        return -q, -s, -1.0
    return torch.zeros_like(q), 1.0, 0.0


def _fused_forward(kind, q, k, v, is_causal, scale):
    """The kernel's forward on worker-made contiguous inputs: (out, state)."""
    if kind == "cpu_flash":
        out, lse = aten._scaled_dot_product_flash_attention_for_cpu(q, k, v, 0.0, is_causal, scale=scale)
        return out, (lse,)
    if kind == "flash":
        out, lse, cq, ck, mq, mk, seed, offset, _ = aten._scaled_dot_product_flash_attention(
            q, k, v, 0.0, is_causal, False, scale=scale)
        return out, (lse, cq, ck, mq, mk, seed, offset)
    out, lse, seed, offset = aten._scaled_dot_product_efficient_attention(q, k, v, None, True, 0.0, is_causal,
                                                                          scale=scale)
    return out, (lse, seed, offset)


def _fused_backward(kind, g, q, k, v, out, st, is_causal, scale):
    if kind == "cpu_flash":
        return aten._scaled_dot_product_flash_attention_for_cpu_backward(g, q, k, v, out, st[0], 0.0, is_causal,
                                                                         scale=scale)
    if kind == "flash":
        lse, cq, ck, mq, mk, seed, offset = st
        return aten._scaled_dot_product_flash_attention_backward(g, q, k, v, out, lse, cq, ck, mq, mk, 0.0, is_causal,
                                                                 seed, offset, scale=scale)
    lse, seed, offset = st
    return aten._scaled_dot_product_efficient_attention_backward(g, q, k, v, None, out, lse, seed, offset, 0.0,
                                                                 [True, True, True, False], is_causal,
                                                                 scale=scale)[:3]


def _math_probs(q, k, v, is_causal, scale):
    acc = torch.float32 if q.dtype in _LOW else q.dtype
    if acc != q.dtype:
        q, k, v = q.to(acc), k.to(acc), v.to(acc)
    s = _sdpa_scale(q.shape[-1], scale)
    sf = math.sqrt(abs(s))
    qs = q * (-sf if s < 0 else sf)
    kt = k.transpose(-2, -1) * sf
    attn = torch.matmul(qs, kt)
    if is_causal:
        L, S = q.shape[-2], k.shape[-2]
        keep = torch.ones(L, S, dtype=torch.bool, device=q.device).tril()
        mask = torch.where(keep, torch.scalar_tensor(0.0, dtype=acc, device=q.device),
                           torch.scalar_tensor(-math.inf, dtype=acc, device=q.device))
        attn = attn.add(mask)
    return qs, kt, v, aten._safe_softmax(attn, -1), -sf if s < 0 else sf, sf


# The fused CUDA kernels read their tensor arguments through their strides,
# but only some layouts: the flash kernel faults ("misaligned address", which
# loses the CUDA context) on a start address that is not a multiple of 16
# bytes, and the efficient kernel refuses strides that are not (GH#187). An
# argument is passed as it is when it starts 16-byte aligned, every stride
# (size-1 dims too) is a multiple of 16 bytes, the last stride is 1, its
# elements span less than 2**31, and it is either contiguous or rows of the
# (batch, sequence, heads, head dim) layout transposed to (B, H, L, E), the
# layout PyTorch's own attention modules pass (ADR-122). Anything else gets a
# fresh contiguous copy, which meets all of that. The results are the same
# bits either way (tests/security/corpus/test_sdpa_layouts.py).


def _kernel_ready(t) -> bool:
    if t.dim() != 4 or t.data_ptr() % 16:
        return False
    st = t.stride()
    a = 16 // t.element_size()
    if st[3] != 1 or st[0] % a or st[1] % a or st[2] % a:
        return False
    b, h, l_, e = t.shape
    if sum((n - 1) * x for n, x in zip(t.shape, st)) >= 1 << 31:
        return False
    if t.is_contiguous():
        return True
    sb, sh, sl = st[0], st[1], st[2]
    return sh >= e and sl >= h * sh and sb >= l_ * sl


def _kernel_input(t, cuda: bool):
    if not cuda:
        return t.contiguous()
    if _kernel_ready(t):
        return t
    return torch.empty(t.shape, dtype=t.dtype, device=t.device).copy_(t)


def _fused_inputs(kind, query, key, value, scale):
    q, scale, sign = _positive_scale(query, scale)
    cuda = kind != "cpu_flash"
    return _kernel_input(q, cuda), _kernel_input(key, cuda), _kernel_input(value, cuda), scale, sign


def sdpa(query, key, value, is_causal=False, scale=None, raw=False, held=None, slot=None):
    """raw: return the fused kernel's output in the kernel's own layout
    (rewrites.py: its only reader is a view that does not care). held: a
    dict for this execute; the fused kernel's output and state go into
    held[slot] for the matching reflop.sdpa_backward (ADR-122)."""
    kind = kernel(query, key, value, is_causal, query.device.type)
    if kind != "math":
        q, k, v, s, _ = _fused_inputs(kind, query, key, value, scale)
        out, st = _fused_forward(kind, q, k, v, is_causal, s)
        if held is not None:
            # A view of its own, never the tensor returned: `.contiguous()`
            # can return out itself, and buffer donation (ADR-120) and copy
            # elision (rewrites.py) see other holders only by the storage's
            # use count, which counts tensors, not references to one.
            held[slot] = (kind, query, key, value, out.view(out.shape), st)
        return out if raw else out.contiguous()
    _, _, v, p, _, _ = _math_probs(query, key, value, is_causal, scale)
    return torch.matmul(p, v).to(query.dtype).contiguous()


def sdpa_backward(grad_out, query, key, value, is_causal=False, scale=None, raw=(), held=None, slot=None):
    """raw: the outputs (0 dq, 1 dk, 2 dv) to return in the kernel's own
    layout. held, slot: where the forward of this same execute left its
    output and state (sdpa); used only if it ran the same kernel on these
    same tensor objects, else the forward runs again."""
    kind = kernel(query, key, value, is_causal, query.device.type)
    if kind != "math":
        q, k, v, s, sign = _fused_inputs(kind, query, key, value, scale)
        kept = held.pop(slot, None) if held is not None else None
        if kept is not None and kept[0] == kind and kept[1] is query and kept[2] is key and kept[3] is value:
            out, st = kept[4], kept[5]
        else:
            out, st = _fused_forward(kind, q, k, v, is_causal, s)
        g = _kernel_input(grad_out, kind != "cpu_flash")
        dq, dk, dv = _fused_backward(kind, g, q, k, v, out, st, is_causal, s)
        if sign != 1.0:
            dq = dq * sign
        return tuple(x if i in raw else x.contiguous() for i, x in enumerate((dq, dk, dv)))
    qs, kt, v, p, qf, kf = _math_probs(query, key, value, is_causal, scale)
    g = grad_out.to(p.dtype)
    dp = torch.matmul(g, v.transpose(-2, -1))
    dv = torch.matmul(p.transpose(-2, -1), g)
    ds = aten._softmax_backward_data(dp, p, -1, p.dtype)
    dq = torch.matmul(ds, kt.transpose(-2, -1))
    if key.shape[-2]:
        # With no keys dq is zeros, and an inf or NaN scale would make them
        # NaN (GH#263); PyTorch returns zeros.
        dq = dq * qf
    dk = (torch.matmul(qs.transpose(-2, -1), ds) * kf).transpose(-2, -1)
    dt = query.dtype
    return dq.to(dt).contiguous(), dk.to(dt).contiguous(), dv.to(dt).contiguous()


def attention(name: str, pos, kw, plan, held: dict):
    """reflop.sdpa(_backward) run as rewrites.py planned it: plan is
    (raw output indices, forward node index or -1, keep state)."""
    raw, fwd, keep = plan
    if name == "reflop.sdpa.default":
        return sdpa(*pos, **kw, raw=0 in raw, held=held if keep else None, slot=fwd)
    return sdpa_backward(*pos, **kw, raw=raw, held=held if fwd >= 0 else None, slot=fwd)

# ---------------------------------------------------------------- recurrent sequences (ADR-077)
#
# reflop.lstm / reflop.gru run one layer and one direction of nn.LSTM or
# nn.GRU over a whole (T, B, I) sequence, so the Guest sends one node where
# the unrolled layer was ~30 per timestep. The loop below is fixed worker
# code: the input projection of every timestep is one mm, then each step
# runs mm(h, W_hhᵀ) and the cell. The forward returns the cell states and
# gate workspace of every step, and the backward takes them back, as the
# _thnn_fused_*_backward nodes of the unrolled layer did (ADR-067): the
# validator fixes every shape and dtype, the cells read no indices, and a
# forged value gives only wrong gradients. The backward runs the cell
# backward and one mm per step, then the weight gradients, input gradient
# and bias gradients over all steps as one mm or sum each.

# Whether the _thnn_fused_* cell kernels may run: set by core.Session from
# the ops reflopd enabled (the Owner's rnn_fused). Without them the cells are
# written out as below, which is also the only form CPU workers have.
RNN_FUSED = False
RNN_CELL_OPS = ("aten._thnn_fused_lstm_cell.default", "aten._thnn_fused_lstm_cell_backward_impl.default",
                "aten._thnn_fused_gru_cell.default", "aten._thnn_fused_gru_cell_backward.default")
RNN_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
STACK_OPS = ("reflop.lstm_stack.default", "reflop.lstm_stack_backward.default", "reflop.gru_stack.default",
             "reflop.gru_stack_backward.default")
BIDIR_OPS = ("reflop.lstm_bidir.default", "reflop.lstm_bidir_backward.default", "reflop.gru_bidir.default",
             "reflop.gru_bidir_backward.default")
SEQUENCE_OPS = ("reflop.lstm.default", "reflop.lstm_backward.default", "reflop.gru.default",
                "reflop.gru_backward.default", *STACK_OPS, *BIDIR_OPS)
# The loop runs in the worker's Python, one iteration per timestep. An
# unrolled layer needs a few nodes per step, so a graph could not hold more
# than ~max_nodes / 30 steps (1,000,000 nodes by default); this is that
# bound and more.
MAX_STEPS = 1 << 20


def _cells_fused(t) -> bool:
    return RNN_FUSED and t.is_cuda


def _lstm_cell(ig, hg, cx, b_ih, b_hh):
    if _cells_fused(ig):
        return aten._thnn_fused_lstm_cell(ig, hg, cx, b_ih, b_hh)
    # aten/src/ATen/native/cuda/RNN.cu's math and workspace layout, as the
    # client's decomposition records it (reflop/decomp.py).
    gates = ig + hg
    if b_ih is not None:
        gates = gates + b_ih + b_hh
    i, f, g, o = gates.chunk(4, 1)
    i, f, g, o = i.sigmoid(), f.sigmoid(), g.tanh(), o.sigmoid()
    cy = f * cx + i * g
    return o * cy.tanh(), cy, torch.cat([i, f, g, o], 1)


def _lstm_cell_backward(ghy, gcy, cx, cy, ws):
    if _cells_fused(ws):
        d, gcx, _ = aten._thnn_fused_lstm_cell_backward_impl(ghy, gcy, cx, cy, ws, False)
        return d, gcx
    i, f, g, o = ws.chunk(4, 1)
    tcy = cy.tanh()
    gcy = gcy + ghy * o * (1 - tcy * tcy)
    go = ghy * tcy * o * (1 - o)
    gi = gcy * g * i * (1 - i)
    gf = gcy * cx * f * (1 - f)
    gg = gcy * i * (1 - g * g)
    return torch.cat([gi, gf, gg, go], 1), gcy * f


def _gru_cell(ig, hg, hx, b_ih, b_hh):
    if _cells_fused(ig):
        return aten._thnn_fused_gru_cell(ig, hg, hx, b_ih, b_hh)
    if b_ih is not None:
        ig = ig + b_ih
        hg = hg + b_hh
    ir, iz, inn = ig.chunk(3, 1)
    hr, hz, hn = hg.chunk(3, 1)
    r = (ir + hr).sigmoid()
    z = (iz + hz).sigmoid()
    n = (inn + r * hn).tanh()
    return n + z * (hx - n), torch.cat([r, z, n, hx, hn], 1)


def _gru_cell_backward(ghy, ws):
    if _cells_fused(ws):
        return aten._thnn_fused_gru_cell_backward(ghy, ws, False)[:3]
    r, z, n, hx, hn = ws.chunk(5, 1)
    gn = ghy * (1 - z)
    gz = ghy * (hx - n)
    gin = gn * (1 - n * n)
    gir = gin * hn * r * (1 - r)
    giz = gz * z * (1 - z)
    return torch.cat([gir, giz, gin], 1), torch.cat([gir, giz, gin * r], 1), ghy * z


# The loop runs in chunks of RNN_CHUNK timesteps: a chunk's input
# projection is one mm, and in a stack (reflop.lstm_stack) layer k+1 takes
# layer k's chunk as soon as it is done. One layer alone (reflop.lstm) runs
# the same chunks, so both give the same results bit for bit.
RNN_CHUNK = 8
MAX_LAYERS = 16
# Set by cudagraphs around the warm-up and capture of a CUDA graph (ADR-078):
# a stack then runs its layers on streams of their own (SIDE), each a chunk
# behind the layer below. Every other execute runs them one after another on
# the current stream, with the same kernels on the same data.
OVERLAP = False
SIDE: dict = {}  # device index -> side streams, made by prepare_streams before a capture


def chunk_len(T: int) -> int:
    return max(1, min(RNN_CHUNK, T // RNN_CHUNK))


def _chunks(T: int) -> list:
    K = chunk_len(T)
    return [(lo, min(T, lo + K)) for lo in range(0, T, K)]


def _c(t):
    return None if t is None else t.contiguous()


def _project(x, w):
    """x @ wᵀ for a run of timesteps: (n, B, I) -> (n, B, G)."""
    n, B, i = x.shape
    return torch.mm(x.view(n * B, i), w.t()).view(n, B, w.shape[0])


def _h_before(output, hx, reverse):
    """h_{t-1} for every t (the state each step started from), in time order."""
    if output.shape[0] == 1:
        return hx.unsqueeze(0)
    if reverse:
        return torch.cat([output[1:], hx.unsqueeze(0)], 0)
    return torch.cat([hx.unsqueeze(0), output[:-1]], 0)


def _over_steps(d, a):
    """dᵀ a summed over all T steps: (T, B, G), (T, B, K) -> (G, K)."""
    T, B, G = d.shape
    return torch.mm(d.view(T * B, G).t(), a.reshape(T * B, a.shape[2]))


def _drop(y, mask, scale):
    """Dropout with a given mask: what native_dropout returned for that mask."""
    return y.clone() if mask is None else aten.native_dropout_backward(y, mask, scale)


class _Fwd:
    """One layer in one direction, run chunk by chunk in its time order.
    With the whole input at hand (project_all) the input projection is one
    mm; a stack's upper layers project each chunk as it arrives."""

    def __init__(self, lstm, h, c, w_ih, w_hh, b_ih, b_hh, T, reverse):
        self.lstm, self.reverse = lstm, reverse
        self.h, self.c = h, c
        self.w_ih, self.whT, self.b_ih, self.b_hh = w_ih, w_hh.t(), b_ih, b_hh
        self.ys, self.ws = [None] * T, [None] * T
        self.cs = [None] * T if lstm else None
        self.ig = None

    def project_all(self, x):
        self.ig = _project(x, self.w_ih)

    def chunk(self, lo, hi, x=None):
        """x: this chunk's input unless project_all ran; a buffer of its own
        (a stack makes one per chunk)."""
        ig, off = (self.ig, 0) if self.ig is not None else (_project(x, self.w_ih), lo)
        for t in (range(hi - 1, lo - 1, -1) if self.reverse else range(lo, hi)):
            hg = torch.mm(self.h, self.whT)
            if self.lstm:
                self.h, self.c, self.ws[t] = _lstm_cell(ig[t - off], hg, self.c, self.b_ih, self.b_hh)
                self.cs[t] = self.c
            else:
                self.h, self.ws[t] = _gru_cell(ig[t - off], hg, self.h, self.b_ih, self.b_hh)
            self.ys[t] = self.h


class _Bwd:
    """The backward of one layer, run chunk by chunk against its time order.

    With the whole grad_output at hand (dy_full, a copy the loop adds into)
    each step adds its d W_hh into the next step's share, across chunks.
    Without it (a stack's lower layers, whose grad_output arrives a chunk at
    a time) the gradient a chunk passes on is carried as d W_hh and added to
    the next chunk's grad_output at its first step."""

    def __init__(self, lstm, w_ih, w_hh, hx, cx, cs, ws, grad_hy, grad_cy, T, reverse, full=True, dy_full=None,
                 dx_chunks=False):
        self.lstm, self.reverse = lstm, reverse
        self.w_ih, self.w_hh, self.hx, self.cx, self.cs, self.ws = w_ih, w_hh, hx, cx, cs, ws
        self.gh = grad_hy
        self.carry = None if full else grad_hy
        # Made on the first chunk's stream if missing: a tensor this object
        # drops must belong to the stream that used it (see _pipeline).
        self.gc = grad_cy
        self.full, self.dy = full, dy_full
        self.dx_chunks = dx_chunks
        self.d, self.dh = {}, {}
        self.started = False
        self.last = 0 if not reverse else T - 1  # the step whose h is hx

    def _c_before(self, t):
        p = t + 1 if self.reverse else t - 1
        return self.cs[p] if 0 <= p < self.cs.shape[0] else self.cx

    def _start(self, first, dy, off):
        """The h gradient of the first step this backward (or chunk) runs."""
        g = self.gh if self.full else self.carry
        if dy is not None:
            g = dy[first - off] if g is None else dy[first - off] + g
        return g if g is not None else self.hx.new_zeros(self.hx.shape)

    def chunk(self, lo, hi, dy=None):
        """dy: this chunk's grad_output (unless full), a buffer the loop may
        add into, or None. Returns the chunk's input gradient if dx_chunks."""
        steps = list(range(lo, hi)) if self.reverse else list(range(hi - 1, lo - 1, -1))
        dyv, off = (self.dy, 0) if self.full else (dy, lo)
        if self.lstm and self.gc is None:
            self.gc = self.cx.new_zeros(self.cx.shape)
        if self.full and self.started:
            gh = self.gh
        else:
            gh = self._start(steps[0], dyv, off)
        self.started = True
        ds, dhs = [None] * (hi - lo), [None] * (hi - lo)
        for k, t in enumerate(steps):
            if k + 1 < len(steps):
                prev = steps[k + 1]
            elif self.full and t != self.last:
                prev = t + 1 if self.reverse else t - 1  # the next chunk's first step
            else:
                prev = None
            if self.lstm:
                d, self.gc = _lstm_cell_backward(gh, self.gc, self._c_before(t), self.cs[t], self.ws[t])
                ds[t - lo] = d
                if prev is None:
                    self.carry = torch.mm(d, self.w_hh)
                elif dyv is not None:
                    gh = dyv[prev - off].addmm_(d, self.w_hh)
                else:
                    gh = torch.mm(d, self.w_hh)
            else:
                ds[t - lo], dh, ghx = _gru_cell_backward(gh, self.ws[t])
                dhs[t - lo] = dh
                if prev is None:
                    self.carry = torch.addmm(ghx, dh, self.w_hh)
                elif dyv is not None:
                    gh = dyv[prev - off].add_(ghx).addmm_(dh, self.w_hh)
                else:
                    gh = torch.addmm(ghx, dh, self.w_hh)
        self.gh = gh
        d = torch.stack(ds)
        self.d[lo] = d
        if not self.lstm:
            self.dh[lo] = torch.stack(dhs)
        if self.dx_chunks:
            n, B, G = d.shape
            return torch.mm(d.view(n * B, G), self.w_ih).view(n, B, self.w_ih.shape[1])
        return None

    def _joined(self, parts):
        return parts[0] if len(parts) == 1 else torch.cat([parts[k] for k in sorted(parts)])

    def input_grad(self):
        """dx over all steps (only without dx_chunks)."""
        d = self._joined(self.d)
        T, B, G = d.shape
        return torch.mm(d.view(T * B, G), self.w_ih).view(T, B, self.w_ih.shape[1])

    def weight_grads(self, x, output):
        """dW_ih, dW_hh, db_ih, db_hh over all steps (x: the layer's input)."""
        d = self._joined(self.d)
        dh = self._joined(self.dh) if not self.lstm else d
        dw_ih = _over_steps(d, x)
        dw_hh = _over_steps(dh, _h_before(output, self.hx, self.reverse))
        db_ih = d.sum((0, 1))
        return dw_ih, dw_hh, db_ih, (dh.sum((0, 1)) if not self.lstm else db_ih.clone())

    def hx_grad(self):
        """The gradient of hx: the carry out of the last step run."""
        return self.carry


def lstm(input, hx, cx, w_ih, w_hh, b_ih=None, b_hh=None, reverse=False):
    x, h, c, w_ih, w_hh, b_ih, b_hh = (_c(t) for t in (input, hx, cx, w_ih, w_hh, b_ih, b_hh))
    f = _Fwd(True, h, c, w_ih, w_hh, b_ih, b_hh, x.shape[0], reverse)
    f.project_all(x)
    f.chunk(0, x.shape[0])
    return torch.stack(f.ys), f.h, f.c, torch.stack(f.cs), torch.stack(f.ws)


def _layer_backward(lstm_, grad_output, grad_hy, grad_cy, x, hx, cx, w_ih, w_hh, output, cs, ws, reverse):
    dy = grad_output.clone() if grad_output is not None else None  # the loop adds into it
    b = _Bwd(lstm_, w_ih, w_hh, hx, cx, cs, ws, _c(grad_hy), _c(grad_cy), x.shape[0], reverse, dy_full=dy)
    b.chunk(0, x.shape[0])
    return b.input_grad(), b


def lstm_backward(grad_output, grad_hy, grad_cy, input, hx, cx, w_ih, w_hh, output, cs, workspace, reverse=False):
    x, hx, cx, w_ih, w_hh, output, cs, ws = (_c(t) for t in (input, hx, cx, w_ih, w_hh, output, cs, workspace))
    dx, b = _layer_backward(True, _c(grad_output), grad_hy, grad_cy, x, hx, cx, w_ih, w_hh, output, cs, ws, reverse)
    return (dx, b.hx_grad(), b.gc, *b.weight_grads(x, output))


def gru(input, hx, w_ih, w_hh, b_ih=None, b_hh=None, reverse=False):
    x, h, w_ih, w_hh, b_ih, b_hh = (_c(t) for t in (input, hx, w_ih, w_hh, b_ih, b_hh))
    f = _Fwd(False, h, None, w_ih, w_hh, b_ih, b_hh, x.shape[0], reverse)
    f.project_all(x)
    f.chunk(0, x.shape[0])
    return torch.stack(f.ys), f.h, torch.stack(f.ws)


def gru_backward(grad_output, grad_hy, input, hx, w_ih, w_hh, output, workspace, reverse=False):
    x, hx, w_ih, w_hh, output, ws = (_c(t) for t in (input, hx, w_ih, w_hh, output, workspace))
    dx, b = _layer_backward(False, _c(grad_output), grad_hy, None, x, hx, None, w_ih, w_hh, output, None, ws, reverse)
    return (dx, b.hx_grad(), *b.weight_grads(x, output))


# ---------------------------------------------------------------- stacks (ADR-078)
#
# reflop.lstm_stack / reflop.gru_stack run all layers of a unidirectional
# nn.LSTM/GRU as one node. Dropout between layers uses masks the Guest drew
# with native_dropout (the same draws PyTorch makes), so the node itself
# draws no random numbers. Inside a CUDA graph's capture the layers overlap:
# layer k runs on stream k and starts a chunk as soon as layer k-1 has
# finished it (events order them). Every side stream first waits for the
# current stream and the current stream waits for all of them at the end,
# so a block a side stream frees is reused there only after everything the
# current stream had queued before the next node.


def prepare_streams(device, n: int, avoid=()) -> None:
    """Make n side streams for this device before a capture (creating a
    stream inside one is not allowed), none of them a stream in avoid."""
    device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
    have = SIDE.setdefault(device.index, [])
    taken = {s.cuda_stream for s in avoid} | {s.cuda_stream for s in have}
    tries = 0
    while len(have) < n and tries < 64:
        tries += 1
        s = torch.cuda.Stream(device)
        if s.cuda_stream not in taken:
            have.append(s)
            taken.add(s.cuda_stream)


def stack_layers(prog) -> int:
    """The streams the program's recurrent nodes run on side by side inside a
    capture: the most layers of any stack node, 2 for a bidirectional layer
    (its two directions), 0 without either."""
    n = 0
    for node in prog.nodes:
        if node.op.name in STACK_OPS:
            hx = node.args[4 if node.op.name.startswith("reflop.lstm") else 3] \
                if node.op.name.endswith("_backward.default") else node.args[1]
            n = max(n, prog.metas[hx].shape[0])
        elif node.op.name in BIDIR_OPS:
            n = max(n, 2)
    return n


def _streams(t, L):
    if not (OVERLAP and t.is_cuda):
        return None
    side = SIDE.get(t.device.index, [])
    if len(side) < L - 1:
        return None
    return [torch.cuda.current_stream(t.device)] + side[:L - 1]


def _pipeline(stages: int, nchunks: int, run, streams) -> None:
    """run(j, c) for every stage j and chunk c, where (j, c) needs (j-1, c).

    With streams, stage j runs on streams[j]; streams[0] is the current one.
    A tensor one stream reads that another made must stay referenced until
    this returns: the caching allocator keys a freed block to the stream that
    allocated it and reuses it there at once, without waiting for another
    stream's reads (a zero state made on the current stream, dropped by a
    side stream after one step, was overwritten under it). Tensors a stage
    makes and drops itself are safe."""
    if streams is None:
        for j in range(stages):
            for c in range(nchunks):
                run(j, c)
        return
    main = streams[0]
    for s in streams[1:]:
        s.wait_stream(main)
    done = [[torch.cuda.Event() for _ in range(nchunks)] for _ in range(stages)]
    for wave in range(nchunks + stages - 1):
        for j in range(stages):
            c = wave - j
            if not 0 <= c < nchunks:
                continue
            with torch.cuda.stream(streams[j]):
                if j:
                    streams[j].wait_event(done[j - 1][c])
                run(j, c)
                done[j][c].record(streams[j])
    for s in streams[1:]:
        main.wait_stream(s)


def _stack_chunks(x, T):
    """A GPU stack runs in chunks so its layers can overlap in a graph; a CPU
    one never overlaps, and runs each layer whole."""
    return _chunks(T) if x.is_cuda else [(0, T)]


def _layer_weights(weights, has_biases, layer):
    per = 4 if has_biases else 2
    w = weights[layer * per:(layer + 1) * per]
    return w[0], w[1], (w[2] if has_biases else None), (w[3] if has_biases else None)


def _scale(dropout, masks):
    if not masks:
        return 1.0
    # A runtime scalar is not checked in V4; the masks were drawn with it.
    if not (math.isfinite(dropout) and 0.0 < dropout < 1.0):
        raise ValueError(f"dropout must be in (0, 1) with masks, got {dropout}")
    return 1.0 / (1.0 - dropout)


def _stack_forward(lstm_, x, hx, cx, weights, has_biases, dropout, masks):
    L, T = hx.shape[0], x.shape[0]
    chunks, scale = _stack_chunks(x, T), _scale(dropout, masks)
    fs = []
    for k in range(L):
        w_ih, w_hh, b_ih, b_hh = _layer_weights(weights, has_biases, k)
        fs.append(_Fwd(lstm_, hx[k], cx[k] if lstm_ else None, w_ih, w_hh, b_ih, b_hh, T, False))

    def run(k, c):
        lo, hi = chunks[c]
        if k == 0:
            if c == 0:
                fs[0].project_all(x)
            fs[0].chunk(lo, hi)
            return
        below = torch.stack(fs[k - 1].ys[lo:hi])
        fs[k].chunk(lo, hi, _drop(below, masks[k - 1][lo:hi], scale) if masks else below)

    _pipeline(L, len(chunks), run, _streams(x, L))
    # One copy of every step's results, made after the join.
    B, H = hx.shape[1], hx.shape[2]
    output = torch.stack(fs[-1].ys)
    ys = torch.stack([y for f in fs[:-1] for y in f.ys]).view(L - 1, T, B, H)
    hy = torch.stack([f.h for f in fs])
    ws = torch.stack([w for f in fs for w in f.ws]).view(L, T, B, -1)
    if lstm_:
        cs = torch.stack([c for f in fs for c in f.cs]).view(L, T, B, H)
        return output, hy, torch.stack([f.c for f in fs]), ys, cs, ws
    return output, hy, ys, ws


def _stack_backward(lstm_, grad_output, grad_hy, grad_cy, x, hx, cx, weights, has_biases, dropout, masks, output,
                    ys, cs, ws):
    L, T = hx.shape[0], x.shape[0]
    chunks, scale = _stack_chunks(x, T), _scale(dropout, masks)
    back = chunks[::-1]
    bs = []
    dy_top = grad_output.clone() if grad_output is not None else None  # the loop adds into it
    for k in range(L):
        w_ih, w_hh, _, _ = _layer_weights(weights, has_biases, k)
        top = k == L - 1
        # The top layer has all of its grad_output; the layers below get theirs
        # a chunk at a time from the layer above, and pass their input
        # gradient down the same way (the bottom one only at the end).
        bs.append(_Bwd(lstm_, w_ih, w_hh, hx[k], cx[k] if lstm_ else None, cs[k] if lstm_ else None, ws[k],
                       None if grad_hy is None else grad_hy[k], None if grad_cy is None else grad_cy[k], T, False,
                       full=top, dy_full=dy_top if top else None, dx_chunks=k > 0))
    dx = [dict() for _ in range(L)]
    grads = [None] * L

    def layer_input(k):
        if k == 0:
            return x
        return _drop(ys[k - 1], masks[k - 1], scale) if masks else ys[k - 1]

    def run(j, c):
        k = L - 1 - j
        lo, hi = back[c]
        if k == L - 1:
            dy = None
        else:  # the layer above's input gradient, back through the dropout
            g = dx[k + 1][lo]
            dy = _drop(g, masks[k][lo:hi], scale) if masks else g
        dx[k][lo] = bs[k].chunk(lo, hi, dy)
        if c == len(back) - 1:
            b = bs[k]
            grads[k] = (b.hx_grad(), b.gc, b.weight_grads(layer_input(k), output if k == L - 1 else ys[k]))
            if k == 0:
                dx[0] = b.input_grad()

    _pipeline(L, len(back), run, _streams(x, L))
    gx = dx[0]
    ghx = torch.stack([g[0] for g in grads])
    gw = []
    for g in grads:
        gw += list(g[2]) if has_biases else list(g[2][:2])
    if lstm_:
        return gx, ghx, torch.stack([g[1] for g in grads]), gw
    return gx, ghx, gw


def _cl(ts):
    return [t.contiguous() for t in ts]


def lstm_stack(input, hx, cx, weights, has_biases, dropout, masks):
    return _stack_forward(True, input.contiguous(), hx.contiguous(), cx.contiguous(), _cl(weights), has_biases,
                          dropout, _cl(masks))


def lstm_stack_backward(grad_output, grad_hy, grad_cy, input, hx, cx, weights, has_biases, dropout, masks, output,
                        ys, cs, workspace):
    return _stack_backward(True, _c(grad_output), _c(grad_hy), _c(grad_cy), input.contiguous(), hx.contiguous(),
                           cx.contiguous(), _cl(weights), has_biases, dropout, _cl(masks), output.contiguous(),
                           ys.contiguous(), cs.contiguous(), workspace.contiguous())


def gru_stack(input, hx, weights, has_biases, dropout, masks):
    return _stack_forward(False, input.contiguous(), hx.contiguous(), None, _cl(weights), has_biases, dropout,
                          _cl(masks))


def gru_stack_backward(grad_output, grad_hy, input, hx, weights, has_biases, dropout, masks, output, ys, workspace):
    return _stack_backward(False, _c(grad_output), _c(grad_hy), None, input.contiguous(), hx.contiguous(), None,
                           _cl(weights), has_biases, dropout, _cl(masks), output.contiguous(), ys.contiguous(), None,
                           workspace.contiguous())


# ---------------------------------------------------------------- bidirectional layers (GH#107)
#
# reflop.lstm_bidir / reflop.gru_bidir run both directions of one
# bidirectional layer as one node, each direction exactly as reflop.lstm/gru
# runs it, so the results are those of the two per-direction nodes and the
# concatenation the client recorded before. Inside a CUDA graph's capture
# the reverse direction runs on a side stream next to the forward one (the
# directions are independent); every other execute runs them one after the
# other on the current stream, with the same kernels on the same data.


def _both(t, run):
    """[run(0), run(1)]: the forward and the reverse direction. With a side
    stream, run(1) runs on it; it first waits for the current stream, and the
    current stream waits for it before this returns. Everything run(d) makes
    it also drops, or returns; what it reads stays referenced by the caller
    until this returns (see _pipeline)."""
    streams = _streams(t, 2)
    if streams is None:
        return [run(0), run(1)]
    main, side = streams
    side.wait_stream(main)
    with torch.cuda.stream(side):
        r1 = run(1)
    r0 = run(0)
    main.wait_stream(side)
    return [r0, r1]


def _bidir_forward(lstm_, x, hx, cx, weights, has_biases):
    T, B = x.shape[0], x.shape[1]
    H = hx.shape[2]
    # Each direction stacks its steps' states straight into its half of
    # these (made here, on the current stream, and returned).
    ws = x.new_empty((2, T, B, (4 if lstm_ else 5) * H))
    cs = x.new_empty((2, T, B, H)) if lstm_ else None

    def run(d):
        w_ih, w_hh, b_ih, b_hh = _layer_weights(weights, has_biases, d)
        f = _Fwd(lstm_, hx[d], cx[d] if lstm_ else None, w_ih, w_hh, b_ih, b_hh, T, d == 1)
        f.project_all(x)
        f.chunk(0, T)
        torch.stack(f.ws, out=ws[d])
        if lstm_:
            torch.stack(f.cs, out=cs[d])
        return torch.stack(f.ys), f.h, f.c

    r = _both(x, run)
    output = torch.cat([r[0][0], r[1][0]], 2)
    hy = torch.stack([r[0][1], r[1][1]])
    if lstm_:
        return output, hy, torch.stack([r[0][2], r[1][2]]), cs, ws
    return output, hy, ws


def _bidir_backward(lstm_, grad_output, grad_hy, grad_cy, x, hx, cx, weights, has_biases, output, cs, ws):
    H = hx.shape[2]

    def run(d):
        w_ih, w_hh, _, _ = _layer_weights(weights, has_biases, d)
        part = slice(d * H, (d + 1) * H)
        y = output[..., part].contiguous()
        gy = None if grad_output is None else grad_output[..., part].contiguous()
        dx, b = _layer_backward(lstm_, gy, None if grad_hy is None else grad_hy[d],
                                None if grad_cy is None else grad_cy[d], x, hx[d], cx[d] if lstm_ else None,
                                w_ih, w_hh, y, cs[d] if lstm_ else None, ws[d], d == 1)
        return dx, b.hx_grad(), b.gc, b.weight_grads(x, y)

    r = _both(x, run)
    gx = r[0][0] + r[1][0]
    ghx = torch.stack([r[0][1], r[1][1]])
    gw = []
    for d in range(2):
        gw += list(r[d][3]) if has_biases else list(r[d][3][:2])
    if lstm_:
        return gx, ghx, torch.stack([r[0][2], r[1][2]]), gw
    return gx, ghx, gw


def lstm_bidir(input, hx, cx, weights, has_biases):
    return _bidir_forward(True, input.contiguous(), hx.contiguous(), cx.contiguous(), _cl(weights), has_biases)


def lstm_bidir_backward(grad_output, grad_hy, grad_cy, input, hx, cx, weights, has_biases, output, cs, workspace):
    return _bidir_backward(True, _c(grad_output), _c(grad_hy), _c(grad_cy), input.contiguous(), hx.contiguous(),
                           cx.contiguous(), _cl(weights), has_biases, output.contiguous(), cs.contiguous(),
                           workspace.contiguous())


def gru_bidir(input, hx, weights, has_biases):
    return _bidir_forward(False, input.contiguous(), hx.contiguous(), None, _cl(weights), has_biases)


def gru_bidir_backward(grad_output, grad_hy, input, hx, weights, has_biases, output, workspace):
    return _bidir_backward(False, _c(grad_output), _c(grad_hy), None, input.contiguous(), hx.contiguous(), None,
                           _cl(weights), has_biases, output.contiguous(), None, workspace.contiguous())


IMPL = {
    "dataset_gather": dataset_gather, "bounds_check": bounds_check, "nonzero_count": nonzero_count,
    "mask_count": mask_count, "randperm_seeded": randperm_seeded, "fused_adam": fused_adam,
    "fused_adamw": fused_adamw, "fused_sgd": fused_sgd, "fused_adagrad": fused_adagrad,
    "amp_unscale_and_check": amp_unscale_and_check, "amp_update_scale": amp_update_scale,
    "sdpa": sdpa, "sdpa_backward": sdpa_backward,
    "lstm": lstm, "lstm_backward": lstm_backward, "gru": gru, "gru_backward": gru_backward,
    "lstm_stack": lstm_stack, "lstm_stack_backward": lstm_stack_backward, "gru_stack": gru_stack,
    "gru_stack_backward": gru_stack_backward,
    "lstm_bidir": lstm_bidir, "lstm_bidir_backward": lstm_bidir_backward, "gru_bidir": gru_bidir,
    "gru_bidir_backward": gru_bidir_backward, "guard": guard, "bincount_size": bincount_size,
    "bincount_static": bincount_static,
}


def call(name: str, pos, kw, device):
    short = _short(name)
    f = IMPL[short]
    if short == "randperm_seeded":
        kw = dict(kw, device=device)
    return f(*pos, **kw)


# ---------------------------------------------------------------- meta


def _meta_like(ts):
    return [torch.empty_like(t, device="meta") for t in ts]


def meta(name: str, pos, kw):
    short = _short(name)
    a = list(pos)
    if short == "dataset_gather":
        ds, idx = a
        if idx.dim() != 1:
            raise ValueError("indices must be 1-D")
        return torch.empty((idx.shape[0], *ds.shape[1:]), dtype=ds.dtype, device="meta")
    if short in ("bounds_check", "guard"):
        return torch.empty_like(a[0], device="meta")
    if short in ("nonzero_count", "mask_count"):
        return torch.empty((), dtype=torch.int64, device="meta")
    # Checked by validators.bincount_size_static and bincount_static first.
    if short == "bincount_size":
        return torch.empty((), dtype=torch.int64, device="meta")
    if short == "bincount_static":
        t, w, size = a
        # aten.bincount: an empty input gives int64 counts even with weights.
        dt = torch.int64 if w is None or t.numel() == 0 else \
            torch.float32 if w.dtype == torch.float32 else torch.float64
        return torch.empty((size,), dtype=dt, device="meta")
    if short == "randperm_seeded":
        n, _seed = a[0], a[1]
        dt = a[2] if len(a) > 2 else torch.int64
        if n < 0:
            raise ValueError("n must be non-negative")
        return torch.empty((n,), dtype=dt, device="meta")
    if short in ("fused_adam", "fused_adamw"):
        params, grads, m, v, mx, st = a[:6]
        amsgrad = a[11]
        _like_params(params, grads, m, v, *((mx,) if amsgrad else ()))
        if not amsgrad and mx:
            raise ValueError("max_exp_avg_sqs must be empty without amsgrad")
        _steps(params, st)
        _lr(name, a[6])
        _scales(a[13:15])
        return _meta_like(params), _meta_like(m), _meta_like(v), _meta_like(mx), _meta_like(st)
    if short == "fused_sgd":
        params, grads, mb = a[:3]
        _like_params(params, grads, *((mb,) if mb else ()))
        _lr(name, a[5])
        _scales(a[10:12])
        return _meta_like(params), _meta_like(mb)
    if short == "fused_adagrad":
        params, grads, ss, st = a[:4]
        _like_params(params, grads, ss)
        _steps(params, st)
        _lr(name, a[4])
        _scales(a[9:11])
        return _meta_like(params), _meta_like(ss), _meta_like(st)
    if short == "amp_unscale_and_check":
        grads, fi, inv = a
        _one_float(fi, "found_inf")
        _one_float(inv, "inv_scale")
        return _meta_like(grads), torch.empty_like(fi, device="meta")
    if short == "amp_update_scale":
        scale, tracker, fi = a[:3]
        _one_float(scale, "scale")
        _one_float(fi, "found_inf")
        if tracker.numel() != 1 or tracker.dtype != torch.int32:
            raise ValueError("growth_tracker must be one int32 element")
        return torch.empty_like(a[0], device="meta"), torch.empty_like(a[1], device="meta")
    # Shapes and dtypes are checked by validators.sdpa_static first.
    if short == "sdpa":
        q, v = a[0], a[2]
        return torch.empty((*q.shape[:-1], v.shape[-1]), dtype=q.dtype, device="meta")
    if short == "sdpa_backward":
        return tuple(torch.empty(t.shape, dtype=t.dtype, device="meta") for t in a[1:4])
    # Shapes and dtypes are checked by validators.rnn_sequence_static first.
    if short in ("lstm", "gru", "lstm_backward", "gru_backward"):
        return rnn_meta(short, a)
    # Checked by validators.rnn_stack_static first.
    if short in ("lstm_stack", "gru_stack", "lstm_stack_backward", "gru_stack_backward"):
        return stack_meta(short, a)
    # Checked by validators.rnn_bidir_static first.
    if short in ("lstm_bidir", "gru_bidir", "lstm_bidir_backward", "gru_bidir_backward"):
        return bidir_meta(short, a)
    raise NotImplementedError(name)


def bidir_meta(short, a):
    """Output metas of the bidirectional ops (contiguous, the input's dtype)."""
    lstm_ = short.startswith("lstm")
    off = (3 if lstm_ else 2) if short.endswith("_backward") else 0
    x, hx = a[off], a[off + 1]
    weights = a[off + (3 if lstm_ else 2)]
    T, B, i = x.shape
    H = hx.shape[2]
    G = (4 if lstm_ else 3) * H

    def e(*shape):
        return torch.empty(shape, dtype=x.dtype, device="meta")

    if short == "lstm_bidir":
        return e(T, B, 2 * H), e(2, B, H), e(2, B, H), e(2, T, B, H), e(2, T, B, G)
    if short == "gru_bidir":
        return e(T, B, 2 * H), e(2, B, H), e(2, T, B, 5 * H)
    gw = [torch.empty(w.shape, dtype=x.dtype, device="meta") for w in weights]
    if short == "lstm_bidir_backward":
        return e(T, B, i), e(2, B, H), e(2, B, H), gw
    return e(T, B, i), e(2, B, H), gw


def stack_meta(short, a):
    """Output metas of the stack ops (contiguous, the input's dtype)."""
    lstm_ = short.startswith("lstm")
    backward = short.endswith("_backward")
    off = (3 if lstm_ else 2) if backward else 0
    x, hx = a[off], a[off + 1]
    weights = a[off + (3 if lstm_ else 2)]
    T, B, i = x.shape
    L, _, H = hx.shape
    G = (4 if lstm_ else 3) * H

    def e(*shape):
        return torch.empty(shape, dtype=x.dtype, device="meta")

    if short == "lstm_stack":
        return e(T, B, H), e(L, B, H), e(L, B, H), e(L - 1, T, B, H), e(L, T, B, H), e(L, T, B, G)
    if short == "gru_stack":
        return e(T, B, H), e(L, B, H), e(L - 1, T, B, H), e(L, T, B, 5 * H)
    gw = [torch.empty(w.shape, dtype=x.dtype, device="meta") for w in weights]
    if short == "lstm_stack_backward":
        return e(T, B, i), e(L, B, H), e(L, B, H), gw
    return e(T, B, i), e(L, B, H), gw


def rnn_meta(short, a):
    """Output metas of the four recurrent ops (all contiguous, input's dtype)."""
    backward = short.endswith("_backward")
    lstm_ = short.startswith("lstm")
    x, hx = (a[3], a[4]) if backward and lstm_ else (a[2], a[3]) if backward else (a[0], a[1])
    T, B, i = x.shape
    H = hx.shape[1]
    G = (4 if lstm_ else 3) * H

    def e(*shape):
        return torch.empty(shape, dtype=x.dtype, device="meta")

    if short == "lstm":
        return e(T, B, H), e(B, H), e(B, H), e(T, B, H), e(T, B, G)
    if short == "gru":
        return e(T, B, H), e(B, H), e(T, B, 5 * H)
    if short == "lstm_backward":
        return e(T, B, i), e(B, H), e(B, H), e(G, i), e(G, H), e(G), e(G)
    return e(T, B, i), e(B, H), e(G, i), e(G, H), e(G), e(G)


# The fused kernels walk every list with params[i]'s size and dtype; PyTorch
# checks the lists' lengths only (ADR-043).


def _like_params(params, *lists):
    for lst in lists:
        if len(lst) != len(params):
            raise ValueError("tensor lists must have equal lengths")
    for i, p in enumerate(params):
        for lst in lists:
            if tuple(lst[i].shape) != tuple(p.shape) or lst[i].dtype != p.dtype:
                raise ValueError(f"tensor {i} is {lst[i].dtype}{list(lst[i].shape)}; its param is "
                                 f"{p.dtype}{list(p.shape)}")


def _steps(params, steps):
    if len(steps) != len(params):
        raise ValueError("state_steps must have one tensor per param")
    for t in steps:
        if t.numel() != 1:
            raise ValueError("each state step must have one element")
        # The CUDA kernels read a step as one float32 whatever its dtype
        # (ADR-179); PyTorch's fused optimizers keep float32 steps.
        if t.dtype != torch.float32:
            raise ValueError(f"each state step must be float32, got {t.dtype}")


def _lr(name, lr):
    # The .tensor_lr overloads (GH#190): the CUDA kernels read lr as one
    # float32 and do not check its size (an empty lr reads past it). A
    # scalar input bound to lr is a Python number here and is refused too.
    if name.endswith(".tensor_lr"):
        if not isinstance(lr, torch.Tensor):
            raise ValueError("lr must be a tensor")
        _one_float(lr, "lr")


def _scales(ts):
    for t in ts:
        if t is not None:
            _one_float(t, "grad_scale and found_inf")


def _one_float(t, what):
    if t.numel() != 1 or t.dtype != torch.float32:
        raise ValueError(f"{what} must be one float32 element, got {t.dtype}{list(t.shape)}")
