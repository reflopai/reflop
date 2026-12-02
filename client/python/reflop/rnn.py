# SPDX-License-Identifier: Apache-2.0
"""nn.LSTM and nn.GRU on reflop tensors, one node per layer (ADR-077).

PyTorch runs a recurrent layer on a PrivateUse1 device timestep by
timestep: per step two matmuls, the fused cell and their backwards, about
30 recorded ops, so a 64-step two-layer LSTM sends ~2,000 nodes. When the
call fits, the client records one reflop.lstm (or reflop.gru) node per
layer and direction instead, and its backward one reflop.lstm_backward
node; the worker runs the timesteps in a fixed loop (reflop_worker/
natives.py). The forward also returns each step's cell state and gate
workspace, which the backward hands back, as the unrolled layer's
_thnn_fused_*_backward nodes did.

Dropout between layers, the bidirectional concatenation, batch_first and
the autocast casts stay ordinary recorded ops, in PyTorch's order. Packed
sequences, proj_size, empty dimensions, mixed dtypes and servers without
the ops keep the unrolled path. With create_graph=True the backward
records the unrolled layer's gradients as ordinary ops, so double backward
still works.
"""

from __future__ import annotations

import torch

from .natives import op

LSTM = torch._C._VariableFunctions.lstm
GRU = torch._C._VariableFunctions.gru
FUNCS = (LSTM, GRU)
_OPS = {"lstm": ("reflop.lstm.default", "reflop.lstm_backward.default"),
        "gru": ("reflop.gru.default", "reflop.gru_backward.default")}
_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
MAX_STEPS = 1 << 20  # reflop_worker.natives.MAX_STEPS


def _bind(kind, args, kwargs):
    """The input-form overload's arguments, or None (packed sequences: the
    second argument is batch_sizes)."""
    if kwargs or len(args) != 9:
        return None
    if kind == "lstm":
        if not isinstance(args[1], (list, tuple)) or len(args[1]) != 2:
            return None
        x, (h0, c0), params, has_bias, layers, p, train, bidir, batch_first = args
    else:
        if not isinstance(args[2], (list, tuple)):
            return None
        x, h0, params, has_bias, layers, p, train, bidir, batch_first = args
        c0 = None
    return x, h0, c0, list(params), bool(has_bias), layers, p, bool(train), bool(bidir), bool(batch_first)


def _fits(kind, x, h0, c0, params, has_bias, layers, dirs) -> bool:
    """Shapes the ops take (validators.rnn_sequence_static); anything else
    goes to PyTorch's own path and its own errors."""
    if x.dim() != 3 or h0.dim() != 3 or (c0 is not None and c0.dim() != 3):
        return False
    T, B, i = x.shape
    H = h0.shape[2]
    if min(T, B, i, H) < 1 or T > MAX_STEPS:
        return False
    if tuple(h0.shape) != (layers * dirs, B, H) or (c0 is not None and c0.shape != h0.shape):
        return False
    G = (4 if kind == "lstm" else 3) * H
    per = 4 if has_bias else 2
    for k in range(layers * dirs):
        w = params[k * per:(k + 1) * per]
        width = i if k < dirs else H * dirs
        if tuple(w[0].shape) != (G, width) or tuple(w[1].shape) != (G, H):
            return False
        if has_bias and (tuple(w[2].shape) != (G,) or tuple(w[3].shape) != (G,)):
            return False
    return True


def call(sess, func, args, kwargs):
    """The result of torch._VF.lstm/gru through the reflop ops, or
    NotImplemented to take PyTorch's unrolled path."""
    from .tensor import RemoteTensor

    kind = "lstm" if func is LSTM else "gru"
    a = _bind(kind, args, kwargs or {})
    if a is None:
        return NotImplemented
    x, h0, c0, params, has_bias, layers, p, train, bidir, batch_first = a
    dirs = 2 if bidir else 1
    per = 4 if has_bias else 2
    if not isinstance(layers, int) or isinstance(layers, bool) or layers < 1 or len(params) != layers * dirs * per:
        return NotImplemented  # proj_size adds a weight per layer
    if isinstance(p, torch.Tensor) or not isinstance(p, (int, float)):
        return NotImplemented
    ts = [x, h0, *params] + ([c0] if c0 is not None else [])
    if not all(isinstance(t, RemoteTensor) and t._rf_storage.session is sess for t in ts):
        return NotImplemented
    if not all(sess.op_enabled(n) for n in _OPS[kind]):
        return NotImplemented
    if torch.is_autocast_enabled("reflop"):
        # Unrolled, every matmul and cell meets the autocast kernels
        # (autocast.LOWER); this call does not reach the dispatcher, so cast
        # as those kernels would, once.
        from .autocast import _cast

        dt = torch.get_autocast_dtype("reflop")
        x, h0, c0, params = _cast(x, dt), _cast(h0, dt), _cast(c0, dt), _cast(params, dt)
        ts = [x, h0, *params] + ([c0] if c0 is not None else [])
    if x.dtype not in _DTYPES or any(t.dtype != x.dtype for t in ts):
        return NotImplemented
    if batch_first:
        x = x.transpose(0, 1)
    if not _fits(kind, x, h0, c0, params, has_bias, layers, dirs):
        return NotImplemented
    hs, cs = [], []
    for layer in range(layers):
        outs = []
        for d in range(dirs):
            k = layer * dirs + d
            w = params[k * per:(k + 1) * per]
            b_ih, b_hh = (w[2], w[3]) if has_bias else (None, None)
            if kind == "lstm":
                y, hy, cy = _layer(_LSTMLayer, "lstm", (x, h0[k], c0[k], w[0], w[1], b_ih, b_hh), d == 1)
                cs.append(cy)
            else:
                y, hy = _layer(_GRULayer, "gru", (x, h0[k], w[0], w[1], b_ih, b_hh), d == 1)
            outs.append(y)
            hs.append(hy)
        x = outs[0] if dirs == 1 else torch.cat(outs, 2)
        # aten/src/ATen/native/RNN.cpp: dropout between layers, not after the last.
        if p != 0 and train and layer < layers - 1:
            x = torch.dropout(x, p, train)
    out = x.transpose(0, 1) if batch_first else x
    if kind == "lstm":
        return out, torch.stack(hs, 0), torch.stack(cs, 0)
    return out, torch.stack(hs, 0)


def _layer(fn, name, inputs, reverse):
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in inputs):
        return fn.apply(*inputs, reverse)
    outs = op(name)(*inputs, reverse)
    return outs[:3] if name == "lstm" else outs[:2]


class _LSTMLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, h0, c0, w_ih, w_hh, b_ih, b_hh, reverse):
        y, hy, cy, cs, ws = op("lstm")(x, h0, c0, w_ih, w_hh, b_ih, b_hh, reverse)
        ctx.reverse = reverse
        ctx.set_materialize_grads(False)  # unused outputs: None, not recorded zeros
        ctx.save_for_backward(x, h0, c0, w_ih, w_hh, b_ih, b_hh, y, cs, ws)
        return y, hy, cy

    @staticmethod
    def backward(ctx, gy, ghy, gcy):
        x, h0, c0, w_ih, w_hh, b_ih, b_hh, y, cs, ws = ctx.saved_tensors
        if gy is None and ghy is None and gcy is None:
            return (None,) * 8
        inputs = (x, h0, c0, w_ih, w_hh, b_ih, b_hh)
        if torch.is_grad_enabled():
            return (*_recorded_grads("lstm", inputs, (gy, ghy, gcy), ctx.reverse), None)
        dx, dh, dc, dwi, dwh, dbi, dbh = op("lstm_backward")(gy, ghy, gcy, x, h0, c0, w_ih, w_hh, y, cs, ws,
                                                             ctx.reverse)
        if b_ih is None:
            dbi = dbh = None
        return dx, dh, dc, dwi, dwh, dbi, dbh, None


class _GRULayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, h0, w_ih, w_hh, b_ih, b_hh, reverse):
        y, hy, ws = op("gru")(x, h0, w_ih, w_hh, b_ih, b_hh, reverse)
        ctx.reverse = reverse
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, h0, w_ih, w_hh, b_ih, b_hh, y, ws)
        return y, hy

    @staticmethod
    def backward(ctx, gy, ghy):
        x, h0, w_ih, w_hh, b_ih, b_hh, y, ws = ctx.saved_tensors
        if gy is None and ghy is None:
            return (None,) * 7
        inputs = (x, h0, w_ih, w_hh, b_ih, b_hh)
        if torch.is_grad_enabled():
            return (*_recorded_grads("gru", inputs, (gy, ghy), ctx.reverse), None)
        dx, dh, dwi, dwh, dbi, dbh = op("gru_backward")(gy, ghy, x, h0, w_ih, w_hh, y, ws, ctx.reverse)
        if b_ih is None:
            dbi = dbh = None
        return dx, dh, dwi, dwh, dbi, dbh, None


def _unrolled(kind, inputs, reverse):
    """The layer as PyTorch's unrolled path computes it, with recorded ops."""
    if kind == "lstm":
        x, h, c, w_ih, w_hh, b_ih, b_hh = inputs
    else:
        x, h, w_ih, w_hh, b_ih, b_hh = inputs
    T = x.shape[0]
    ys = [None] * T
    for t in (range(T - 1, -1, -1) if reverse else range(T)):
        if kind == "lstm":
            h, c = torch.lstm_cell(x[t], (h, c), w_ih, w_hh, b_ih, b_hh)
        else:
            h = torch.gru_cell(x[t], h, w_ih, w_hh, b_ih, b_hh)
        ys[t] = h
    return (torch.stack(ys), h, c) if kind == "lstm" else (torch.stack(ys), h)


def _recorded_grads(kind, inputs, grads, reverse):
    """create_graph=True: differentiable gradients from the unrolled layer."""
    need = [i for i, t in enumerate(inputs) if t is not None and t.requires_grad]
    with torch.enable_grad():
        outs = _unrolled(kind, inputs, reverse)
        pairs = [(o, g) for o, g in zip(outs, grads) if g is not None]
        got = torch.autograd.grad([o for o, _ in pairs], [inputs[i] for i in need], [g for _, g in pairs],
                                  create_graph=True, allow_unused=True)
    res = [None] * len(inputs)
    for i, g in zip(need, got):
        res[i] = g
    return res


# ---------------------------------------------------------------- meta and CPU reference


def meta(name, a):
    """Output shapes of the ops (the worker's are contiguous, input's dtype)."""
    lstm = name.startswith("lstm")
    backward = name.endswith("_backward")
    x, hx = (a[3], a[4]) if backward and lstm else (a[2], a[3]) if backward else (a[0], a[1])
    T, B, i = x.shape
    H = hx.shape[1]
    G = (4 if lstm else 3) * H

    def e(*shape):
        return x.new_empty(shape)

    if name == "lstm":
        return e(T, B, H), e(B, H), e(B, H), e(T, B, H), e(T, B, G)
    if name == "gru":
        return e(T, B, H), e(B, H), e(T, B, 5 * H)
    if name == "lstm_backward":
        return e(T, B, i), e(B, H), e(B, H), e(G, i), e(G, H), e(G), e(G)
    return e(T, B, i), e(B, H), e(G, i), e(G, H), e(G), e(G)


def _steps(T, reverse):
    return list(range(T - 1, -1, -1)) if reverse else list(range(T))


def _h_before(y, hx, reverse):
    return torch.cat([y[1:], hx[None]], 0) if reverse else torch.cat([hx[None], y[:-1]], 0)


def _ref_lstm(x, h, c, w_ih, w_hh, b_ih=None, b_hh=None, reverse=False):
    T = x.shape[0]
    ys, cs, ws = [None] * T, [None] * T, [None] * T
    for t in _steps(T, reverse):
        g = x[t] @ w_ih.t() + h @ w_hh.t()
        if b_ih is not None:
            g = g + b_ih + b_hh
        i, f, gg, o = g.chunk(4, 1)
        i, f, gg, o = i.sigmoid(), f.sigmoid(), gg.tanh(), o.sigmoid()
        c = f * c + i * gg
        h = o * c.tanh()
        ys[t], cs[t], ws[t] = h, c, torch.cat([i, f, gg, o], 1)
    return torch.stack(ys), h.clone(), c.clone(), torch.stack(cs), torch.stack(ws)


def _ref_lstm_backward(gy, ghy, gcy, x, hx, cx, w_ih, w_hh, y, cs, ws, reverse=False):
    T = x.shape[0]
    order = _steps(T, reverse)[::-1]
    gy = torch.zeros_like(y) if gy is None else gy
    gh = gy[order[0]] + (0 if ghy is None else ghy)
    gc = torch.zeros_like(cx) if gcy is None else gcy
    dg = [None] * T
    for k, t in enumerate(order):
        prev = order[k + 1] if k + 1 < T else None
        cprev = cs[prev] if prev is not None else cx
        i, f, g, o = ws[t].chunk(4, 1)
        tc = cs[t].tanh()
        gc = gc + gh * o * (1 - tc * tc)
        d = torch.cat([gc * g * i * (1 - i), gc * cprev * f * (1 - f), gc * i * (1 - g * g),
                       gh * tc * o * (1 - o)], 1)
        gc = gc * f
        dg[t] = d
        gh = d @ w_hh + (gy[prev] if prev is not None else 0)
    d = torch.stack(dg)
    hb = _h_before(y, hx, reverse)
    db = d.sum((0, 1))
    return (d @ w_ih, gh, gc, torch.einsum("tbg,tbi->gi", d, x), torch.einsum("tbg,tbh->gh", d, hb), db, db.clone())


def _ref_gru(x, h, w_ih, w_hh, b_ih=None, b_hh=None, reverse=False):
    T = x.shape[0]
    ys, ws = [None] * T, [None] * T
    for t in _steps(T, reverse):
        gi, gh = x[t] @ w_ih.t(), h @ w_hh.t()
        if b_ih is not None:
            gi, gh = gi + b_ih, gh + b_hh
        ir, iz, inn = gi.chunk(3, 1)
        hr, hz, hn = gh.chunk(3, 1)
        r, z = (ir + hr).sigmoid(), (iz + hz).sigmoid()
        n = (inn + r * hn).tanh()
        ws[t] = torch.cat([r, z, n, h, hn], 1)
        h = n + z * (h - n)
        ys[t] = h
    return torch.stack(ys), h.clone(), torch.stack(ws)


def _ref_gru_backward(gy, ghy, x, hx, w_ih, w_hh, y, ws, reverse=False):
    T = x.shape[0]
    order = _steps(T, reverse)[::-1]
    gy = torch.zeros_like(y) if gy is None else gy
    gh = gy[order[0]] + (0 if ghy is None else ghy)
    di, dh = [None] * T, [None] * T
    for k, t in enumerate(order):
        prev = order[k + 1] if k + 1 < T else None
        r, z, n, hp, hn = ws[t].chunk(5, 1)
        gin = gh * (1 - z) * (1 - n * n)
        gir = gin * hn * r * (1 - r)
        giz = gh * (hp - n) * z * (1 - z)
        di[t], dh[t] = torch.cat([gir, giz, gin], 1), torch.cat([gir, giz, gin * r], 1)
        gh = gh * z + dh[t] @ w_hh + (gy[prev] if prev is not None else 0)
    di, dh = torch.stack(di), torch.stack(dh)
    hb = _h_before(y, hx, reverse)
    return (di @ w_ih, gh, torch.einsum("tbg,tbi->gi", di, x), torch.einsum("tbg,tbh->gh", dh, hb),
            di.sum((0, 1)), dh.sum((0, 1)))


REFERENCE = {"lstm": _ref_lstm, "lstm_backward": _ref_lstm_backward, "gru": _ref_gru,
             "gru_backward": _ref_gru_backward}
