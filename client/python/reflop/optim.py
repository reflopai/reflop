# SPDX-License-Identifier: Apache-2.0
"""Fused optimizer support: PyTorch's `_fused_*_` kernels become one
functional reflop-native node each (PLAN.md §11.3)."""

from __future__ import annotations

import torch

from .natives import op


def _lr(sess, base, lr):
    """Pick the overload for a learning rate: (overload, lr).

    A one-element float32 reflop tensor goes to the `.tensor_lr` op as is, so
    the step never reads it and stays capturable (GH#190). Anything else
    becomes a float: a CPU tensor is read locally, and a server that predates
    the `.tensor_lr` ops gets one read per step, as before.
    """
    from .tensor import RemoteTensor

    if not isinstance(lr, torch.Tensor):
        return "default", lr
    if (isinstance(lr, RemoteTensor) and lr.numel() == 1 and lr.dtype == torch.float32
            and sess.op_enabled(f"reflop.{base}.tensor_lr")):
        return "tensor_lr", lr
    return "default", float(lr.item())


def fused(sess, func, vals):
    """Functionalize aten._fused_adam(w)_ / _fused_sgd_ / _fused_adagrad_."""
    from .tensor import _assign, _op_name, dispatch

    name = _op_name(func)
    kind, _, overload = name.rpartition(".")
    if overload not in ("default", "tensor_lr"):
        kind = ""
    if kind in ("aten._fused_adam_", "aten._fused_adamw_"):
        params, grads, m, v, mx, steps, lr, b1, b2, wd, eps, ams, mxz, gs, fi = vals
        base = "fused_adamw" if kind == "aten._fused_adamw_" else "fused_adam"
        ov, lr = _lr(sess, base, lr)
        out = dispatch(sess, op(base, ov), tuple([params, grads, m, v, mx, steps, lr, b1, b2, wd, eps, ams, mxz]),
                       {"grad_scale": gs, "found_inf": fi})
        for targets, results in zip((params, m, v, mx, steps), out):
            for t, r in zip(targets, results):
                _assign(sess, t, r)
        return None
    if kind == "aten._fused_sgd_":
        params, grads, mb, wd, mom, lr, damp, nest, mxz, first, gs, fi = vals
        ov, lr = _lr(sess, "fused_sgd", lr)
        out = dispatch(sess, op("fused_sgd", ov), tuple([params, grads, mb, wd, mom, lr, damp, nest, mxz, first]),
                       {"grad_scale": gs, "found_inf": fi})
        for targets, results in zip((params, mb), out):
            for t, r in zip(targets, results):
                _assign(sess, t, r)
        return None
    if kind == "aten._fused_adagrad_":
        params, grads, ss, steps, lr, lrd, wd, eps, mxz, gs, fi = vals
        ov, lr = _lr(sess, "fused_adagrad", lr)
        out = dispatch(sess, op("fused_adagrad", ov), tuple([params, grads, ss, steps, lr, lrd, wd, eps, mxz]),
                       {"grad_scale": gs, "found_inf": fi})
        for targets, results in zip((params, ss, steps), out):
            for t, r in zip(targets, results):
                _assign(sess, t, r)
        return None
    from .trace import UnsupportedOperatorError

    raise UnsupportedOperatorError(f"{name}: unsupported fused optimizer")


def amp(sess, func, vals):
    """GradScaler's in-place kernels → reflop-native functional ops."""
    from .tensor import _assign, _op_name, dispatch

    name = _op_name(func)
    if name == "aten._amp_foreach_non_finite_check_and_unscale_.default":
        grads, found_inf, inv_scale = vals
        new_grads, new_found = dispatch(sess, op("amp_unscale_and_check"), (list(grads), found_inf, inv_scale), {})
        for t, r in zip(grads, new_grads, strict=True):
            _assign(sess, t, r)
        _assign(sess, found_inf, new_found)
        return None
    # _amp_update_scale_(self, growth_tracker, found_inf, growth_factor, backoff_factor, growth_interval)
    scale, tracker, found_inf, gf, bf, gi = vals
    new_scale, new_tracker = dispatch(sess, op("amp_update_scale"), (scale, tracker, found_inf, gf, bf, gi), {})
    _assign(sess, scale, new_scale)
    _assign(sess, tracker, new_tracker)
    return scale
