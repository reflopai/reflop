# SPDX-License-Identifier: Apache-2.0
"""Client registration of reflop-native operators as PyTorch custom ops.

`torch.ops.reflop.<name>` behaves like any aten op: on RemoteTensors it is
recorded in the trace; on meta tensors it infers shapes; on CPU tensors it
runs a reference implementation (used by local fallback and tests).
"""

from __future__ import annotations

import torch

from . import _opset_generated as opset

_lib: torch.library.Library | None = None


# Schema strings must match opset/v1/opset.yaml exactly.
_TEXT = {
    "dataset_gather": "dataset_gather(Tensor dataset, Tensor indices) -> Tensor",
    "bounds_check": "bounds_check(Tensor index, int size, int? sentinel=None) -> Tensor",
    "nonzero_count": "nonzero_count(Tensor self) -> Tensor",
    "bincount_size": "bincount_size(Tensor self, int minlength=0) -> Tensor",
    "bincount_static": "bincount_static(Tensor self, Tensor? weights, int size) -> Tensor",
    "guard": "guard(Tensor self, Tensor expected) -> Tensor",
    "mask_count": "mask_count(Tensor mask) -> Tensor",
    "randperm_seeded": "randperm_seeded(int n, int seed, ScalarType dtype=long) -> Tensor",
    "fused_adam": "fused_adam(Tensor[] params, Tensor[] grads, Tensor[] exp_avgs, Tensor[] exp_avg_sqs, "
                  "Tensor[] max_exp_avg_sqs, Tensor[] state_steps, float lr, float beta1, float beta2, "
                  "float weight_decay, float eps, bool amsgrad, bool maximize, Tensor? grad_scale=None, "
                  "Tensor? found_inf=None) -> (Tensor[], Tensor[], Tensor[], Tensor[], Tensor[])",
    "fused_adamw": "fused_adamw(Tensor[] params, Tensor[] grads, Tensor[] exp_avgs, Tensor[] exp_avg_sqs, "
                   "Tensor[] max_exp_avg_sqs, Tensor[] state_steps, float lr, float beta1, float beta2, "
                   "float weight_decay, float eps, bool amsgrad, bool maximize, Tensor? grad_scale=None, "
                   "Tensor? found_inf=None) -> (Tensor[], Tensor[], Tensor[], Tensor[], Tensor[])",
    "fused_sgd": "fused_sgd(Tensor[] params, Tensor[] grads, Tensor[] momentum_buffers, float weight_decay, "
                 "float momentum, float lr, float dampening, bool nesterov, bool maximize, bool is_first_step, "
                 "Tensor? grad_scale=None, Tensor? found_inf=None) -> (Tensor[], Tensor[])",
    "fused_adagrad": "fused_adagrad(Tensor[] params, Tensor[] grads, Tensor[] state_sums, Tensor[] state_steps, "
                     "float lr, float lr_decay, float weight_decay, float eps, bool maximize, "
                     "Tensor? grad_scale=None, Tensor? found_inf=None) -> (Tensor[], Tensor[], Tensor[])",
    "fused_adam.tensor_lr": "fused_adam.tensor_lr(Tensor[] params, Tensor[] grads, Tensor[] exp_avgs, "
                            "Tensor[] exp_avg_sqs, Tensor[] max_exp_avg_sqs, Tensor[] state_steps, Tensor lr, "
                            "float beta1, float beta2, float weight_decay, float eps, bool amsgrad, bool maximize, "
                            "Tensor? grad_scale=None, Tensor? found_inf=None) "
                            "-> (Tensor[], Tensor[], Tensor[], Tensor[], Tensor[])",
    "fused_adamw.tensor_lr": "fused_adamw.tensor_lr(Tensor[] params, Tensor[] grads, Tensor[] exp_avgs, "
                             "Tensor[] exp_avg_sqs, Tensor[] max_exp_avg_sqs, Tensor[] state_steps, Tensor lr, "
                             "float beta1, float beta2, float weight_decay, float eps, bool amsgrad, bool maximize, "
                             "Tensor? grad_scale=None, Tensor? found_inf=None) "
                             "-> (Tensor[], Tensor[], Tensor[], Tensor[], Tensor[])",
    "fused_sgd.tensor_lr": "fused_sgd.tensor_lr(Tensor[] params, Tensor[] grads, Tensor[] momentum_buffers, "
                           "float weight_decay, float momentum, Tensor lr, float dampening, bool nesterov, "
                           "bool maximize, bool is_first_step, Tensor? grad_scale=None, Tensor? found_inf=None) "
                           "-> (Tensor[], Tensor[])",
    "fused_adagrad.tensor_lr": "fused_adagrad.tensor_lr(Tensor[] params, Tensor[] grads, Tensor[] state_sums, "
                               "Tensor[] state_steps, Tensor lr, float lr_decay, float weight_decay, float eps, "
                               "bool maximize, Tensor? grad_scale=None, Tensor? found_inf=None) "
                               "-> (Tensor[], Tensor[], Tensor[])",
    "amp_unscale_and_check": "amp_unscale_and_check(Tensor[] grads, Tensor found_inf, Tensor inv_scale) "
                             "-> (Tensor[], Tensor)",
    "amp_update_scale": "amp_update_scale(Tensor scale, Tensor growth_tracker, Tensor found_inf, "
                        "float growth_factor, float backoff_factor, int growth_interval) -> (Tensor, Tensor)",
    "sdpa": "sdpa(Tensor query, Tensor key, Tensor value, bool is_causal=False, float? scale=None) -> Tensor",
    "sdpa_backward": "sdpa_backward(Tensor grad_out, Tensor query, Tensor key, Tensor value, bool is_causal=False, "
                     "float? scale=None) -> (Tensor, Tensor, Tensor)",
    "lstm": "lstm(Tensor input, Tensor hx, Tensor cx, Tensor w_ih, Tensor w_hh, Tensor? b_ih=None, Tensor? b_hh=None, "
            "bool reverse=False) -> (Tensor, Tensor, Tensor, Tensor, Tensor)",
    "lstm_backward": "lstm_backward(Tensor? grad_output, Tensor? grad_hy, Tensor? grad_cy, Tensor input, Tensor hx, "
                     "Tensor cx, Tensor w_ih, Tensor w_hh, Tensor output, Tensor cs, Tensor workspace, "
                     "bool reverse=False) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
    "gru": "gru(Tensor input, Tensor hx, Tensor w_ih, Tensor w_hh, Tensor? b_ih=None, Tensor? b_hh=None, "
           "bool reverse=False) -> (Tensor, Tensor, Tensor)",
    "gru_backward": "gru_backward(Tensor? grad_output, Tensor? grad_hy, Tensor input, Tensor hx, Tensor w_ih, "
                    "Tensor w_hh, Tensor output, Tensor workspace, bool reverse=False) "
                    "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
    "lstm_stack": "lstm_stack(Tensor input, Tensor hx, Tensor cx, Tensor[] weights, bool has_biases, float "
                  "dropout, Tensor[] masks) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
    "lstm_stack_backward": "lstm_stack_backward(Tensor? grad_output, Tensor? grad_hy, Tensor? grad_cy, Tensor input, Tensor "
                           "hx, Tensor cx, Tensor[] weights, bool has_biases, float dropout, Tensor[] masks, Tensor output, "
                           "Tensor ys, Tensor cs, Tensor workspace) -> (Tensor, Tensor, Tensor, Tensor[])",
    "gru_stack": "gru_stack(Tensor input, Tensor hx, Tensor[] weights, bool has_biases, float dropout, Tensor[] "
                 "masks) -> (Tensor, Tensor, Tensor, Tensor)",
    "gru_stack_backward": "gru_stack_backward(Tensor? grad_output, Tensor? grad_hy, Tensor input, Tensor hx, Tensor[] "
                          "weights, bool has_biases, float dropout, Tensor[] masks, Tensor output, Tensor ys, Tensor "
                          "workspace) -> (Tensor, Tensor, Tensor[])",
    "lstm_bidir": "lstm_bidir(Tensor input, Tensor hx, Tensor cx, Tensor[] weights, bool has_biases) -> (Tensor, "
                  "Tensor, Tensor, Tensor, Tensor)",
    "lstm_bidir_backward": "lstm_bidir_backward(Tensor? grad_output, Tensor? grad_hy, Tensor? grad_cy, Tensor input, "
                           "Tensor hx, Tensor cx, Tensor[] weights, bool has_biases, Tensor output, Tensor cs, "
                           "Tensor workspace) -> (Tensor, Tensor, Tensor, Tensor[])",
    "gru_bidir": "gru_bidir(Tensor input, Tensor hx, Tensor[] weights, bool has_biases) -> (Tensor, Tensor, Tensor)",
    "gru_bidir_backward": "gru_bidir_backward(Tensor? grad_output, Tensor? grad_hy, Tensor input, Tensor hx, "
                          "Tensor[] weights, bool has_biases, Tensor output, Tensor workspace) "
                          "-> (Tensor, Tensor, Tensor[])",
}

_RNN = ("lstm", "lstm_backward", "gru", "gru_backward", "lstm_stack", "lstm_stack_backward", "gru_stack",
        "gru_stack_backward", "lstm_bidir", "lstm_bidir_backward", "gru_bidir", "gru_bidir_backward")


def _likes(ts):
    return [torch.empty_like(t) for t in ts]


def _meta_impl(name):
    name = name.split(".")[0]  # an overload shares its base's meta

    def f(*a, **k):
        if name == "dataset_gather":
            ds, idx = a
            return ds.new_empty((idx.shape[0], *ds.shape[1:]))
        if name in ("bounds_check", "guard"):
            return torch.empty_like(a[0])
        if name in ("nonzero_count", "mask_count", "bincount_size"):
            return a[0].new_empty((), dtype=torch.int64)
        if name == "bincount_static":
            t, w, size = a
            dt = torch.int64 if w is None or t.numel() == 0 else \
                torch.float32 if w.dtype == torch.float32 else torch.float64
            return t.new_empty((size,), dtype=dt)
        if name == "randperm_seeded":
            dt = a[2] if len(a) > 2 else k.get("dtype", torch.int64)
            return torch.empty((a[0],), dtype=dt, device="meta")
        if name in ("fused_adam", "fused_adamw"):
            return tuple(_likes(a[i]) for i in (0, 2, 3, 4, 5))
        if name == "fused_sgd":
            return _likes(a[0]), _likes(a[2])
        if name == "fused_adagrad":
            return _likes(a[0]), _likes(a[2]), _likes(a[3])
        if name == "amp_unscale_and_check":
            return _likes(a[0]), torch.empty_like(a[1])
        if name == "amp_update_scale":
            return torch.empty_like(a[0]), torch.empty_like(a[1])
        # The worker returns contiguous results (natives.py there).
        if name == "sdpa":
            q, v = a[0], a[2]
            return q.new_empty((*q.shape[:-1], v.shape[-1]))
        if name == "sdpa_backward":
            return tuple(t.new_empty(t.shape) for t in a[1:4])
        if name in _RNN:
            from . import rnn

            return rnn.meta(name, a)
        raise NotImplementedError(name)
    return f


def _cpu_impl(name):
    name = name.split(".")[0]

    def f(*a, **k):
        if name == "dataset_gather":
            return a[0].index_select(0, a[1].long())
        if name == "bounds_check":
            idx, size = a[0], a[1]
            sentinel = a[2] if len(a) > 2 else k.get("sentinel")
            ok = (idx >= 0) & (idx < size)
            if sentinel is not None:
                ok |= idx == sentinel
            if not bool(ok.all()):
                raise IndexError("index out of bounds")
            return idx.clone()
        if name == "guard":
            v, e = a[0], a[1]
            if not torch.equal(v.reshape(-1).contiguous().view(torch.uint8),
                               e.reshape(-1).contiguous().view(torch.uint8)):
                raise RuntimeError("reflop.guard: the value differs from the recorded one")
            return v.clone()
        if name == "nonzero_count":
            return torch.count_nonzero(a[0]).to(torch.int64)
        if name == "mask_count":
            return a[0].to(torch.bool).sum(dtype=torch.int64)
        if name == "bincount_size":
            t, minlength = a[0], (a[1] if len(a) > 1 else k.get("minlength", 0))
            return torch.tensor(max(int(t.max()) + 1 if t.numel() else 0, minlength), dtype=torch.int64)
        if name == "bincount_static":
            t, w, size = a
            out = torch.bincount(t, w, minlength=size)
            if out.shape[0] != size:
                raise IndexError("bincount value out of bounds")
            return out
        if name == "randperm_seeded":
            g = torch.Generator().manual_seed(a[1])
            return torch.randperm(a[0], generator=g, dtype=a[2] if len(a) > 2 else torch.int64)
        if name in ("fused_adam", "fused_adamw"):
            p, g, m, v, mx, st = [list(x) for x in a[:6]]
            p, m, v, mx, st = ([t.clone() for t in x] for x in (p, m, v, mx, st))
            fn = torch._fused_adamw_ if name == "fused_adamw" else torch._fused_adam_
            lr, b1, b2, wd, eps, ams, mxz = a[6:13]
            if p:
                fn(p, g, m, v, mx, st, lr=lr, beta1=b1, beta2=b2, weight_decay=wd, eps=eps, amsgrad=ams,
                   maximize=mxz, grad_scale=k.get("grad_scale"), found_inf=k.get("found_inf"))
            return p, m, v, mx, st
        if name == "amp_unscale_and_check":
            g = [t.clone() for t in a[0]]
            fi = a[1].clone()
            torch._amp_foreach_non_finite_check_and_unscale_(g, fi, a[2])
            return g, fi
        if name == "amp_update_scale":
            sc, tr = a[0].clone(), a[1].clone()
            torch._amp_update_scale_(sc, tr, a[2], a[3], a[4], a[5])
            return sc, tr
        if name in ("sdpa", "sdpa_backward"):
            from . import attention

            n = 4 if name == "sdpa_backward" else 3
            rest = list(a[n:]) + [k.get("is_causal", False), k.get("scale")][len(a) - n:]
            f = attention.reference_backward if name == "sdpa_backward" else attention.reference
            return f(*a[:n], *rest[:2])
        if name in _RNN:
            from . import rnn

            return rnn.REFERENCE[name](*a, **k)
        raise NotImplementedError(f"reflop::{name} has no CPU reference implementation")
    return f


def register() -> None:
    global _lib
    if _lib is not None:
        return
    _lib = torch.library.Library("reflop", "DEF")
    for name, text in _TEXT.items():
        if f"reflop.{name}" not in opset.OPS and f"reflop.{name}.default" not in opset.OPS:
            continue
        _lib.define(text)
        _lib.impl(name, _meta_impl(name), "Meta")
        _lib.impl(name, _cpu_impl(name), "CPU")


def op(name: str, overload: str = "default"):
    register()
    return getattr(getattr(torch.ops.reflop, name), overload)

