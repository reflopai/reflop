# SPDX-License-Identifier: Apache-2.0
"""outmeta.py against the kernels (#25 E, GH#123): for each op it fixes up,
the meta output after fixup() has the dtype, shape and strides of every
output that the CPU and CUDA kernels return. E3 rejects an execute whose
consumed outputs differ from V4's metas, E1 rejects a handle bound with
metas other than the worker's, and a layout V4 did not predict costs a copy
or an error (ADR-088), so a wrong rule here breaks real programs."""

from __future__ import annotations

import pytest
import torch
from reflop_worker import outmeta

A = torch.ops.aten
f16, f32, f64, i32, i64 = torch.float16, torch.float32, torch.float64, torch.int32, torch.int64
bf16 = torch.bfloat16


def T(*shape, dt=f32):
    g = torch.Generator().manual_seed(len(shape) * 7 + 1)
    if dt.is_floating_point:
        return torch.randn(shape, generator=g).to(dt)
    return torch.randint(0, 3, shape, generator=g, dtype=dt)


def P(*shape, dt=f32):  # in (0, 1), for BCE
    return T(*shape, dt=dt).sigmoid()


def _ebag(mode, padding_idx=-1, psw=False, ilo=False, it=i64, ot=i64, wdt=f32):
    w = T(10, 5, dt=wdt)
    idx = torch.tensor([1, 2, 4, 5, 4, 3, 2, 9], dtype=it)
    off = torch.tensor([0, 2, 4, 6] if ilo else [0, 2, 4], dtype=ot)
    return (A._embedding_bag.default, [w, idx, off, False, mode, False, T(8) if psw else None, ilo, padding_idx])


def _bn(op, *rest, x=f32, p=None, rm=f32):
    w = None if p is None else T(3, dt=p)
    return (op, [T(2, 3, 4, dt=x), w, w, T(3, dt=rm), (T(3).abs() + 0.5).to(rm), *rest])


def _bn_bw(x, p, sv, mask, train=True, rm=None):
    rm = p if rm is None else rm
    w = None if p is None else T(3, dt=p)
    r = None if rm is None else T(3, dt=rm)
    return (A.native_batch_norm_backward.default,
            [T(2, 3, 4, dt=x), T(2, 3, 4, dt=x), w, r, None if r is None else r.abs() + 0.5, T(3, dt=sv),
             (T(3).abs() + 0.5).to(sv), train, 1e-5, mask])


def _gn_bw(x, st, p, mask=(True, True, True)):
    return (A.native_group_norm_backward.default,
            [T(2, 4, 3, dt=x), T(2, 4, 3, dt=x), T(2, 2, dt=st), (T(2, 2).abs() + 0.5).to(st),
             None if p is None else T(4, dt=p), 2, 4, 3, 2, list(mask)])


def CL(*shape, dt=f32):
    """T in channels_last (4-d) or channels_last_3d (5-d)."""
    return T(*shape, dt=dt).contiguous(memory_format=torch.channels_last if len(shape) == 4 else torch.channels_last_3d)


def _conv(x, w, transposed=False, groups=1, stride=1):
    k = w.dim() - 2
    return (A.convolution.default, [x, w, None, [stride] * k, [1] * k, [1] * k, transposed, [0] * k, groups])


def _conv_bw(g, x, w, transposed=False, mask=(True, True, True)):
    k = w.dim() - 2
    return (A.convolution_backward.default,
            [g, x, w, [w.shape[1] if transposed else w.shape[0]], [1] * k, [1] * k, [1] * k, transposed, [0] * k, 1,
             list(mask)])


def _bn_bw_4d(x, g, train):
    return (A.native_batch_norm_backward.default,
            [g, x, T(3), T(3), T(3).abs() + 0.5, T(3), T(3).abs() + 0.5, train, 1e-5, [True, True, True]])


CPU, CUDA = ("cpu",), ("cuda",)


class View:
    """An argument passed as a view of a tensor, on each device and on meta."""

    def __init__(self, base, view):
        self.base, self.view = base, view


def _sliced(*shape):
    return View(T(shape[0] * 2, *shape[1:]), lambda t: t[::2])


def _expanded(*shape):
    return View(T(1, *shape[1:]), lambda t: t.expand(*shape))


CASES = {
    "huber f32,f64": (A.huber_loss.default, [T(3, 4), T(3, 4, dt=f64), 1, 1.0]),
    "huber f32,f64 none": (A.huber_loss.default, [T(3, 4), T(3, 4, dt=f64), 0, 1.0]),
    "huber f64,f32": (A.huber_loss.default, [T(3, 4, dt=f64), T(3, 4), 1, 1.0]),
    "soft_margin f32,f64": (A.soft_margin_loss.default, [T(3, 4), T(3, 4, dt=f64), 1]),
    "soft_margin f32,f64 none": (A.soft_margin_loss.default, [T(3, 4), T(3, 4, dt=f64), 0]),
    "soft_margin_bw f32,f64": (A.soft_margin_loss_backward.default, [T(), T(3, 4), T(3, 4, dt=f64), 1]),
    "soft_margin_bw grad f64": (A.soft_margin_loss_backward.default, [T(dt=f64), T(3, 4), T(3, 4), 1]),
    "mse_bw f32,f64": (A.mse_loss_backward.default, [T(), T(3, 4), T(3, 4, dt=f64), 1]),
    "mse_bw grad f64": (A.mse_loss_backward.default, [T(dt=f64), T(3, 4), T(3, 4), 1]),
    "mse_bw grad f64 none": (A.mse_loss_backward.default, [T(3, 4, dt=f64), T(3, 4), T(3, 4), 0]),
    "smooth_l1_bw f32,f64": (A.smooth_l1_loss_backward.default, [T(), T(3, 4), T(3, 4, dt=f64), 1, 1.0]),
    "smooth_l1_bw grad f64": (A.smooth_l1_loss_backward.default, [T(dt=f64), T(3, 4), T(3, 4), 1, 1.0]),
    "bce weight f64": (A.binary_cross_entropy.default, [P(3, 4), P(3, 4), T(3, 4, dt=f64), 1]),
    "bce weight f64 none": (A.binary_cross_entropy.default, [P(3, 4), P(3, 4), T(3, 4, dt=f64), 0]),
    "bce_bw weight f64": (A.binary_cross_entropy_backward.default, [T(), P(3, 4), P(3, 4), T(3, 4, dt=f64), 1]),
    # these already match their meta kernels; kept so a PyTorch change shows
    "mse f32,f64": (A.mse_loss.default, [T(3, 4), T(3, 4, dt=f64), 1]),
    "smooth_l1 f32,f64": (A.smooth_l1_loss.default, [T(3, 4), T(3, 4, dt=f64), 1, 1.0]),
    "bce_logits target f64": (A.binary_cross_entropy_with_logits.default, [T(3, 4), T(3, 4, dt=f64), None, None, 1]),
    "bce_logits pos_weight f64": (A.binary_cross_entropy_with_logits.default,
                                  [T(3, 4), T(3, 4), None, T(4, dt=f64), 0]),
    **{f"addmv mat {m} self {x} beta {b}": (A.addmv.default, [T(*x), T(*m), T(m[1]), {"beta": b}])
       for m in ((3, 0), (0, 4), (0, 0), (1, 0), (3, 4)) for x in ((), (1,), (m[0],)) for b in (0, 2)},
    "mish_bw f64,f32": (A.mish_backward.default, [T(3, 4, dt=f64), T(3, 4)]),
    "mish_bw f32,f64": (A.mish_backward.default, [T(3, 4), T(3, 4, dt=f64)]),
    "mish_bw 0-d f64,f32": (A.mish_backward.default, [T(dt=f64), T(3, 4)]),
    "threshold_bw i32,f32": (A.threshold_backward.default, [T(3, 4, dt=i32), T(3, 4), 0.0]),
    "threshold_bw f32,f64": (A.threshold_backward.default, [T(3, 4), T(3, 4, dt=f64), 0.0]),
    "threshold_bw f32,0-d f64": (A.threshold_backward.default, [T(3, 4), T(dt=f64), 0.0]),
    "threshold_bw 0-d f64,f32": (A.threshold_backward.default, [T(dt=f64), T(3, 4), 0.0]),
    "threshold_bw f16,f32": (A.threshold_backward.default, [T(3, 4, dt=f16), T(3, 4), 0.0]),
    "log_sigmoid_forward": (A.log_sigmoid_forward.default, [T(3, 4)]),
    "log_sigmoid_forward f16": (A.log_sigmoid_forward.default, [T(3, 4, dt=f16)]),
    "prelu_bw weight of higher rank": (A._prelu_kernel_backward.default, [T(3, 4), T(3, 4), T(1, 3, 4)]),
    "prelu_bw weight broadcast": (A._prelu_kernel_backward.default, [T(2, 3, 4), T(2, 3, 4), T(3, 1)]),
    "bn eval": _bn(A.native_batch_norm.default, False, 0.1, 1e-5),
    "bn train": _bn(A.native_batch_norm.default, True, 0.1, 1e-5),
    "bn legit eval": _bn(A._native_batch_norm_legit.default, False, 0.1, 1e-5),
    "bn legit_no_training": _bn(A._native_batch_norm_legit_no_training.default, 0.1, 1e-5),
    "bn legit_functional eval": _bn(A._native_batch_norm_legit_functional.default, False, 0.1, 1e-5),
    "bn legit_functional train": _bn(A._native_batch_norm_legit_functional.default, True, 0.1, 1e-5),
    "bn f16 train": _bn(A.native_batch_norm.default, True, 0.1, 1e-5, x=f16, rm=f16),
    "bn f16 eval": _bn(A.native_batch_norm.default, False, 0.1, 1e-5, x=f16, rm=f16),
    "bn f16 f32 params train": _bn(A.native_batch_norm.default, True, 0.1, 1e-5, x=f16, p=f32),
    "bn bf16 eval": _bn(A.native_batch_norm.default, False, 0.1, 1e-5, x=torch.bfloat16, p=torch.bfloat16,
                        rm=torch.bfloat16),
    "bn legit_functional f16 train": _bn(A._native_batch_norm_legit_functional.default, True, 0.1, 1e-5, x=f16,
                                         p=f16, rm=f16),
    "bn legit_functional f64 f32 stats": _bn(A._native_batch_norm_legit_functional.default, True, 0.1, 1e-5,
                                             x=f64, p=f64) + (CUDA,),
    "bn no_stats": (A._native_batch_norm_legit.no_stats, [T(2, 3, 4), None, None, True, 0.1, 1e-5]),
    "bn no_stats f16": (A._native_batch_norm_legit.no_stats, [T(2, 3, 4, dt=f16), None, None, True, 0.1, 1e-5]),
    "bn_bw": _bn_bw(f32, f32, f32, [True, True, True]),
    "bn_bw no grad_input": _bn_bw(f32, f32, f32, [False, True, True]),
    "bn_bw eval no grad_input": _bn_bw(f32, f32, f32, [False, True, True], train=False),
    "bn_bw f16 f32 params": _bn_bw(f16, f32, f32, [True, True, True]),
    "bn_bw f16 f32 params no grad_input": _bn_bw(f16, f32, f32, [False, True, False]),
    # the CPU forward saves float16 statistics, CUDA's float32
    "bn_bw f16": _bn_bw(f16, f16, f16, [True, True, True]) + (CPU,),
    "bn_bw f16 no weight": _bn_bw(f16, None, f32, [False, True, True]) + (CPU,),
    "bn_bw f16 no weight cuda": _bn_bw(f16, None, f32, [True, False, False]) + (CUDA,),
    "log_sigmoid_bw": (A.log_sigmoid_backward.default, [T(3, 4), T(3, 4), T(3, 4)]),
    "log_sigmoid_bw broadcast": (A.log_sigmoid_backward.default, [T(1, 4), T(3, 4), T(3, 4)]),
    # the buffer CUDA's forward returns
    "log_sigmoid_bw empty buffer": (A.log_sigmoid_backward.default, [T(3, 4), T(3, 4), T(0)], CUDA),
    "ln f16": (A.native_layer_norm.default, [T(2, 3, 4, dt=f16), [4], None, None, 1e-5]),
    "ln bf16": (A.native_layer_norm.default, [T(2, 3, 4, dt=torch.bfloat16), [4], T(4, dt=torch.bfloat16),
                                              T(4, dt=torch.bfloat16), 1e-5]),
    "ln f16 f32 params": (A.native_layer_norm.default, [T(2, 3, 4, dt=f16), [4], T(4), T(4), 1e-5], CPU),
    "gn f16": (A.native_group_norm.default, [T(2, 4, 3, dt=f16), None, None, 2, 4, 3, 2, 1e-5]),
    "gn f16 f32 params": (A.native_group_norm.default, [T(2, 4, 3, dt=f16), T(4), T(4), 2, 4, 3, 2, 1e-5], CPU),
    "gn_bw f16": _gn_bw(f16, f16, f16),
    "gn_bw f16 no weight": _gn_bw(f16, f16, None),
    "gn_bw f16 f32 params": _gn_bw(f16, f32, f32) + (CPU,),
    "gn_bw f16 f32 params no grad_input": _gn_bw(f16, f32, f32, (False, True, True)) + (CPU,),
    "pixel_unshuffle empty width": (A.pixel_unshuffle.default, [T(1, 2, 4, 0), 2]),
    "pixel_unshuffle empty batch": (A.pixel_unshuffle.default, [T(0, 2, 4, 4), 2]),
    "pixel_unshuffle": (A.pixel_unshuffle.default, [T(1, 2, 4, 4), 2]),
    "pixel_shuffle empty": (A.pixel_shuffle.default, [T(1, 4, 2, 0), 2]),
    "ebag f64 weight": _ebag(0, wdt=f64),
    "ebag f16 weight": _ebag(0, wdt=f16),
    "softmax_bw f32 grad of half": (A._softmax_backward_data.default, [T(3, 4), T(3, 4), 1, f16]) + (CUDA,),
    "softmax_bw f64 grad of f32": (A._softmax_backward_data.default, [T(3, 4, dt=f64), T(3, 4, dt=f64), 1, f32]) + (CPU,),
    "log_softmax_bw f32 grad of half": (A._log_softmax_backward_data.default, [T(3, 4), T(3, 4), 1, f16]) + (CUDA,),
    "dropout empty": (A.native_dropout.default, [T(0, 3), 0.5, True]),
    "dropout": (A.native_dropout.default, [T(3, 4), 0.5, True]),
    "dropout eval sliced": (A.native_dropout.default, [_sliced(3, 4), 0.5, False]),
    "dropout eval expanded": (A.native_dropout.default, [_expanded(3, 4), 0.5, False]),
    "dropout sliced": (A.native_dropout.default, [_sliced(3, 4), 0.5, True]),
    "uniform sliced": (A.uniform.default, [_sliced(3, 4), 0.0, 1.0]),
    "uniform expanded": (A.uniform.default, [_expanded(3, 4), 0.0, 1.0]),
    "dropout_bw int grad": (A.native_dropout_backward.default, [T(3, 4, dt=i64), T(3, 4) > 0, 2.0]) + (CPU,),
    "dropout_bw f32": (A.native_dropout_backward.default, [T(3, 4), T(3, 4) > 0, 2.0]),
    "randperm": (A.randperm.default, [5, {"device": "device"}]),
    "randperm int32": (A.randperm.default, [5, {"dtype": i32, "device": "device"}]),
    "pow bool,bool": (A.pow.Tensor_Scalar, [T(3) > 0, False]),
    "pow bool,int": (A.pow.Tensor_Scalar, [T(3) > 0, 1]),
    "pow i64,bool": (A.pow.Tensor_Scalar, [T(3, dt=i64), True]),
    "foreach_pow bool,bool": (A._foreach_pow.Scalar, [[T(3) > 0, T(2)], True]),
    "foreach_pow bool,int": (A._foreach_pow.Scalar, [[T(3) > 0], 2]),
    "foreach_pow list bool,bool": (A._foreach_pow.ScalarList, [[T(3) > 0, T(3) > 0, T(2)], [True, 2, False]]),
    # Layouts (GH#123): channels_last convolutions keep channels_last ...
    "conv2d cl input": _conv(CL(2, 4, 6, 6), T(3, 4, 3, 3)),
    "conv2d cl weight": _conv(T(2, 4, 6, 6), CL(3, 4, 3, 3)),
    "conv2d cl bf16": _conv(CL(2, 4, 6, 6, dt=torch.bfloat16), CL(3, 4, 3, 3, dt=torch.bfloat16)),
    "conv2d cl f64": _conv(CL(2, 4, 6, 6, dt=f64), CL(3, 4, 3, 3, dt=f64)),
    # bfloat16 before sm_80: native CUDA kernels, contiguous, except
    # depthwise, which stays on cuDNN (GH#237)
    "conv2d cl bf16 input": _conv(CL(2, 4, 6, 6, dt=bf16), T(3, 4, 3, 3, dt=bf16)),
    "conv2d cl bf16 transposed": _conv(CL(2, 4, 6, 6, dt=bf16), T(4, 3, 3, 3, dt=bf16), transposed=True, stride=2),
    "conv2d cl bf16 depthwise": _conv(CL(2, 4, 6, 6, dt=bf16), T(8, 1, 3, 3, dt=bf16), groups=4),
    "conv2d cl bf16 groups": _conv(CL(2, 4, 6, 6, dt=bf16), T(6, 2, 3, 3, dt=bf16), groups=2),
    "conv3d cl bf16": _conv(CL(2, 4, 5, 5, 5, dt=bf16), T(3, 4, 3, 3, 3, dt=bf16)),
    "conv_bw cl bf16": _conv_bw(T(2, 3, 6, 6, dt=bf16), CL(2, 4, 6, 6, dt=bf16), T(3, 4, 3, 3, dt=bf16)),
    "conv_bw cl bf16 transposed": _conv_bw(T(2, 3, 6, 6, dt=bf16), CL(2, 4, 6, 6, dt=bf16), T(4, 3, 3, 3, dt=bf16),
                                           transposed=True),
    "conv2d cl transposed": _conv(CL(2, 4, 6, 6), T(4, 3, 3, 3), transposed=True, stride=2),
    "conv2d cl groups": _conv(CL(2, 4, 6, 6), T(8, 1, 3, 3), groups=4),
    "conv2d cl one channel": _conv(CL(2, 1, 6, 6), CL(3, 1, 3, 3)),
    "conv2d contiguous": _conv(T(2, 4, 6, 6), T(3, 4, 3, 3)),
    "conv3d cl batch": _conv(CL(2, 4, 5, 5, 5), T(3, 4, 3, 3, 3)),
    # ... except mkldnn's size heuristic picks the native CPU kernel
    "conv3d cl small": _conv(CL(1, 4, 5, 5, 5), T(3, 4, 3, 3, 3)),
    "conv3d cl f16": _conv(CL(2, 4, 5, 5, 5, dt=f16), T(3, 4, 3, 3, 3, dt=f16)),
    "conv_bw cl": _conv_bw(T(2, 3, 6, 6), CL(2, 4, 6, 6), T(3, 4, 3, 3)),
    "conv_bw cl grad only": _conv_bw(CL(2, 3, 6, 6), T(2, 4, 6, 6), CL(3, 4, 3, 3), mask=(False, True, False)),
    "conv_bw cl transposed": _conv_bw(T(2, 3, 6, 6), CL(2, 4, 6, 6), T(4, 3, 3, 3), transposed=True),
    # cuDNN's grad_weight follows input's channels-last copy, here contiguous
    "conv_bw cl 1x1 input": _conv_bw(T(2, 3, 1, 1), T(2, 4, 1, 1), CL(3, 4, 3, 3)),
    "conv_bw cl one channel transposed": _conv_bw(T(2, 3, 6, 6), T(2, 1, 6, 6), CL(1, 3, 3, 3), transposed=True),
    # GH#340: a [2, 8, 1, 1] weight with channels-last strides is contiguous
    # too, and gives a channels-last output; with a channels-last
    # grad_output PyTorch 2.11's meta kernel gave channels-last gradients
    # where the CPU kernel's are contiguous, which differ only in the
    # strides of size-1 dims, which _layout compares for convolutions.
    "conv2d 1x1 weight cl": _conv(T(2, 8, 4, 4), T(2, 8, 1, 1).to(memory_format=torch.channels_last)),
    "conv_bw cl grad 1x1 weight": _conv_bw(CL(2, 2, 6, 6), T(2, 8, 4, 4), T(2, 8, 1, 1)),
    "bn_bw cl train": _bn_bw_4d(CL(2, 3, 4, 4), T(2, 3, 4, 4), True),
    "bn_bw cl eval": _bn_bw_4d(CL(2, 3, 4, 4), CL(2, 3, 4, 4), False),
    "hardswish_bw cl grad": (A.hardswish_backward.default, [CL(2, 3, 4, 4), T(2, 3, 4, 4)]),
    "hardswish_bw transposed": (A.hardswish_backward.default, [T(4, 3).mT, T(4, 3).mT]),
    "reflection_pad2d cl": (A.reflection_pad2d.default, [CL(2, 3, 4, 4), [1, 1, 2, 2]]),
    "reflection_pad3d cl": (A.reflection_pad3d.default, [CL(2, 3, 4, 4, 4), [1, 1, 1, 1, 1, 1]]),
    "replication_pad2d cl": (A.replication_pad2d.default, [CL(2, 3, 4, 4), [1, 1, 2, 2]]),
    "replication_pad3d cl": (A.replication_pad3d.default, [CL(2, 3, 4, 4, 4), [1, 1, 1, 1, 1, 1]]),
    "channel_shuffle cl": (A.channel_shuffle.default, [CL(2, 4, 3, 3), 2]),
    "max_unpool2d cl": (A.max_unpool2d.default, [CL(2, 3, 4, 4), torch.zeros(2, 3, 4, 4, dtype=i64), [8, 8]]),
    "pixel_unshuffle cl": (A.pixel_unshuffle.default, [CL(2, 4, 4, 4), 2]),
    # ... and with contiguous inputs, LAPACK, nonzero_static and MKL's FFT
    "svd": (A._linalg_svd.default, [T(2, 3, 3, dt=f64), False, True]),
    "svd full wide": (A._linalg_svd.default, [T(2, 4, dt=f64), True, True]),
    "svd values": (A._linalg_svd.default, [T(3, 3, dt=f64), False, False]),
    "nonzero_static": (A.nonzero_static.default, [T(3, 4) > 0, {"size": 5}]),
    "nonzero_static padded": (A.nonzero_static.default, [T(2, 3, 4) > 0, {"size": 30, "fill_value": 7}]),
    "fft_r2c dims 0,1": (A._fft_r2c.default, [T(3, 4, 5, 6), [0, 1], 0, True]),
    "fft_r2c dims 2,0": (A._fft_r2c.default, [T(3, 4, 5, 6).transpose(0, 3), [2, 0], 0, False]),
    "fft_r2c last": (A._fft_r2c.default, [T(3, 4), [1], 0, True]),
}
for _mode in (0, 1, 2):
    for _pad in (-1, 2):
        for _psw in ((False, True) if _mode == 0 else (False,)):
            for _ilo in (False, True):
                for _it, _ot in ((i64, i64), (i32, i64), (i32, i32)):
                    CASES[f"ebag mode{_mode} pad{_pad} psw{int(_psw)} ilo{int(_ilo)} {_it},{_ot}"] = \
                        _ebag(_mode, _pad, _psw, _ilo, _it, _ot)

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"))]


def _flat(out):
    return [out] if isinstance(out, torch.Tensor) else [x for x in out if isinstance(x, torch.Tensor)]


def _on(v, dev):
    if isinstance(v, View):
        return v.view(v.base.to(dev))
    if isinstance(v, torch.Tensor):
        return v.to(dev)
    if isinstance(v, list):
        return [_on(x, dev) for x in v]
    if isinstance(v, dict):  # keyword-only arguments; "device" is the device under test
        return {k: dev if x == "device" else x for k, x in v.items()}
    return v


def test_the_1x1_weight_case_has_channels_last_size1_strides():
    # contiguous(memory_format=...) keeps a [2, 8, 1, 1] tensor's strides,
    # since they already pass as channels-last; to() sets them.
    assert CASES["conv2d 1x1 weight cl"][1][1].stride() == (8, 1, 8, 8)


def _layout(t, exact=False):
    # The strides that matter: the executor gives a size-1 dim, or an empty
    # output, V4's strides without a copy. Exact for the convolutions, whose
    # kernels choose their output's layout from the strides of size-1 dims
    # too (GH#340).
    if exact:
        return t.stride()
    return None if t.numel() == 0 else tuple(st for n, st in zip(t.shape, t.stride()) if n != 1)


_EXACT = {A.convolution.default, A.convolution_backward.default}


def _split(args):
    return (args[:-1], args[-1]) if args and isinstance(args[-1], dict) else (args, {})


# Cases whose kernel depends on the machine: where this one takes the other
# path, the rule still gives the layout every client and worker agree on
# (ADR-088), and the executor copies the output into it, which V5 allows
# because an input is not contiguous (cost.relayouts). PyTorch runs float16
# 3-D convolutions through mkldnn, channels-last, only on CPUs with native
# float16 (AVX512-FP16, AMX), as some CI runners have; bfloat16 ones only
# on CPUs with bfloat16 support (AVX512 or AMX), and some CI runners lack it,
# so there the native kernel returns contiguous.
# On a T4 cuDNN fails these with "unable to find an engine" (GH#237).
PRE_SM80_REFUSED = {"conv2d cl bf16 depthwise"}

OTHER_PATH = {
    "conv3d cl f16": lambda dev: dev == "cpu" and torch.ops.mkldnn._is_mkldnn_fp16_supported(),
    "conv3d cl bf16": lambda dev: dev == "cpu" and not torch.ops.mkldnn._is_mkldnn_bf16_supported(),
}


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("case", sorted(CASES))
def test_fixup_matches_kernel(case, dev):
    op, args, *devs = CASES[case]
    if devs and dev not in devs[0]:
        pytest.skip(f"{dev} kernels refuse these arguments")
    if dev == "cuda" and case in PRE_SM80_REFUSED and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("cuDNN has no engine for it before sm_80 (PyTorch fails the same way)")
    pos, kw = _split([_on(v, dev) for v in args])
    exact = op in _EXACT
    want = [(t.dtype, tuple(t.shape), _layout(t, exact)) for t in _flat(op(*pos, **kw))]
    pos, kw = _split([_on(v, "meta") for v in args])
    a = {x.name: None for x in op._schema.arguments} | dict(zip((x.name for x in op._schema.arguments), pos)) | kw
    cap = torch.cuda.get_device_capability() if dev == "cuda" else None
    got = _flat(outmeta.fixup(f"aten.{op.__name__}", op(*pos, **kw), a, cap))
    assert all(t.device.type == "meta" for t in got)
    got = [(t.dtype, tuple(t.shape), _layout(t, exact)) for t in got]
    if got != want and case in OTHER_PATH and OTHER_PATH[case](dev):
        assert [g[:2] for g in got] == [w[:2] for w in want]
        assert any(isinstance(v, torch.Tensor) and not v.is_contiguous() for v in pos)
        return
    assert got == want


@pytest.mark.parametrize("cap", [(7, 5), (8, 0)])
@pytest.mark.parametrize("case", ["conv2d cl bf16", "conv2d cl bf16 depthwise", "conv3d cl bf16", "conv_bw cl bf16"])
def test_bf16_conv_layout_follows_capability(case, cap):
    # GH#237: a T4 (sm_75) runs bfloat16 convolutions on native CUDA kernels,
    # which write contiguous outputs; depthwise ones stay on cuDNN. The T4
    # itself checks this against the kernels in test_fixup_matches_kernel.
    op, args, *_ = CASES[case]
    pos, kw = _split([_on(v, "meta") for v in args])
    a = {x.name: None for x in op._schema.arguments} | dict(zip((x.name for x in op._schema.arguments), pos)) | kw
    out = _flat(outmeta.fixup(f"aten.{op.__name__}", op(*pos, **kw), a, cap))
    cl = cap >= (8, 0) or "depthwise" in case
    out = [t for t in out if t.dim() > 3]
    assert out and [outmeta._smf(t) != torch.contiguous_format for t in out] == [cl] * len(out)


def test_other_path_cases_exist():
    assert set(OTHER_PATH) | PRE_SM80_REFUSED <= set(CASES)


def test_every_fixup_has_a_case():
    names = {f"aten.{op.__name__}" for op, *_ in CASES.values()}
    assert set(outmeta.FIXUPS) <= names


def _conv_v4(cap, capability_metas, monkeypatch, groups=1):
    """V4 of permute (NHWC → channels-last NCHW) then a bf16 convolution,
    on a CUDA session whose GPU has compute capability cap."""
    import types

    from helpers import INTS, NAME, NONE, B, I, graph, tin, tnode
    from reflop.connection import default_limits
    from reflop_worker import meta
    from reflop_worker._pb import capabilities_pb2 as kpb
    from reflop_worker._pb import graph_pb2 as gpb
    from reflop_worker.graph import Builder

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: cap)
    dev = gpb.Device(kind=gpb.DEVICE_CUDA)
    limits = default_limits(kpb)
    sess = types.SimpleNamespace(gdevice=dev)
    g = graph(sess, [(bf16, (2, 6, 6, 3)), (bf16, (6, 3 // groups, 3, 3))], [
        ("aten.permute.default", [tin(0), INTS(0, 3, 1, 2)]),
        ("aten.convolution.default", [tnode(0), tin(1), NONE, INTS(1, 1), INTS(0, 0), INTS(1, 1), B(False),
                                      INTS(0, 0), I(groups)]),
    ], [(bf16, (2, 6, 4, 4))])
    prog = Builder(limits, frozenset(NAME.values()), frozenset(), dev).build(g)
    meta.infer(prog, limits, capability_metas)


# GH#237: a client that predates capability-based metas predicts channels-last
# for this conv everywhere; on a pre-sm_80 GPU the kernel writes it
# contiguous, so the worker refuses it rather than let that client read the
# result at the wrong strides. A depthwise conv or sm_80 and later is the same
# for both clients.
def test_old_client_refused_where_its_layout_is_wrong(monkeypatch):
    from reflop_worker.errors import ReflopError

    with pytest.raises(ReflopError, match="update reflop"):
        _conv_v4((7, 5), False, monkeypatch)
    _conv_v4((7, 5), True, monkeypatch)
    _conv_v4((8, 0), False, monkeypatch)
    _conv_v4((7, 5), False, monkeypatch, groups=3)  # depthwise
