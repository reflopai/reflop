# SPDX-License-Identifier: Apache-2.0
"""Tensor.backward's arguments, mapped once per call onto torch.autograd.backward's (reflop._backward). The
signature is built once and reused: rebuilding it on every backward cost about 1 % of a short eager step."""

from __future__ import annotations

import inspect

import torch
from reflop import _backward


def test_backward_arguments_match_tensor_backward():
    t, g = torch.ones(2, requires_grad=True), torch.full((2,), 3.0)
    want = inspect.signature(torch.Tensor.backward)
    for args, kwargs in [((t,), {}), ((t, g), {}), ((t,), {"gradient": g, "retain_graph": True}),
                         ((t, g, True, False), {"inputs": [t]}), ((t,), {"create_graph": True})]:
        a = want.bind(*args, **kwargs)
        a.apply_defaults()
        assert _backward._backward_arguments(args, kwargs) == a.arguments


def test_the_signature_is_built_once(monkeypatch):
    t = torch.ones(2, requires_grad=True)
    _backward._backward_arguments((t,), {})
    built = []
    real = inspect.signature
    monkeypatch.setattr(inspect, "signature", lambda f, *a, **k: built.append(f) or real(f, *a, **k))
    for _ in range(3):
        assert _backward._backward_arguments((t,), {"retain_graph": True})["retain_graph"] is True
    assert built == []
