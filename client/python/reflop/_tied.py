# SPDX-License-Identifier: Apache-2.0
"""Keep tied parameters tied when a module moves to or from reFLOP (ADR-090).

nn.Module._apply (behind .to(), .cuda(), .cpu(), .float(), ...) keeps a
parameter shared by two modules, such as a language model's embedding and
output layer, by writing the new value into it with `.data =`. A reFLOP
tensor and a local tensor cannot trade data that way, so PyTorch builds a
new Parameter for each module instead, and the shared parameter becomes two
that train apart: silently wrong results.

install() wraps nn.Module._apply. On the outermost call it notes which
parameters are shared; it converts each shared one only once and, if the
conversion split a group with a reFLOP tensor on either side, puts the one
new Parameter back everywhere the old one was. Modules without shared
parameters and conversions without reFLOP tensors behave as before.
"""

from __future__ import annotations

import functools
import threading

import torch
from torch import nn

_state = threading.local()


def _groups(module: nn.Module, recurse: bool) -> list[list[tuple[nn.Module, str]]]:
    """Every parameter held in more than one (module, name) slot, as its slots."""
    slots: dict[int, list[tuple[nn.Module, str]]] = {}
    mods = (m for _, m in module.named_modules()) if recurse else (module,)
    for m in mods:
        for name, p in m._parameters.items():
            if p is not None:
                slots.setdefault(id(p), []).append((m, name))
    return [s for s in slots.values() if len(s) > 1]


def _retie(groups, old) -> None:
    from .tensor import RemoteTensor

    for slots, before in zip(groups, old):
        new = [m._parameters[n] for m, n in slots]
        first = new[0]
        if all(p is first for p in new):
            continue
        if not isinstance(before, RemoteTensor) and not any(isinstance(p, RemoteTensor) for p in new):
            continue
        for m, n in slots:
            m._parameters[n] = first
            if hasattr(m, "_init_flat_weights"):  # nn.RNNBase keeps its own list of weights
                m._init_flat_weights()


def install() -> None:
    if getattr(nn.Module._apply, "_reflop_tied", False):
        return
    orig = nn.Module._apply

    @functools.wraps(orig)
    def _apply(self, fn, recurse=True):
        # torch.__future__'s swap path keeps shared parameters by itself.
        if getattr(_state, "active", False) or torch.__future__.get_swap_module_params_on_conversion():
            return orig(self, fn, recurse)
        groups = _groups(self, recurse)
        if not groups:
            return orig(self, fn, recurse)
        from .tensor import RemoteTensor

        old = [s[0][0]._parameters[s[0][1]] for s in groups]
        shared = {id(p) for p in old}
        done: dict[int, object] = {}

        def once(t):
            # A shared parameter moving to or from reFLOP is converted
            # (uploaded or fetched) only once.
            if id(t) in done:
                return done[id(t)]
            r = fn(t)
            if id(t) in shared and (isinstance(t, RemoteTensor) or isinstance(r, RemoteTensor)):
                done[id(t)] = r
            return r

        _state.active = True
        try:
            out = orig(self, once, recurse)
        finally:
            _state.active = False
        _retie(groups, old)
        return out

    _apply._reflop_tied = True
    nn.Module._apply = _apply
