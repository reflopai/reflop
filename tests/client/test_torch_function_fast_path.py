# SPDX-License-Identifier: Apache-2.0
"""RemoteTensor.__torch_function__'s fast path: attribute reads and writes and shape queries that create no tensor
(p.grad, .dtype, .shape, .is_sparse, dim(), ...) skip the session lookup, unless a tensor in the call belongs to a
guarded session, whose guards they still confirm (ADR-124). Most of the hook's calls in an eager step are these."""

from __future__ import annotations

import pytest
import reflop
import torch
from reflop import attention, determinism, rnn
from reflop import tensor as rt


@pytest.fixture(scope="module")
def dev(devname):
    return reflop.device(index=117, local=devname)


def test_the_fast_path_never_skips_a_call_handled_elsewhere():
    elsewhere = (rt._SPECIAL_CALLS | rt._HOOK_REGISTRATIONS | rt._NO_CALL_SESSION | set(rnn.FUNCS)
                 | set(determinism.FUNCS) | {attention.SDPA, torch.Tensor.to})
    assert not rt._PLAIN_METHODS & elsewhere
    for name, _ in rt._PLAIN_ATTRIBUTES:
        assert name not in vars(rt.RemoteTensor), f"RemoteTensor overrides {name}: its hook call never comes"
        assert isinstance(getattr(torch.Tensor, name), rt._GETSET)
    assert rt._plain_call(torch.Tensor.grad.__get__) and rt._plain_call(torch.Tensor.grad.__set__)
    assert rt._plain_call(torch.Tensor.size)
    assert not rt._plain_call(torch.Tensor.real.__get__)  # creates a tensor
    assert not rt._plain_call(torch.Tensor.add)


def test_attributes_and_grads_match_native(dev):
    native = torch.arange(6.0).reshape(2, 3).requires_grad_()
    remote = native.detach().to(dev).requires_grad_()
    for t in (native, remote):
        (t * 2).sum().backward()
    assert remote.shape == native.shape and remote.dtype == native.dtype and remote.ndim == native.ndim
    assert remote.dim() == 2 and remote.size() == native.size() and remote.size(1) == 3 and remote.numel() == 6
    assert remote.is_leaf and remote.requires_grad and not remote.is_sparse and remote.layout == torch.strided
    torch.testing.assert_close(remote.grad.cpu(), native.grad)
    g = torch.ones(2, 3).to(dev)
    remote.grad = g
    assert remote.grad is g
    remote.grad = None
    assert remote.grad is None
    remote.requires_grad = False
    assert not remote.requires_grad


def test_an_unguarded_call_skips_the_session_lookup(dev, monkeypatch):
    t = torch.ones(3).to(dev)
    calls = []
    real = rt._call_session
    monkeypatch.setattr(rt, "_call_session", lambda *a: calls.append(a) or real(*a))
    assert t.shape == (3,) and t.dim() == 1 and t.grad is None
    assert calls == []
    t + 1  # an op still takes the full path
    assert calls


def test_a_guarded_session_keeps_the_full_path(dev, monkeypatch):
    t = torch.ones(3).to(dev)
    sess = t._rf_storage.session
    confirmed = []
    monkeypatch.setattr(sess, "guarded", ["pending"])
    monkeypatch.setattr(sess, "confirm_guards", lambda: confirmed.append(1))
    assert t.shape == (3,)
    assert confirmed  # the read waited for the guards, as before
