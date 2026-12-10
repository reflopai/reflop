# SPDX-License-Identifier: Apache-2.0
"""When the client frees server tensors (G2, 2026-12-10).

Regression: frees went out after each execute, so tensors dropped while a
step was recorded stayed on the server through that step. A training step
that starts with zero_grad(set_to_none=True) held the previous step's
gradients next to the new ones: a full fine-tuning step peaked at one
gradient set (the size of the weights) above native. Now a free goes out
before the execute unless that execute reads the handle. reflop.capture
also no longer keeps the previous call's outputs alive while it records
the next one."""

from __future__ import annotations

import gc

import pytest
import reflop
import torch
from reflop import session as rsession

INDEX = 43


@pytest.fixture
def dev():
    d = reflop.device(index=INDEX, local="cpu")
    sess = rsession.by_index(INDEX)
    log = []
    request = sess.conn.request

    def logged(env, *a, **kw):
        body = env.WhichOneof("body")
        log.append((body, [bytes(h) for h in env.free.handles] if body == "free" else
                    [bytes(b.handle) for b in env.execute.bindings if b.WhichOneof("value") == "handle"]
                    if body == "execute" else []))
        return request(env, *a, **kw)

    sess.conn.request = logged
    yield d, sess, log
    sess.conn.request = request
    try:
        sess.close()
    except Exception:  # noqa: BLE001
        pass


def _first(log, body, pred=lambda hs: True):
    return next(i for i, (b, hs) in enumerate(log) if b == body and pred(hs))


def test_a_dropped_tensor_is_freed_before_the_next_execute(dev):
    d, sess, log = dev
    w = torch.ones(64, device=d)
    g = w * 2
    g.sum().item()  # both have handles now
    h = g._rf_storage.handle
    assert h is not None
    del g
    gc.collect()
    log.clear()
    assert (w + 1).sum().item() == 128.0
    assert _first(log, "free", lambda hs: h in hs) < _first(log, "execute")


def test_a_handle_the_execute_reads_is_freed_after_it(dev):
    d, sess, log = dev
    x = torch.ones(64, device=d) * 3
    x.sum().item()
    h = x._rf_storage.handle
    y = x + 1  # recorded: the execute will read x's handle
    del x
    gc.collect()
    log.clear()
    assert y.sum().item() == 256.0
    ex = _first(log, "execute", lambda hs: h in hs)
    assert _first(log, "free", lambda hs: h in hs) > ex


def test_a_captured_step_frees_the_previous_gradients_before_recording_the_next(dev):
    d, sess, log = dev
    torch.manual_seed(0)
    model = torch.nn.Linear(16, 16).to(d)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    def step(x):
        opt.zero_grad(set_to_none=True)
        loss = model(x).square().mean()
        loss.backward()
        opt.step()
        return loss.detach()

    f = reflop.capture(step)
    x = torch.randn(4, 16).to(d)
    f(x).item()
    old = model.weight.grad._rf_storage.handle
    log.clear()
    f(x).item()  # the second call is recorded; prev holds the first call's plan
    ex = _first(log, "execute")
    assert _first(log, "free", lambda hs: old in hs) < ex
    assert "owners" not in f.prev
