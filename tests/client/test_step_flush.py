# SPDX-License-Identifier: Apache-2.0
"""GH#329: a training loop that reads nothing back is flushed at the end of
an optimizer step, so every flush sends a graph the worker already has."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn


@pytest.fixture(scope="module")
def dev():
    import reflop

    d = reflop.device(index=121, local="cpu")
    yield d
    reflop.close()


@pytest.fixture
def sess(dev):
    from reflop.tensor import _session_for

    return _session_for(dev)


def _loop(dev, layers=1, read=False, opt_cls=torch.optim.SGD):
    torch.manual_seed(0)
    mods = []
    for _ in range(layers):
        mods += [nn.Linear(16, 16), nn.ReLU()]
    m = nn.Sequential(*mods, nn.Linear(16, 4)).to(dev)
    opt = opt_cls(m.parameters(), lr=1e-2)
    x = torch.randn(8, 16).to(dev)
    y = torch.randint(0, 4, (8,)).to(dev)

    def step():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(m(x), y)
        loss.backward()
        opt.step()
        if read:
            loss.item()
        return loss

    return m, step


def _delta(sess, step, n):
    before = dict(sess.stats)
    for _ in range(n):
        step()
    return {k: sess.stats[k] - before[k] for k in ("registers", "flushes")}


@pytest.mark.parametrize("opt_cls", [torch.optim.SGD, torch.optim.Adam])
def test_a_loop_without_reads_replays_one_graph(dev, sess, opt_cls):
    """Before GH#329's fix the trace was cut at FLUSH_NODES, a different
    point of the step every time, so each flush was a new graph."""
    m, step = _loop(dev, opt_cls=opt_cls)
    _delta(sess, step, 60)  # warm-up: optimizer state, the first aligned flushes
    d = _delta(sess, step, 200)
    assert d["registers"] == 0, d
    assert d["flushes"] >= 200 // 30, d  # about STEP_FLUSH_NODES nodes a flush, never the whole loop


def test_a_loop_that_reads_is_not_flushed_again(dev, sess):
    m, step = _loop(dev, read=True)
    _delta(sess, step, 10)
    d = _delta(sess, step, 50)
    assert d["flushes"] == 50 and d["registers"] == 0, d


@pytest.mark.parametrize("every", [20, 50])
def test_a_loop_that_reads_every_few_steps_replays_its_graphs(dev, sess, every):
    """A period longer than STEP_FLUSH_NODES (the step records ~30 nodes)
    is sent as several step-aligned graphs, the same ones every period.
    Kept on purpose: on the RTX 5070 the GPU runs each while the client
    records the next, and one graph a period was 9-19 % slower at 20-50
    steps (PERFORMANCE.md, GH#329 follow-ups)."""
    m, step = _loop(dev)
    i = 0

    def periodic():
        nonlocal i
        i += 1
        loss = step()
        if i % every == 0:
            loss.item()

    _delta(sess, periodic, 3 * every)
    d = _delta(sess, periodic, 4 * every)
    # A period (600 or 1,500 nodes) is under FLUSH_NODES: without the step
    # flush, its read would be its only flush.
    assert d["registers"] == 0 and d["flushes"] >= 4 * 2, d


def test_a_step_longer_than_flush_nodes_is_cut_at_the_same_points(dev, sess, monkeypatch):
    from reflop import session

    monkeypatch.setattr(session, "FLUSH_NODES", 40)  # the step records 66 nodes
    m, step = _loop(dev, layers=6)
    _delta(sess, step, 20)
    d = _delta(sess, step, 30)
    assert d["registers"] == 0 and d["flushes"] >= 60, d


def _two_optimizer_step(dev):
    """A step with two optimizers: the first one's step ends while the
    second's work is still to be recorded, so a flush there would split a
    step being captured. (With one optimizer the step end is the end of the
    recorded step, which a capture flushes anyway.)"""
    torch.manual_seed(0)
    a, b = nn.Linear(16, 16).to(dev), nn.Linear(16, 4).to(dev)
    oa, ob = torch.optim.SGD(a.parameters(), lr=1e-2), torch.optim.SGD(b.parameters(), lr=1e-2)
    x = torch.randn(8, 16).to(dev)
    y = torch.randint(0, 4, (8,)).to(dev)

    def step():
        oa.zero_grad()
        ob.zero_grad()
        nn.functional.cross_entropy(b(a(x).relu()), y).backward()
        oa.step()
        ob.step()

    return step


@pytest.mark.parametrize("wrap", ["capture", "gcapture"])
def test_a_captured_step_is_not_split(dev, sess, monkeypatch, wrap):
    import reflop
    from reflop import session

    monkeypatch.setattr(session, "STEP_FLUSH_NODES", 1)
    captured = getattr(reflop, wrap)(_two_optimizer_step(dev))
    for _ in range(5):
        captured()
    assert captured.replays >= 3


def test_a_cpu_optimizer_does_not_flush_a_session(dev, sess):
    """The hook acts only on the sessions holding the optimizer's parameters."""
    m, step = _loop(dev)
    for _ in range(40):
        step()  # leaves up to STEP_FLUSH_NODES nodes queued
    x = torch.ones(1000, device=dev)
    for _ in range(400):
        x = x + 1  # well past STEP_FLUSH_NODES, below FLUSH_NODES
    cpu = nn.Linear(2, 2)
    opt = torch.optim.SGD(cpu.parameters(), lr=0.1)
    cpu(torch.ones(1, 2)).sum().backward()
    epoch = sess.epoch
    opt.step()
    assert sess.epoch == epoch
    assert x[0].item() == 401


def test_a_group_mixing_cpu_and_reflop_parameters_is_flushed(dev, sess):
    torch.manual_seed(0)
    cpu = nn.Parameter(torch.zeros(2))
    m = nn.Linear(16, 16).to(dev)
    opt = torch.optim.SGD([cpu, *m.parameters()], lr=1e-2)
    x = torch.randn(8, 16).to(dev)

    def step():
        opt.zero_grad()
        m(x).square().mean().backward()
        cpu.grad = torch.ones(2)
        opt.step()

    _delta(sess, step, 60)
    d = _delta(sess, step, 200)
    assert d["registers"] == 0 and d["flushes"] >= 5, d


def test_replaced_parameters_are_found_again(dev, sess):
    from reflop import session

    remote = [nn.Parameter(torch.zeros(2).to(dev)) for _ in range(2)]
    opt = torch.optim.SGD(remote, lr=0.1)
    for p in remote:
        p.grad = torch.ones(2).to(dev)
    opt.step()
    cpu = [nn.Parameter(torch.zeros(2)) for _ in range(2)]
    opt.param_groups[0]["params"] = cpu
    for p in cpu:
        p.grad = torch.ones(2)
    x = torch.ones(10, device=dev)
    for _ in range(session.STEP_FLUSH_NODES + 10):
        x = x + 1
    epoch = sess.epoch
    opt.step()
    assert sess.epoch == epoch  # the CPU parameters' step leaves the session alone


def test_a_step_captured_by_a_cuda_graph_is_not_split(tmp_path):
    """Under reflop run, a step in torch.cuda.graph() (ADR-162) is one
    graph: a flush at its first optimizer's step would split it."""
    from test_shim import _run_script

    p = _run_script(tmp_path, """
import os
import torch
import torch.nn as nn
from reflop import session

session.STEP_FLUSH_NODES = 1
torch.manual_seed(0)
a, b = nn.Linear(16, 16).cuda(), nn.Linear(16, 4).cuda()
oa, ob = torch.optim.SGD(a.parameters(), lr=1e-2), torch.optim.SGD(b.parameters(), lr=1e-2)
x, y = torch.randn(8, 16).cuda(), torch.randint(0, 4, (8,)).cuda()

def step():
    loss = nn.functional.cross_entropy(b(a(x).relu()), y)
    loss.backward()
    oa.step()
    ob.step()
    return loss

for _ in range(3):
    oa.zero_grad(set_to_none=False)
    ob.zero_grad(set_to_none=False)
    step()
g = torch.cuda.CUDAGraph()
oa.zero_grad(set_to_none=False)
ob.zero_grad(set_to_none=False)
with torch.cuda.graph(g):
    loss = step()
w = a.weight.detach().cpu().clone()
g.replay()
g.replay()
assert not torch.equal(a.weight.detach().cpu(), w)
print("ok", loss.item())
""")
    assert "ok" in p.stdout


def test_a_parameter_replaced_inside_the_list_is_found_again(dev, sess):
    from reflop import session

    params = [nn.Parameter(torch.zeros(2)), nn.Parameter(torch.zeros(2).to(dev)), nn.Parameter(torch.zeros(2))]
    opt = torch.optim.SGD(params, lr=0.1)
    for p in params:
        p.grad = torch.ones(2, device=p.device)
    opt.step()
    q = nn.Parameter(torch.zeros(2))
    q.grad = torch.ones(2)
    opt.param_groups[0]["params"][1] = q  # same list, same length and ends
    x = torch.ones(10, device=dev)
    for _ in range(session.STEP_FLUSH_NODES + 10):
        x = x + 1
    epoch = sess.epoch
    opt.step()
    assert sess.epoch == epoch  # only CPU parameters left: the session is left alone
