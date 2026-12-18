# SPDX-License-Identifier: Apache-2.0
"""reflop.gcapture (ADR-124): reflop.capture with host reads as guards.

A step may read a small value on the host before it writes stored state; the
read becomes a guard that the worker checks on each replay. Replays are sent
without waiting for their guards. When one fails, the worker changes nothing
and refuses everything after it until the client acknowledges; the client
then runs that call eagerly and issues the queued calls again. Each test
compares against the same steps run eagerly, bit for bit.
"""

from __future__ import annotations

import warnings

import pytest
import torch


@pytest.fixture(scope="module")
def dev():
    import reflop

    d = reflop.device(index=124, local="cpu")
    yield d
    reflop.close()


@pytest.fixture
def sess(dev):
    from reflop.tensor import _session_for

    s = _session_for(dev)
    yield s
    s.confirm_guards()
    if "guarded_capture" not in s.caps.capabilities:
        s.caps.capabilities.append("guarded_capture")


def _model(dev, seed=0):
    torch.manual_seed(seed)
    m = torch.nn.Linear(4, 2).to(dev)
    return m, torch.optim.SGD(m.parameters(), lr=0.1)


def _masks(n, flips):
    g = torch.Generator().manual_seed(1)
    return [(torch.rand(8, 4, generator=g) > 0.5).float() if i in flips else torch.ones(8, 4) for i in range(n)]


def _xs(n):
    g = torch.Generator().manual_seed(2)
    return [torch.randn(8, 4, generator=g) for _ in range(n)]


def _train(dev, wrap, masks, py_out=False):
    m, opt = _model(dev)

    def step(x, mask):
        opt.zero_grad(set_to_none=True)
        full = bool(mask.all())
        y = m(x) if full else m(x * mask) * 0.5
        loss = (y**2).mean()
        loss.backward()
        opt.step()
        return (loss.detach(), full) if py_out else loss.detach()

    s = wrap(step)
    outs = [s(x.to(dev), k.to(dev)) for x, k in zip(_xs(len(masks)), masks)]
    if py_out:
        outs, fulls = [o for o, _ in outs], [f for _, f in outs]
    else:
        fulls = None
    # A replay returns the same tensor objects each call (as reflop.capture):
    # the last call's holds that call's value, also when a guard failed in
    # one of the calls queued before it was read.
    return [outs[-1].cpu()], [p.detach().cpu() for p in m.parameters()], fulls, s


def _same(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


def test_guard_flip_runs_eagerly_and_reissues_the_queue(dev, sess):
    import reflop

    masks = _masks(20, {0, 7, 8, 15})
    eo, ep, _, _ = _train(dev, lambda f: f, masks)
    go, gp, _, s = _train(dev, reflop.gcapture, masks)
    assert _same(eo, go) and _same(ep, gp)
    assert s.guard_failures == 3 and s.counts["replay"] >= 14 and not sess.guarded


def test_python_values_returned_wait_for_the_guards(dev, sess):
    import reflop

    masks = _masks(10, {0, 5})
    eo, ep, ef, _ = _train(dev, lambda f: f, masks, py_out=True)
    go, gp, gf, s = _train(dev, reflop.gcapture, masks, py_out=True)
    assert ef == gf and _same(eo, go) and _same(ep, gp)
    assert s.guard_failures == 1


def test_grads_are_rebound_across_plans(dev, sess):
    import reflop

    def run(wrap):
        m, opt = _model(dev)

        def step(x):
            m.zero_grad(set_to_none=True)
            (m(x) ** 2).mean().backward()

        s = wrap(step)
        g = torch.Generator().manual_seed(3)
        for i in range(12):
            s(torch.randn(8 if i % 2 else 6, 4, generator=g).to(dev))
            opt.step()  # outside the step: reads the .grad the replay produced
        return [p.detach().cpu() for p in m.parameters()], s

    ep, _ = run(lambda f: f)
    gp, s = run(reflop.gcapture)
    assert _same(ep, gp) and len(s.plans) == 2 and s.counts["replay"] >= 6


def test_changed_cpu_argument_cannot_be_rerun(dev, sess):
    import reflop
    from reflop import CaptureError

    m, _ = _model(dev)

    @reflop.gcapture
    def step(x, c, mask):
        y = m(x) if bool(mask.all()) else m(x * mask)
        return y + c

    x, c = torch.randn(8, 4).to(dev), torch.ones(8, 2)
    for _ in range(3):
        step(x, c, torch.ones(8, 4).to(dev))
    sess.confirm_guards()
    y = step(x, c, torch.zeros(8, 4).to(dev))  # replays, and its guard fails
    assert step.last == "replay"
    c.add_(1)
    with pytest.raises(CaptureError, match="modified after the call returned"):
        y.cpu()
    with pytest.raises(CaptureError):
        y.cpu()  # the lost call's output keeps raising
    assert not sess.guarded
    # The plan returned y on every replay, so it is dropped: the next call records afresh.
    y2 = step(x, c, torch.ones(8, 4).to(dev))
    assert torch.equal(y2.cpu(), (m(x) + c).cpu())


def test_plans_are_lru_and_churn_warns(dev, sess):
    import reflop

    m, _ = _model(dev)
    s = reflop.gcapture(lambda x: m(x).sum(), max_plans=2)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        for _ in range(3):
            for n in (3, 4, 5):
                s(torch.ones(n, 4).to(dev))
    assert len(s.plans) == 2 and s.evicted >= 2
    assert any("pad_to_multiple_of" in str(x.message) for x in w)


def test_a_guard_that_keeps_failing_backs_off(dev, sess):
    import reflop

    masks = _masks(40, {i for i in range(6, 40) if i % 3})  # two calls in three fail
    eo, ep, _, _ = _train(dev, lambda f: f, masks)
    go, gp, _, s = _train(dev, reflop.gcapture, masks)
    assert _same(eo, go) and _same(ep, gp)
    assert s.counts["cooldown"] > 0


def test_a_server_without_guards_splits_the_step(dev, sess):
    import reflop

    sess.caps.capabilities.remove("guarded_capture")
    masks = _masks(6, set())
    eo, ep, _, _ = _train(dev, lambda f: f, masks)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        go, gp, _, s = _train(dev, reflop.gcapture, masks)
    assert _same(eo, go) and _same(ep, gp)
    assert s.counts["replay"] == 0 and s.guard_checks == 0
    assert any("runs eagerly" in str(x.message) for x in w)


def test_reads_after_a_write_are_not_guards(dev, sess):
    import reflop

    m, opt = _model(dev)

    def step(x):
        opt.zero_grad(set_to_none=True)
        (m(x) ** 2).mean().backward()
        opt.step()
        return float(m.bias.detach().sum())  # after the parameter writes

    s = reflop.gcapture(step)
    with pytest.warns(RuntimeWarning, match="after it writes a stored tensor"):
        for _ in range(4):
            s(torch.ones(8, 4).to(dev))
    assert s.counts["replay"] == 0 and s.last == "record:write"


def test_a_failed_guard_reruns_under_the_calls_autocast(dev, sess):
    """The rerun of a call whose guard failed uses that call's autocast
    dtype and is charged to its plan, also when the guard is confirmed
    outside the autocast block (GH#265)."""
    import reflop

    m, _ = _model(dev)
    step = reflop.gcapture(lambda x, mask: m(x) if bool(mask.all()) else m(x * mask))
    x = torch.randn(8, 4).to(dev)
    with torch.autocast("reflop", dtype=torch.bfloat16):
        want = m(x * torch.zeros(8, 4).to(dev)).cpu()
        for _ in range(3):
            step(x, torch.ones(8, 4).to(dev))
        sess.confirm_guards()
        y = step(x, torch.zeros(8, 4).to(dev))  # replays, and its guard fails
    assert step.last == "replay"
    got = y.cpu()
    assert got.dtype == torch.bfloat16 and torch.equal(got, want)
    assert len(step.plans) == 1 and next(iter(step.plans.values()))["fails"] == 1


def test_a_failed_guard_reruns_under_the_calls_no_grad(dev, sess):
    """A call made under torch.no_grad() whose guard failed runs again with
    grad mode off, also when the guard is confirmed outside the block."""
    import reflop

    def f(x, mask):
        y = x if bool(mask.all()) else x * 2
        return y + (2 if torch.is_grad_enabled() else 3)

    step = reflop.gcapture(f)
    x = torch.randn(8, 4)
    with torch.no_grad():
        for _ in range(3):
            step(x.to(dev), torch.ones(8, 4).to(dev))
        sess.confirm_guards()
        y = step(x.to(dev), torch.zeros(8, 4).to(dev))  # replays, and its guard fails
    assert step.last == "replay"
    assert torch.equal(y.cpu(), x * 2 + 3)


def test_a_stream_mark_waits_for_the_calls_a_failed_guard_reran(dev, sess):
    """A torch.cuda.Event recorded behind guarded replays (ADR-160): when one
    fails its guard, the calls run again as new requests, and the event
    covers those, not the refused originals."""
    import reflop

    m, opt = _model(dev)

    @reflop.gcapture
    def step(x, mask):
        opt.zero_grad(set_to_none=True)
        y = m(x) if bool(mask.all()) else m(x * mask) * 0.5
        loss = (y**2).mean()
        loss.backward()
        opt.step()
        return loss.detach()

    masks = _masks(8, {0, 7})
    xs = _xs(8)
    for x, k in zip(xs[:7], masks[:7]):
        step(x.to(dev), k.to(dev))
    sess.confirm_guards()
    step(xs[7].to(dev), masks[7].to(dev))  # its guard fails on the worker
    assert sess.guarded
    mark = sess.mark()
    assert mark.guards
    sess.synchronize(until=mark)
    assert step.guard_failures == 1 and not mark.guards and not mark.queued
    assert all(f.done() for f in mark.futs) and not sess.dirty
    assert sess.reached(mark)


def test_session_runtime_requests_confirm_guards_before_the_lock(dev, sess):
    """A timing event or RNG state request behind a failed guard: the guarded
    call runs again, and its backward takes the session lock on PyTorch's
    autograd thread, so the request must confirm the guards before it takes
    the lock (as flush does). It deadlocked before (ADR-160)."""
    import threading

    import reflop
    from reflop import _session_state as state

    m, opt = _model(dev)

    @reflop.gcapture
    def step(x, mask):
        opt.zero_grad(set_to_none=True)
        y = m(x) if bool(mask.all()) else m(x * mask) * 0.5
        loss = (y**2).mean()
        loss.backward()
        opt.step()
        return loss.detach()

    masks, xs = _masks(6, {0, 5}), _xs(6)
    holder = torch.ones(1)  # stands for the torch.cuda.Event that owns the id
    for request in (lambda: state.record_event(sess, state.new_event(sess, holder)),
                    lambda: state.get_rng_state(sess, "test")):
        for x, k in zip(xs[:5], masks[:5]):
            step(x.to(dev), k.to(dev))
        sess.confirm_guards()
        step(xs[5].to(dev), masks[5].to(dev))  # its guard fails on the worker
        assert sess.guarded
        t = threading.Thread(target=request, daemon=True)
        t.start()
        t.join(60)
        assert not t.is_alive(), "the request deadlocked with the rerun's backward"
        assert not sess.guarded


@pytest.mark.parametrize("query", ["is_conj", "view_as_real", "resolve_conj"])
def test_a_failed_guard_poisons_a_conj_view_for_conjugate_queries(dev, sess, query):
    """A replay handed out a conj() view; its guard fails and the eager
    rerun returns a plain tensor, which the view cannot take. The conjugate
    queries are its first use: they confirm the guard and raise, as any
    other use does, instead of answering from the stale view (W8b review)."""
    import reflop

    state = torch.zeros(2, device=dev)

    def step(x, flag):
        full = bool(flag.all())
        state.add_(1)
        y = x * 2
        return y.conj() if full else y.clone()

    s = reflop.gcapture(step)
    x = torch.tensor([1 + 1j, 2 - 1j]).to(dev)
    on, off = torch.ones(1).to(dev), torch.zeros(1).to(dev)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(3):
            r = s(x, on)
        assert r.is_conj()
        r = s(x, off)
    use = {"is_conj": r.is_conj, "view_as_real": lambda: torch.view_as_real(r), "resolve_conj": r.resolve_conj}[query]
    with pytest.raises(reflop.CaptureError):
        use()
