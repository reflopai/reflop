# SPDX-License-Identifier: Apache-2.0
"""reflop.capture measures which graph an attention step replays faster
with (ADR-072): reflop.sdpa or the decomposition.

The trial runs on the Guest's own calls, never on extra steps: timed replays
of the plan recorded with reflop.sdpa, the step recorded again decomposed,
timed replays of that, and the winner kept (recorded again if it was not the
plan on hand). The choice is cached per attention signature in the session.
These tests replace the measured device times with fixed ones
(capture._timings), so each decision is known; the real timing is checked on
a GPU by test_sdpa_cuda.py and ADR-072's measurements.
"""

from __future__ import annotations

import collections

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

FWD = "reflop.sdpa.default"


@pytest.fixture(scope="module")
def dev():
    import reflop

    d = reflop.device(index=56, local="cpu")
    yield d
    reflop.close()


@pytest.fixture
def sess(dev):
    from reflop.tensor import _session_for

    s = _session_for(dev)
    s.attention_choice.clear()
    yield s
    s.attention_choice.clear()
    if "timed_execute" not in s.caps.capabilities:
        s.caps.capabilities.append("timed_execute")


def _capture_module():
    """reflop.capture is also the decorator's name, which hides the module."""
    import importlib

    return importlib.import_module("reflop.capture")


class Ops(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.n = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.n[str(func)] += 1
        return func(*args, **(kwargs or {}))


def _fake_times(monkeypatch, op_us: int, decomp_us: int):
    """Timed replays report op_us for a plan with reflop.sdpa, else decomp_us."""
    capture = _capture_module()
    real = capture._timings
    seen = []

    def fake(futs):
        durations, peak = real(futs)
        if durations is None:
            return None, 0
        seen.append(len(futs))
        return [fake.current] * len(durations), peak

    fake.current = op_us
    monkeypatch.setattr(capture, "_timings", fake)
    return fake, seen, (op_us, decomp_us)


def _model(dev, T=32, seed=0):
    torch.manual_seed(seed)
    lin = torch.nn.Linear(16, 48).to(dev)
    x = torch.randn(2, T, 16).to(dev)

    def step():
        q, k, v = (t.view(2, T, 2, 8).transpose(1, 2) for t in lin(x).split(16, dim=2))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return torch.autograd.grad(y.pow(2).mean(), lin.weight)[0]

    return step


def _plan_has_op(s) -> bool:
    from reflop import _opset_generated as opset

    ids = {e[0] for name, e in opset.OPS.items() if name == FWD}
    return any(n.op_id in ids for n in s.plan["graph"].nodes)


def _drive(s, fake, times, want, calls=30):
    """Call the captured step, switching the fake time with the plan on hand,
    and check every result against the eager one."""
    op_us, decomp_us = times
    for _ in range(calls):
        if s.plan is not None:
            fake.current = op_us if _plan_has_op(s) else decomp_us
        torch.testing.assert_close(s().cpu(), want, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("winner", ["decomp", "op"])
def test_the_faster_variant_is_kept(dev, sess, monkeypatch, winner):
    import reflop

    step = _model(dev)
    want = step().cpu()
    fake, seen, times = _fake_times(monkeypatch, *((900, 600) if winner == "decomp" else (600, 900)))
    s = reflop.capture(step)
    _drive(s, fake, times, want)
    assert s.tune is None and s.mode is None and s.plan is not None
    assert list(sess.attention_choice.values()) == [winner]
    assert _plan_has_op(s) == (winner == "op")
    assert seen == [5, 5]  # 4 timed replays per variant after the first, both measured once


def test_the_choice_is_cached_for_later_captures(dev, sess, monkeypatch):
    import reflop

    step = _model(dev)
    want = step().cpu()
    fake, seen, times = _fake_times(monkeypatch, 900, 600)
    _drive(reflop.capture(step), fake, times, want)
    n = len(seen)
    s2 = reflop.capture(_model(dev))
    for _ in range(6):
        s2()
    assert len(seen) == n and s2.tune is None  # no second trial
    assert not _plan_has_op(s2)  # recorded straight away with the cached choice


def test_new_shapes_start_their_own_trial(dev, sess, monkeypatch):
    import reflop

    fake, seen, times = _fake_times(monkeypatch, 600, 900)
    for T in (32, 48):
        step = _model(dev, T=T)
        _drive(reflop.capture(step), fake, times, step().cpu())
    assert len(sess.attention_choice) == 2 and set(sess.attention_choice.values()) == {"op"}
    assert seen == [5, 5, 5, 5]


def test_without_timed_execute_the_op_is_kept(dev, sess, monkeypatch):
    """An older daemon cannot time a replay: keep reflop.sdpa, which every
    eager measurement favoured (ADR-071)."""
    import reflop

    sess.caps.capabilities.remove("timed_execute")
    fake, seen, times = _fake_times(monkeypatch, 900, 600)
    step = _model(dev)
    s = reflop.capture(step)
    _drive(s, fake, times, step().cpu(), calls=8)
    assert seen == [] and s.tune is None and _plan_has_op(s)
    assert list(sess.attention_choice.values()) == ["op"]


def test_no_decomposed_trial_when_it_may_not_fit(dev, sess, monkeypatch):
    """The decomposition keeps the scores from forward to backward; if that
    could exhaust the device, the trial is skipped rather than failing the
    Guest's step."""
    import reflop

    monkeypatch.setattr(_capture_module(), "DECOMP_MEMORY_SHARE", 0.0)
    fake, seen, times = _fake_times(monkeypatch, 900, 600)
    step = _model(dev)
    s = reflop.capture(step)
    _drive(s, fake, times, step().cpu(), calls=12)
    assert seen == [5] and s.tune is None and _plan_has_op(s)
    assert list(sess.attention_choice.values()) == ["op"]


def test_a_failed_timing_keeps_the_op(dev, sess, monkeypatch):
    import reflop

    monkeypatch.setattr(_capture_module(), "_timings", lambda futs: (None, 0))
    step = _model(dev)
    s = reflop.capture(step)
    want = step().cpu()
    for _ in range(10):
        torch.testing.assert_close(s().cpu(), want, atol=1e-6, rtol=1e-5)
    assert s.tune is None and list(sess.attention_choice.values()) == ["op"]


def test_steps_without_attention_never_run_a_trial(dev, sess, monkeypatch):
    import reflop

    fake, seen, times = _fake_times(monkeypatch, 900, 600)
    w = torch.randn(8, 8).to(dev).requires_grad_()
    s = reflop.capture(lambda: torch.autograd.grad((w @ w).sum(), w)[0])
    for _ in range(8):
        s()
    assert seen == [] and s.tune is None and not sess.attention_choice


def test_timed_replays_reach_the_worker(dev, sess):
    """Execute.timed makes the worker report the graph's own device time
    (it waits for the device around the run on CUDA)."""
    import reflop
    from reflop_worker import execute

    flags = []
    real = execute.Executor.run

    def spy(self, prog, ex):
        flags.append(ex.timed)
        return real(self, prog, ex)

    execute.Executor.run = spy
    try:
        s = reflop.capture(_model(dev))
        for _ in range(8):
            s()
    finally:
        execute.Executor.run = real
    assert flags.count(True) >= 5 and s._last_fut.result().execute_result.duration_us > 0


def test_eager_calls_always_record_the_op(dev, sess):
    sess.attention_choice[("torch.float32", (2, 2, 32, 8), (2, 2, 32, 8), (2, 2, 32, 8), True)] = "decomp"
    ops = Ops()
    with ops:
        _model(dev)()
    assert ops.n[FWD] == 1


@pytest.mark.parametrize("decomp_us,winner", [(980, "op"), (960, "decomp")])
def test_the_decomposition_must_win_by_a_margin(dev, sess, monkeypatch, decomp_us, winner):
    """A 2 % lead (a near tie, or noise from another Guest on the GPU) keeps
    reflop.sdpa; 4 % clears capture.TUNE_MARGIN (3 %)."""
    import reflop

    step = _model(dev)
    fake, seen, times = _fake_times(monkeypatch, 1000, decomp_us)
    s = reflop.capture(step)
    _drive(s, fake, times, step().cpu())
    assert list(sess.attention_choice.values()) == [winner] and _plan_has_op(s) == (winner == "op")


@pytest.mark.parametrize("policy", ["op", "decomp"])
def test_a_fixed_variant_runs_no_trial(dev, sess, monkeypatch, policy):
    """reflop.capture(attention=...) pins the variant: no timed replays, no
    cached choice, the same graph every run."""
    import reflop

    fake, seen, times = _fake_times(monkeypatch, 900, 600)
    step = _model(dev)
    s = reflop.capture(step, attention=policy)
    _drive(s, fake, times, step().cpu(), calls=10)
    assert seen == [] and s.tune is None and not sess.attention_choice
    assert _plan_has_op(s) == (policy == "op")


def test_the_environment_sets_the_default(dev, sess, monkeypatch):
    import reflop

    monkeypatch.setenv("REFLOP_CAPTURE_ATTENTION", "decomp")
    fake, seen, times = _fake_times(monkeypatch, 600, 900)
    step = _model(dev)

    @reflop.capture
    def s():
        return step()

    _drive(s, fake, times, step().cpu(), calls=6)
    assert seen == [] and not _plan_has_op(s)
    # An explicit argument wins over the environment.
    s2 = reflop.capture(attention="op")(step)
    _drive(s2, fake, times, step().cpu(), calls=6)
    assert _plan_has_op(s2)


def test_an_unknown_policy_is_refused(monkeypatch):
    import reflop

    with pytest.raises(ValueError, match="attention='fast'"):
        reflop.capture(lambda: None, attention="fast")
    monkeypatch.setenv("REFLOP_CAPTURE_ATTENTION", "nope")
    with pytest.raises(ValueError, match="REFLOP_CAPTURE_ATTENTION='nope'"):
        reflop.capture(lambda: None)
