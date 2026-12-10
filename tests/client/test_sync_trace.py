# SPDX-License-Identifier: Apache-2.0
"""Where a program waits for the server (ADR-115).

reflop.trace_syncs() and REFLOP_TRACE_SYNCS=1 record each wait with the
code that made it. A wait is a round trip when a request was sent since the
previous wait. The in-process worker's answers are delivered from another
thread after a delay, as in test_fetch_async.py, so waits take real time.

torch._is_all_true and _is_any_true (torch.distributions' argument checks)
run on the server as all and any: one round trip per check, no upload
(PERFORMANCE.md L2)."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import Future

import pytest
import reflop
import torch
from reflop import _syncs
from reflop import session as rsession
from reflop import tensor as rtensor

INDEX = 41
DELAY_S = 0.02


@pytest.fixture(scope="module")
def dev():
    d = reflop.device(index=INDEX, local="cpu")
    sess = rsession.by_index(INDEX)
    conn = sess.conn
    deliver = conn._deliver
    q: queue.Queue = queue.Queue()

    def pump():
        while (env := q.get()) is not None:
            time.sleep(DELAY_S)
            deliver(env)

    t = threading.Thread(target=pump, daemon=True)
    t.start()
    conn._deliver = q.put
    yield d
    try:
        sess.close()
    except Exception:  # noqa: BLE001
        pass
    q.put(None)
    t.join(5)


@pytest.fixture(autouse=True)
def settled(dev):
    reflop.synchronize()
    yield


def _line(offset=0):
    return traceback.extract_stack()[-2].lineno + offset


def test_each_read_is_a_round_trip_at_the_line_that_made_it(dev):
    x = torch.arange(6.0).to(dev)
    with reflop.trace_syncs(print_report=False) as t:
        for _ in range(4):
            (x * 2).sum().item(); line = _line()  # noqa: E702
    assert t.round_trips == 4 and t.waits == 4
    assert t.seconds >= 4 * DELAY_S * 0.8
    (src,) = t.sources
    assert src.what == "aten._local_scalar_dense.default"
    assert src.where[0] == f"{os.path.relpath(__file__)}:{line} in test_each_read_is_a_round_trip_at_the_line_that_made_it"
    assert src.round_trips == 4 and "fetch_async" in src.hint


def test_waits_with_nothing_sent_between_are_one_round_trip(dev):
    x = torch.arange(6.0).to(dev)
    y = (x + 1).sum()
    with reflop.trace_syncs(print_report=False) as t:
        reflop.synchronize()
        reflop.synchronize()
        y.item()
    # The first synchronize waits; the second has nothing in flight; the
    # read sends a request, so it is a round trip of its own.
    assert t.round_trips == 2
    assert t.requests >= 1


def test_a_value_read_before_it_arrives_is_reported_without_a_round_trip(dev):
    x = torch.arange(6.0).to(dev)
    with reflop.trace_syncs(print_report=False) as t:
        a = reflop.fetch_async(x * 3)
        a.result()
    deferred = [s for s in t.sources if "fetch_async" in (s.hint or "") and s.round_trips == 0]
    assert deferred and deferred[0].waits == 1 and deferred[0].seconds > 0
    with reflop.trace_syncs(print_report=False) as t2:
        b = reflop.fetch_async(x * 4)
        t0 = time.time()
        while not b.done() and time.time() - t0 < 5:
            time.sleep(DELAY_S)
        assert b.done()
        b.result()
    assert t2.waits == 0  # it had arrived: no wait


def test_distributions_checks_run_on_the_server(dev, monkeypatch):
    torch.manual_seed(0)
    logits = torch.randn(4, 5)
    d_ref = torch.distributions.Categorical(logits=logits)
    s = d_ref.sample()
    ref = d_ref.log_prob(s)
    rl, rs = logits.to(dev), s.to(dev)
    reflop.synchronize()
    conn = rsession.by_index(INDEX).conn
    uploads = []
    orig = conn.upload
    monkeypatch.setattr(conn, "upload", lambda *a: uploads.append(1) or orig(*a))
    with reflop.trace_syncs(print_report=False) as t:
        d = torch.distributions.Categorical(logits=rl)
        out = d.log_prob(rs)
    # One round trip per check (the constructor's and log_prob's), and no
    # upload: _is_all_true used to run on the client, which fetched the
    # mask, uploaded the result and fetched it again for bool().
    assert t.round_trips == 2
    assert uploads == []
    assert all("torch.distributions" in s.hint for s in t.sources)
    assert torch.equal(out.cpu(), ref)


@pytest.mark.parametrize("fn,expect", [(torch._is_all_true, [True, False, True]),
                                       (torch._is_any_true, [True, True, False])])
def test_is_all_true_and_is_any_true_match_pytorch(dev, fn, expect):
    cases = [torch.tensor([True, True]), torch.tensor([[True], [False]]), torch.tensor([], dtype=torch.bool)]
    if fn is torch._is_any_true:
        cases = [torch.tensor([True, True]), torch.tensor([[True], [False]]), torch.tensor([False])]
    for c, e in zip(cases, expect, strict=True):
        assert fn(c).item() is e
        r = fn(c.to(dev))
        assert r.shape == () and r.dtype == torch.bool and bool(r) is e
    with pytest.raises(RuntimeError):
        fn(torch.tensor([1, 2]).to(dev))


def test_off_outside_the_block(dev):
    x = torch.arange(6.0).to(dev)
    before = rtensor._torch_dispatch
    with reflop.trace_syncs(print_report=False) as t:
        assert _syncs.on and rtensor._torch_dispatch is not before
        x.sum().item()
    assert not _syncs.on and rtensor._torch_dispatch is before
    x.sum().item()
    assert t.round_trips == 1


def test_nested_traces_both_record(dev):
    x = torch.arange(6.0).to(dev)
    with reflop.trace_syncs(print_report=False) as outer:
        x.sum().item()
        with reflop.trace_syncs(print_report=False) as inner:
            x.mean().item()
        assert _syncs.on
    assert (outer.round_trips, inner.round_trips) == (2, 1)


def test_report_names_the_place_and_the_hint(dev, capsys):
    x = torch.arange(6.0).to(dev)
    with reflop.trace_syncs():
        x.sum().item()
    err = capsys.readouterr().err
    assert "1 round trip(s)" in err and "aten._local_scalar_dense.default" in err
    assert "test_sync_trace.py" in err and "hint: " in err
    with reflop.trace_syncs() as t:
        pass
    assert "never waited" in capsys.readouterr().err and t.round_trips == 0


def test_transformers_mask_reads_point_to_gcapture():
    callers = [{"file": "/v/site-packages/transformers/masking_utils.py", "code": "if (diff != 1).any():"}]
    assert "reflop.gcapture" in _syncs._hint("aten.is_nonzero.default", callers, False)


def test_callers_are_the_innermost_code_outside_reflop():
    # Code that reflop calls back (a step under reflop.capture) is where a
    # wait comes from, not the reflop call around it.
    rdir = _syncs._REFLOP_DIR

    def fr(path, name):
        return traceback.FrameSummary(path, 1, name, line="")

    frames = [fr("/u/train.py", "<module>"), fr(rdir + "capture.py", "__call__"), fr("/u/train.py", "step"),
              fr(_syncs._TORCH_DIR or "/t/", "f"), fr(rdir + "tensor.py", "__torch_dispatch__"),
              fr(rdir + "session.py", "flush")]
    callers, entry = _syncs._callers(frames)
    assert [c["func"] for c in callers] == ["f", "step"]
    assert entry == "reflop/tensor.py:__torch_dispatch__"


def test_wait_times_and_counts_a_slow_answer():
    f: Future = Future()
    threading.Timer(0.05, f.set_result, ("ok",)).start()
    with reflop.trace_syncs(print_report=False) as t:
        _syncs.sent()
        assert _syncs.wait(f) == "ok"
    assert t.round_trips == 1 and t.seconds >= 0.04


def test_env_variable_reports_at_exit(tmp_path):
    script = tmp_path / "prog.py"
    script.write_text("import reflop, torch\n"
                      "dev = reflop.device(local='cpu')\n"
                      "x = torch.ones(3).to(dev)\n"
                      "for _ in range(3):\n"
                      "    (x * 2).sum().item()\n")
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = dict(os.environ, REFLOP_TRACE_SYNCS="1", CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=os.pathsep.join([os.path.join(root, "client/python"), os.path.join(root, "server/worker")]))
    r = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert "reflop: 3 round trip(s)" in r.stderr and "prog.py:5 in <module>" in r.stderr
    env["REFLOP_TRACE_SYNCS"] = "0"
    r = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "round trip" not in r.stderr
