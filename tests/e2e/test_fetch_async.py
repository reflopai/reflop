# SPDX-License-Identifier: Apache-2.0
"""reflop.fetch_async (GH#110): a read that returns at once.

The handle's result() is the value t.cpu() would have returned at that
point, exactly. A request sent before the read that failed makes result()
raise its error instead of returning a value that may be stale (ADR-033);
one sent after the read is left for the next read. As in
test_async_errors.py, the in-process worker's answers are delivered from
another thread after a delay, in order, as the network does.
"""

from __future__ import annotations

import os
import queue
import threading
import time

import pytest
import reflop
import torch
from reflop import session as rsession

DEVICE = "cuda" if torch.cuda.is_available() and os.environ.get("REFLOP_TEST_DEVICE", "cuda") == "cuda" else "cpu"
INDEX = 21
DELAY_S = 0.02


@pytest.fixture(scope="module", params=["local", "server"])
def dev(request):
    if request.param == "server":
        if os.environ.get("REFLOP_E2E") != "1":
            pytest.skip("needs a running reflopd (REFLOP_E2E=1)")
        d = reflop.device(index=INDEX + 1)
        yield d
        try:
            rsession.by_index(INDEX + 1).close()
        except Exception:  # noqa: BLE001 - a test may leave an error unread
            pass
        return
    d = reflop.device(index=INDEX, local=DEVICE)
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
def clean(dev):
    try:
        reflop.synchronize()
    except Exception:  # noqa: BLE001
        pass
    yield


def _local(dev):
    return dev.index == INDEX


def _fail_async(dev, target):
    """A step that rebinds `target` and fails on the server at run time."""
    src = torch.ones(4).to(dev)
    bad = torch.tensor([7]).to(dev)
    target.add_(src[bad].sum())
    reflop.step_boundary()


def _flushed(dev, values):
    a = torch.tensor(values).to(dev)
    reflop.step_boundary()
    reflop.synchronize()
    return a


def test_returns_before_the_answer_arrives(dev):
    if not _local(dev):
        pytest.skip("timing is only controlled in local mode")
    a = _flushed(dev, [1.0, 2.0, 3.0])
    t = time.monotonic()
    h = reflop.fetch_async(a * 2)
    assert time.monotonic() - t < DELAY_S
    assert not h.done()
    assert h.result().tolist() == [2.0, 4.0, 6.0]
    assert h.done()
    assert h.result() is h.result()  # fetched once


def _losses(dev, read, n=12):
    """n captured training steps; each step's loss read with `read`."""
    torch.manual_seed(0)
    m = torch.nn.Linear(6, 3).to(dev)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(8, 6, generator=g).to(dev), torch.randn(8, 3, generator=g).to(dev)

    def step(x, y):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(m(x), y)
        loss.backward()
        opt.step()
        return loss

    f = reflop.capture(step)
    return [read(f(x, y)) for _ in range(n)]


def test_values_are_what_a_blocking_read_returns(dev):
    hs = _losses(dev, reflop.fetch_async)
    got = [h.result() for h in hs]
    want = _losses(dev, lambda t: t.cpu())
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    assert got[-1] < got[0]


@pytest.mark.parametrize("kind", ["eager", "view", "stored", "large"])
def test_every_kind_of_value(dev, kind, monkeypatch):
    a = _flushed(dev, [float(i) for i in range(6)]).reshape(2, 3)
    if kind == "eager":
        t, want = a * 3 + 1, torch.arange(6.0).reshape(2, 3) * 3 + 1
    elif kind == "view":
        t, want = a[:, 1], torch.tensor([1.0, 4.0])
    elif kind == "stored":
        t, want = a, torch.arange(6.0).reshape(2, 3)
    else:
        n = 1 << 18
        t, want = torch.ones(n, device=dev) * 2, torch.full((n,), 2.0)
    assert torch.equal(reflop.fetch_async(t).result(), want)


def test_a_tensor_not_on_reflop_comes_back_as_it_is():
    x = torch.arange(3.0, requires_grad=True)
    h = reflop.fetch_async(x)
    assert h.done() and torch.equal(h.result(), x.detach()) and not h.result().requires_grad
    with pytest.raises(TypeError):
        reflop.fetch_async(3.0)


def test_an_earlier_failure_is_raised_not_a_stale_value(dev):
    a = _flushed(dev, [0.0, 0.0, 0.0])
    _fail_async(dev, a)
    h = reflop.fetch_async(a)  # sent after the failing step, before its answer
    with pytest.raises(reflop.ReflopRemoteError, match="running a graph failed"):
        h.result()
    with pytest.raises(reflop.ReflopRemoteError, match="running a graph failed"):
        h.result()  # the handle keeps saying so
    # Raised once for the session: the next read works, and the failed step changed nothing.
    assert a.cpu().tolist() == [0.0, 0.0, 0.0]


def test_a_later_failure_is_left_for_the_next_read(dev):
    a = _flushed(dev, [1.0, 1.0, 1.0])
    h = reflop.fetch_async(a + 1)
    _fail_async(dev, a)  # sent after the read
    assert h.result().tolist() == [2.0, 2.0, 2.0]
    with pytest.raises(reflop.ReflopRemoteError, match="running a graph failed"):
        reflop.synchronize()


def test_temporary_handles_are_freed(dev):
    if not _local(dev):
        pytest.skip("counts the in-process worker's handles")
    a = _flushed(dev, [1.0, 2.0])
    worker = rsession.by_index(INDEX).conn.worker
    before = len(worker.handles)
    hs = [reflop.fetch_async(a * k) for k in range(20)]
    assert [h.result().tolist() for h in hs] == [[float(k), 2.0 * k] for k in range(20)]
    reflop.step_boundary()
    reflop.synchronize()
    assert len(worker.handles) <= before
