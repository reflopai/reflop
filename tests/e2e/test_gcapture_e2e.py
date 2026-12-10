# SPDX-License-Identifier: Apache-2.0
"""reflop.gcapture over a connection whose answers arrive late (ADR-124).

Replays are sent without waiting for their guards, so several are in flight
when one fails. The worker then refuses everything after it until the client
acknowledges (ClearGuardFence, routed by reflopd); the client reruns that
call eagerly and issues the queued calls again. The results must equal the
same steps run eagerly, bit for bit. "local" delivers the in-process
worker's answers from another thread after a delay, in order, as the network
does; "server" runs through a real reflopd (REFLOP_E2E=1).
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
INDEX = 95
DELAY_S = 0.005


@pytest.fixture(scope="module", params=["local", "server"])
def dev(request):
    if request.param == "server":
        if os.environ.get("REFLOP_E2E") != "1":
            pytest.skip("needs a running reflopd (REFLOP_E2E=1)")
        d = reflop.device(index=INDEX + 1)
        sess = rsession.by_index(INDEX + 1)
        yield d
        sess.close()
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
    sess.close()
    q.put(None)
    t.join(5)


def _train(dev, wrap, n=30):
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 4)).to(dev)
    opt = torch.optim.SGD(m.parameters(), lr=1e-2, momentum=0.9)

    def step(x, mask):
        opt.zero_grad(set_to_none=True)
        # transformers' padding check: a host read the step branches on.
        y = m(x) if bool(mask.all()) else m(x * mask[..., None])
        loss = (y**2).mean()
        loss.backward()
        opt.step()
        return loss.detach()

    s = wrap(step)
    g = torch.Generator().manual_seed(1)
    for i in range(n):
        x = torch.randn(8, 16, generator=g)
        mask = (torch.rand(8, generator=g) > 0.3).float() if i in (0, 9, 10, 21) else torch.ones(8)
        loss = s(x.to(dev), mask.to(dev))
    return loss.cpu(), [p.detach().cpu() for p in m.parameters()], s


def test_failed_guards_rerun_and_reissue_in_order(dev):
    el, ep, _ = _train(dev, lambda f: f)
    gl, gp, s = _train(dev, reflop.gcapture)
    assert torch.equal(el, gl) and all(torch.equal(a, b) for a, b in zip(ep, gp))
    assert s.guard_failures == 2 and s.counts["replay"] >= 20
    # The fence was acknowledged: the session runs work as before.
    assert (torch.ones(3).to(dev) * 2).sum().item() == 6.0
