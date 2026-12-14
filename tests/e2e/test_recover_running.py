# SPDX-License-Identifier: Apache-2.0
"""reflop.recover() on a session that still runs (GH#214, ADR-152). Without a
checkpoint on the Owner (CI's reflopd has checkpoints off) the session keeps
running: reflopd refuses CloseSession.require_checkpoint and nothing is lost
beyond what the failed request lost. tests/client/test_checkpoints.py
covers the rollback itself with the in-process worker."""

from __future__ import annotations

import os

import pytest
import reflop
import torch
from reflop import session as rsession

INDEX = 21


@pytest.fixture(params=["local", "server"])
def dev(request):
    if request.param == "server":
        if os.environ.get("REFLOP_E2E") != "1":
            pytest.skip("needs a running reflopd (REFLOP_E2E=1)")
        d = reflop.device(index=INDEX)
    else:
        d = reflop.device(index=INDEX, local="cpu")
    yield d
    try:
        rsession.by_index(INDEX).close()
    except Exception:  # noqa: BLE001 - a test may leave an error unread
        pass


def test_recover_without_a_checkpoint_keeps_the_session_running(dev):
    sess = rsession.by_index(INDEX)
    old = sess.conn.session_id
    v = (torch.ones(3) * 3).to(dev)
    w = torch.ones(512, 1024).to(dev)  # 2 MiB: written in place (ADR-120)
    bad = torch.tensor([10_000]).to(dev)
    w.mul_(2)
    with pytest.raises(reflop.ReflopRemoteError, match="updating in place are lost"):
        torch.index_select(w, 0, bad).cpu()
    with pytest.raises(reflop.ReflopError, match="cannot recover: the Owner holds no checkpoint of this session"):
        reflop.recover()
    assert sess.conn.session_id == old
    assert torch.equal(v.cpu(), torch.full((3,), 3.0))
    assert torch.equal((v + v).cpu(), torch.full((3,), 6.0))
