# SPDX-License-Identifier: Apache-2.0
"""GH#356: reflopd tells a client older than it can serve to update, in its reply to Hello.

A client before 0.8.6 refused the DeviceInfo fields of a newer reflopd with "server message has unknown fields".
Released clients show the text of an error that answers Hello, so the update message reaches them; here the current
client says it is 0.8.2 (the same Hello an 0.8.2 client sends) against a running reflopd (REFLOP_E2E=1)."""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("REFLOP_E2E") != "1", reason="needs a running reflopd (REFLOP_E2E=1)")


def test_an_old_client_is_told_to_update(monkeypatch):
    from reflop import client
    from reflop._pb import compute_pb2 as cpb
    from reflop.errors import ReflopRemoteError

    monkeypatch.setattr(client, "_version", lambda: "0.8.2")
    with pytest.raises(ReflopRemoteError) as e:
        client.admin(None)
    assert e.value.code == cpb.ERROR_UNSUPPORTED_VERSION
    assert "(0.8.2) is too old" in str(e.value)
    assert "reflop update" in str(e.value) and "pip install -U reflop" in str(e.value)


def test_the_current_client_connects(monkeypatch):
    from reflop import client

    c = client.admin(None)
    c.close()
