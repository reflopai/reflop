# SPDX-License-Identifier: Apache-2.0
"""GH#325: a forked child lets go of the parent's stream without touching it.

Framer.close() shuts a TLS socket down for both processes, or kills the
ssh process the parent talks through, and a write from the child would land
in the parent's stream. After abandon() in the child, both do nothing to
the parent's side.
"""

from __future__ import annotations

import os
import socket
import sys

import pytest
from reflop._pb import compute_pb2 as cpb
from reflop.client import Framer

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")


def test_abandoned_framer_leaves_the_parents_stream_open():
    ours, server = socket.socketpair()
    # As dial_tls makes it: a buffered file with no fileno() of its own.
    f = ours.makefile("rwb", buffering=1 << 20)
    closed = []

    def close():
        closed.append(os.getpid())
        ours.shutdown(socket.SHUT_RDWR)

    fr = Framer(f, f, close, fds=(ours.fileno(),))
    pid = os.fork()
    if pid == 0:
        try:
            fr.abandon()
            if not os.path.samestat(os.fstat(ours.fileno()), os.stat(os.devnull)):
                os._exit(5)
            try:
                fr.write(cpb.Envelope(request_id=99))  # reaches /dev/null, never the parent's stream
            except OSError:
                pass  # send() on /dev/null: ENOTSOCK
            fr.close()
            code = 0 if not closed else 3
        except BaseException:  # noqa: BLE001 - reported through the exit status
            code = 4
        os._exit(code)
    _, status = os.waitpid(pid, 0)
    assert status == 0
    # The server got nothing from the child, and the parent's stream works.
    server.settimeout(5)
    fr.write(cpb.Envelope(request_id=7))
    server_fr = Framer(server.makefile("rb", buffering=0), server.makefile("wb", buffering=0), lambda: None)
    assert server_fr.read().request_id == 7
    server_fr.write(cpb.Envelope(request_id=8))
    assert fr.read().request_id == 8
    fr.close()
    assert closed == [os.getpid()]
    server.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
