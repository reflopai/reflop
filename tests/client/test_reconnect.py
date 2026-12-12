# SPDX-License-Identifier: Apache-2.0
"""RemoteConnection after a dropped connection (BUGS #94).

Regressions: the next request raised SessionLostError("connection is
closed") although the server keeps a dropped session for its TTL and the
client had code to resume it; that code was unreachable. The keepalive
thread also ended at the first drop, nothing ordered concurrent reconnects,
and a request racing close() could reopen the connection.

A fake server stands in for reflopd: each _open() gets a new in-memory
framer, and the test drops it at will.
"""

from __future__ import annotations

import queue
import threading
import time

import pytest
from reflop import client
from reflop._pb import auth_pb2 as apb
from reflop._pb import compute_pb2 as cpb
from reflop._pb import graph_pb2 as gpb
from reflop.config import ServerEntry
from reflop.errors import SessionLostError

SID = b"s" * 16


class FakeFramer:
    def __init__(self, server: FakeServer) -> None:
        self.server, self.q, self.dropped, self.max_frame = server, queue.Queue(), False, 1 << 26

    def write(self, env: cpb.Envelope) -> None:
        if self.dropped:
            raise OSError("write on a dropped connection")
        self.server.handle(self, env)

    def read(self) -> cpb.Envelope:
        env = self.q.get()
        if env is None:
            raise EOFError("connection dropped")
        return env

    def drop(self) -> None:
        if not self.dropped:
            self.dropped = True
            self.q.put(None)

    close = drop

    def diagnostics(self) -> str:
        return ""


class FakeServer:
    def __init__(self) -> None:
        self.framers: list[FakeFramer] = []
        self.resumes: list[bytes] = []
        self.opens: list[cpb.OpenSession] = []
        self.pings: list[FakeFramer] = []
        self.resume_ok = True
        self.lock = threading.Lock()

    def dial(self, entry, key, fp, timeout=None):
        time.sleep(0.01)  # give concurrent reconnects a chance to overlap
        fr = FakeFramer(self)
        with self.lock:
            self.framers.append(fr)
        ar = apb.AuthResult(identity_name="t", identity_id=b"i" * 16)
        ar.capabilities.devices.add().device.kind = gpb.DEVICE_CPU
        return fr, ar

    def handle(self, fr: FakeFramer, env: cpb.Envelope) -> None:
        body = env.WhichOneof("body")
        r = cpb.Envelope(request_id=env.request_id)
        if body == "open_session":
            with self.lock:
                self.opens.append(env.open_session)
            resume = env.open_session.resume_session_id
            if resume:
                with self.lock:
                    self.resumes.append(resume)
                if not self.resume_ok:
                    r.error.code, r.error.message = cpb.ERROR_SESSION_LOST, "no such session"
                    fr.q.put(r)
                    return
            r.session_opened.session_id = SID
            r.session_opened.resumed = bool(resume)
        elif body == "ping":
            with self.lock:
                self.pings.append(fr)
            r.pong.nonce = env.ping.nonce
        elif body == "close_session":
            r.session_closed.SetInParent()
        elif body == "get_usage":
            return  # never answered: a request that stays in flight
        else:
            return
        fr.q.put(r)

    @property
    def current(self) -> FakeFramer:
        return self.framers[-1]


@pytest.fixture
def server(monkeypatch):
    s = FakeServer()
    monkeypatch.setattr(client, "_authenticated_framer", s.dial)
    monkeypatch.setattr(client.RemoteConnection, "KEEPALIVE", 0.05)
    return s


def connect() -> client.RemoteConnection:
    entry = ServerEntry(name="fake", transport="tls", addresses=["127.0.0.1:1"], fingerprint="00" * 32,
                        identity="t")
    return client.RemoteConnection(entry, key=object())


def ping(conn) -> cpb.Envelope:
    return conn.call(cpb.Envelope(ping=cpb.Ping(nonce=7)), timeout=5)


def wait_closed(conn) -> None:
    deadline = time.monotonic() + 5
    while not conn.closed:
        assert time.monotonic() < deadline, "the drop was not noticed"
        time.sleep(0.005)


def test_an_idle_drop_resumes_the_same_session(server):
    conn = connect()
    try:
        server.current.drop()
        wait_closed(conn)
        assert ping(conn).pong.nonce == 7
        assert server.resumes == [SID] and len(server.framers) == 2 and conn.session_id == SID
    finally:
        conn.close()


def test_a_drop_with_a_request_in_flight_loses_the_session(server):
    conn = connect()
    try:
        fut = conn.request(cpb.Envelope(get_usage=cpb.GetUsage()))
        server.current.drop()
        with pytest.raises(SessionLostError):
            fut.result(5)
        with pytest.raises(SessionLostError, match="in flight"):
            ping(conn)
        assert server.resumes == [] and len(server.framers) == 1
    finally:
        conn.close()


def test_keepalive_continues_after_a_reconnect(server):
    conn = connect()
    try:
        server.current.drop()
        wait_closed(conn)
        ping(conn)
        new = server.current
        deadline = time.monotonic() + 5
        while sum(f is new for f in server.pings) < 3:
            assert time.monotonic() < deadline, "no keepalive pings after the reconnect"
            time.sleep(0.01)
    finally:
        conn.close()


def test_concurrent_requests_reconnect_once(server):
    conn = connect()
    try:
        server.current.drop()
        wait_closed(conn)
        errors: list[BaseException] = []

        def go():
            try:
                ping(conn)
            except BaseException as e:  # noqa: BLE001
                errors.append(e)

        threads = [threading.Thread(target=go) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        assert errors == [] and server.resumes == [SID] and len(server.framers) == 2
    finally:
        conn.close()


def test_a_refused_resume_is_final(server):
    conn = connect()
    try:
        server.resume_ok = False
        server.current.drop()
        wait_closed(conn)
        with pytest.raises(SessionLostError, match="no such session"):
            ping(conn)
        with pytest.raises(SessionLostError):
            ping(conn)
        assert server.resumes == [SID]  # one try per drop
    finally:
        conn.close()


def test_nothing_reconnects_after_close(server):
    conn = connect()
    conn.close()
    with pytest.raises(SessionLostError, match="closed"):
        ping(conn)
    n = len(server.framers)
    time.sleep(0.2)  # several keepalive periods
    assert len(server.framers) == n == 1 and server.resumes == []


# GH#237: the client predicts output layouts from the GPU's compute
# capability and says so; without it the server refuses the layouts that
# would differ on an older GPU.
def test_a_new_session_says_its_metas_follow_the_gpu(server):
    conn = connect()
    try:
        assert [o.capability_metas for o in server.opens] == [True]
    finally:
        conn.close()
