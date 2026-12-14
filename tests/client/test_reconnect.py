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
NEW = b"n" * 16


class FakeFramer:
    def __init__(self, server: FakeServer) -> None:
        self.server, self.q, self.dropped, self.max_frame = server, queue.Queue(), False, 1 << 26
        self.log: list[str] = []  # bodies written, and "resumed" when a resume is answered
        self.drop_on_close = False  # CloseSession drops the connection instead of answering

    def write(self, env: cpb.Envelope) -> None:
        if self.dropped:
            raise OSError("write on a dropped connection")
        self.log.append(env.WhichOneof("body"))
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
        self.resume_delay = 0.0
        self.down = False  # dials fail: the network is still down
        self.closes: list[cpb.CloseSession] = []
        self.lock = threading.Lock()

    def dial(self, entry, key, fp, timeout=None):
        time.sleep(0.01)  # give concurrent reconnects a chance to overlap
        if self.down:
            raise OSError("network is unreachable")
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
            r.session_opened.session_id = resume or (SID if len(self.opens) == 1 else NEW)
            r.session_opened.resumed = bool(resume)
            if resume and self.resume_delay:
                def answer():
                    time.sleep(self.resume_delay)
                    fr.log.append("resumed")
                    fr.q.put(r)
                threading.Thread(target=answer, daemon=True).start()
                return
        elif body == "ping":
            with self.lock:
                self.pings.append(fr)
            r.pong.nonce = env.ping.nonce
        elif body == "close_session":
            with self.lock:
                self.closes.append(env.close_session)
            if fr.drop_on_close:
                fr.drop()
                return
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


# GH#269: a reconnect whose dial fails raises SessionLostError with the real
# cause and keeps the one resume for when the network is back.
def test_a_failed_dial_keeps_the_resume(server):
    conn = connect()
    try:
        server.current.drop()
        wait_closed(conn)
        server.down = True
        with pytest.raises(SessionLostError, match="network is unreachable"):
            ping(conn)
        server.down = False
        assert ping(conn).pong.nonce == 7
        assert server.resumes == [SID] and conn.session_id == SID
    finally:
        conn.close()


# GH#269: while one thread resumes the session on a new connection, another
# thread's request waits for it; sent earlier, it reached a connection that
# had no session yet (UNKNOWN_SESSION).
def test_requests_wait_until_the_session_is_resumed(server):
    conn = connect()
    try:
        server.current.drop()
        wait_closed(conn)
        server.resume_delay = 0.3
        first = threading.Thread(target=ping, args=(conn,))
        first.start()
        deadline = time.monotonic() + 5
        while not server.resumes:
            assert time.monotonic() < deadline
            time.sleep(0.005)
        ping(conn)
        first.join(5)
        log = server.current.log
        assert log.index("resumed") < log.index("ping"), log
    finally:
        conn.close()


# GH#269: a request that sees the drop must see whether this drop can be
# resumed, not the previous drop's answer: both are set under the lock that
# requests register under.
def test_a_drop_is_marked_with_its_resumability(server):
    conn = connect()
    try:
        conn._resumable = False  # as left by an earlier drop
        with conn._lock:
            server.current.drop()
            time.sleep(0.1)
            assert not conn.closed, "closed was set before _resumable"
        wait_closed(conn)
        assert ping(conn).pong.nonce == 7
    finally:
        conn.close()


# GH#268: after a drop, the old session waits on the server and
# RecoverSession refuses it while it runs. new_session (reflop.recover)
# ends it first, keeping its checkpoint, as reflop.resume's takeover does.
def test_a_new_session_after_a_drop_ends_the_waiting_one(server):
    conn = connect()
    try:
        fut = conn.request(cpb.Envelope(get_usage=cpb.GetUsage()))
        server.current.drop()
        with pytest.raises(SessionLostError):
            fut.result(5)
        conn.new_session()
        assert server.resumes == [SID]
        assert [c.keep_checkpoint for c in server.closes] == [True]
        assert conn.session_id == NEW
        # recover() failed: the new session ends and the old one is named
        # again, so that recover() can be retried.
        conn.abandon_session(SID)
        assert [c.keep_checkpoint for c in server.closes] == [True, False]
        assert conn.session_id == SID
    finally:
        conn.close()


# ADR-152: reflop.recover() on a running session first ends it, keeping its
# checkpoint, and only if reflopd holds one (require_checkpoint). A server
# without the capability, or a dropped connection, gets no such close.
def test_end_for_recovery_asks_reflopd_to_keep_a_checkpoint(server):
    conn = connect()
    try:
        conn.end_for_recovery()
        assert server.closes == []  # an older reflopd: nothing sent
        conn.caps.capabilities.append("require_checkpoint")
        conn.end_for_recovery()
        assert [(c.keep_checkpoint, c.require_checkpoint) for c in server.closes] == [(True, True)]
        conn.new_session()
        assert conn.session_id == NEW
        server.current.drop()
        wait_closed(conn)
        conn.end_for_recovery()  # dropped: new_session ends the waiting session instead
        assert len(server.closes) == 1
        # A drop the connection has not noticed yet: the close fails as
        # SessionLostError, and new_session() still gets to reconnect.
        conn.new_session()
        assert conn.session_id == NEW
        server.current.drop_on_close = True
        conn.end_for_recovery()
        wait_closed(conn)
        conn.new_session()
        assert not conn.closed
    finally:
        conn.close()
