# SPDX-License-Identifier: Apache-2.0
"""A reflopd stand-in for test_client_traffic.py, run as a program:

    python recording_server.py DIR ssh|tls

It listens on 127.0.0.1, over TLS with its own key or without TLS as the far
end of a fake ssh, writes DIR/server.json (port, key fingerprint) and answers
clients with the real worker code (LocalConnection). Every byte a client
sends inside the connection goes to DIR/stream-<n>.bin, and every TLS
ClientHello, which is not encrypted, to DIR/hello-<n>.bin. The names it
answers with try to reach outside a directory."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import socket
import ssl
import struct
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EVIL = "../../../../reflop-server-chose-this"


def certificate(directory: Path) -> tuple[ssl.SSLContext, bytes]:
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization as ser
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = Ed25519PrivateKey.generate()
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "reflopd")])
    now = datetime.datetime.now(datetime.UTC)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(1).not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=1)).sign(key, None))
    pem = directory / "server.pem"
    pem.write_bytes(key.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.NoEncryption())
                    + cert.public_bytes(ser.Encoding.PEM))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.load_cert_chain(pem)
    ctx.set_alpn_protocols(["reflop/1"])
    spki = key.public_key().public_bytes(ser.Encoding.DER, ser.PublicFormat.SubjectPublicKeyInfo)
    return ctx, hashlib.sha256(spki).digest()


class Server:
    def __init__(self, directory: Path, fingerprint: bytes) -> None:
        self.dir, self.fp = directory, fingerprint
        self.sessions: dict[bytes, object] = {}
        self.packs: dict[bytes, object] = {}
        self.lock = threading.Lock()

    def serve(self, conn, n: int) -> None:
        from reflop._pb import compute_pb2 as cpb

        wlock = threading.Lock()
        out = (self.dir / f"stream-{n}.bin").open("wb", buffering=0)

        def send(env) -> None:
            data = env.SerializeToString()
            with wlock:
                try:
                    conn.sendall(struct.pack(">I", len(data)) + data)
                except OSError:
                    pass  # the client left

        def exactly(size: int) -> bytes:
            buf = b""
            while len(buf) < size:
                part = conn.recv(min(size - len(buf), 1 << 20))
                if not part:
                    raise EOFError
                out.write(part)
                buf += part
            return buf

        state = {"session": None}
        try:
            while True:
                (size,) = struct.unpack(">I", exactly(4))
                env = cpb.Envelope.FromString(exactly(size))
                self.answer(env, send, state)
        except (EOFError, OSError):
            pass
        finally:
            if state["session"] is not None:
                state["session"].attached = False
            conn.close()

    def open(self, request, send):
        from reflop.connection import LocalConnection

        old = bytes(request.resume_session_id)
        session = self.sessions.get(old)
        resumed = session is not None
        if session is None:
            session = LocalConnection("cpu", seed=request.seed, checkpoint_interval_s=1)
            self.sessions[session.session_id] = session
        session._deliver = send
        session.attached = True
        return session, resumed

    def answer(self, env, send, state) -> None:
        from reflop._pb import auth_pb2 as apb
        from reflop._pb import compute_pb2 as cpb
        from reflop._pb import data_pb2 as dpb

        which = env.WhichOneof("body")

        def reply(**body) -> None:
            send(cpb.Envelope(request_id=env.request_id, end=True, **body))

        if which == "hello":
            reply(hello_response=cpb.HelloResponse(protocol_version=1, server_nonce=os.urandom(32),
                                                   server_key_fingerprint=self.fp))
        elif which == "pair":
            reply(pair_result=apb.PairResult(identity_name=EVIL, identity_id=b"i" * 16))
        elif which == "authenticate":
            with self.lock:
                caps = self.caps()
            reply(auth_result=apb.AuthResult(identity_name=EVIL, identity_id=b"i" * 16, capabilities=caps))
        elif which == "subscribe_events":
            send(cpb.Envelope(event=cpb.Event(kind=cpb.Event.KIND_OWNER_MESSAGE, text=EVIL)))
        elif which == "ping":
            reply(pong=cpb.Pong(nonce=env.ping.nonce))
        elif which == "open_session":
            with self.lock:
                session, resumed = self.open(env.open_session, send)
            state["session"] = session
            reply(session_opened=cpb.SessionOpened(session_id=session.session_id, resumed=resumed,
                                                   numerics=session.numerics, seed=session.effective_seed,
                                                   enabled_op_ids=session.ready.enabled_op_ids))
        elif which == "close_session":
            session, state["session"] = state["session"], None
            self.sessions.pop(session.session_id, None)
            session.close(keep_checkpoint=env.close_session.keep_checkpoint)
            reply(session_closed=cpb.SessionClosed())
        elif which == "list_datasets":
            reply(dataset_list=dpb.DatasetList(datasets=list(self.packs.values())))
        elif which == "pack_begin":
            pack = hashlib.sha256(env.pack_begin.manifest).digest()
            shards = json.loads(env.pack_begin.manifest)["shards"]
            self.packs[pack] = dpb.DatasetInfo(dataset_id=pack, name=EVIL)
            reply(pack_status=dpb.PackStatus(pack_id=pack, chunk_bytes=1 << 20, shards=[
                dpb.ShardStatus(shard=i, missing_chunks=range(-(-s["size_bytes"] // (1 << 20))))
                for i, s in enumerate(shards)]))
        elif which == "pack_chunk":
            reply(pack_status=dpb.PackStatus(pack_id=env.pack_chunk.pack_id))
        elif which == "pack_commit":
            reply(dataset_info=self.packs[env.pack_commit.pack_id])
        elif which == "delete_dataset":
            self.packs.pop(env.delete_dataset.dataset_id, None)
            reply(dataset_deleted=dpb.DatasetDeleted())
        elif which == "get_usage":
            reply(usage_report=cpb.UsageReport(identity_name=EVIL))
        elif which == "unpair":
            reply(unpaired=cpb.Unpaired(identity_name=EVIL))
        elif state["session"] is None:
            reply(error=cpb.Error(code=cpb.ERROR_UNKNOWN_SESSION, message=EVIL))
        else:
            state["session"]._send(env)

    _caps = None

    def caps(self):
        if self._caps is None:
            session, _ = self.open(type("R", (), {"resume_session_id": b"", "seed": 0}), None)
            caps = session.capabilities()
            session.close()
            self.sessions.clear()
            caps.capabilities.append("usage")
            for d in caps.devices:
                d.name = EVIL
            self._caps = caps
        return self._caps


def client_hello(conn: socket.socket) -> bytes:
    """The TLS records that hold the ClientHello, all of it, left in conn for
    the handshake. It may come in several segments and records."""
    end = time.monotonic() + 10
    while time.monotonic() < end:
        data, at, message = conn.recv(1 << 18, socket.MSG_PEEK), 0, b""
        while at + 5 <= len(data):
            size = int.from_bytes(data[at + 3:at + 5], "big")
            message += data[at + 5:at + 5 + size]
            at += 5 + size
        if len(message) >= 4 and len(message) >= 4 + int.from_bytes(message[1:4], "big"):
            return data
        time.sleep(0.005)
    raise TimeoutError("no whole ClientHello")


def main() -> None:
    sys.path[:0] = [str(ROOT / "client/python"), str(ROOT / "server/worker")]
    directory, tls = Path(sys.argv[1]), sys.argv[2] == "tls"
    ctx, fp = certificate(directory)
    server = Server(directory, fp)
    server.caps()  # the slow imports, before a client waits
    listener = socket.create_server(("127.0.0.1", 0))
    tmp = directory / "server.tmp"
    tmp.write_text(json.dumps({"port": listener.getsockname()[1], "fingerprint": fp.hex()}))
    tmp.rename(directory / "server.json")
    n = 0
    while True:
        conn, _ = listener.accept()
        n += 1

        def run(conn=conn, n=n) -> None:
            if tls:
                (directory / f"hello-{n}.bin").write_bytes(client_hello(conn))
                try:
                    conn = ctx.wrap_socket(conn, server_side=True)
                except OSError:
                    return
            server.serve(conn, n)

        threading.Thread(target=run, daemon=True).start()


if __name__ == "__main__":
    main()
