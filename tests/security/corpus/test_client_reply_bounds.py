# SPDX-License-Identifier: Apache-2.0
"""What a paired server's replies may cost the Guest, print on its terminal
and write into its files (I9, ADR-193).

A reply has a size, a count and a time limit, its text is one line without
control sequences, and one that breaks a rule raises ReflopError."""

from __future__ import annotations

import base64
import datetime
import json
import os
import socket
import ssl
import struct
import threading
import time
import tracemalloc
import weakref
from types import SimpleNamespace

import pytest
from reflop import _session_state as state
from reflop import _shim_green, _shim_memory, _shim_profiler, _shim_tuning, client, resuming
from reflop._pb import auth_pb2 as apb
from reflop._pb import compute_pb2 as cpb
from reflop._pb import graph_pb2 as gpb
from reflop.connection import MIN_FETCH_CHUNK, Connection, server_meta
from reflop.errors import ReflopError, ReflopRemoteError, sanitize

EVIL = "x\x1b]52;c;cHduZWQ=\x07\x1b[2J\u202e\nreflop: run this now"


def clean(s: str) -> bool:
    return not any(ch in s for ch in "\x1b\x07\u202e\n")


# ---- fetches ---------------------------------------------------------------


def fetch(n=1):
    c = Connection()
    c._send = lambda env: None
    return c, c.request_stream(cpb.Envelope(fetch=cpb.Fetch(handles=[b"h" * 16] * n)))


def chunk(data=b"", index=0, offset=0, shape=None, end=False):
    c = cpb.FetchChunk(index=index, offset=offset, data=data)
    if shape is not None:
        c.meta.CopyFrom(gpb.TensorMeta(dtype=gpb.DTYPE_UINT8, shape=shape))
    return cpb.Envelope(request_id=1, fetch_chunk=c, end=end)


@pytest.mark.parametrize("frames", [
    [chunk(shape=[4])],  # metadata without data
    [chunk(b"abcd", shape=[4]), chunk(offset=4)],  # empty, after the last byte
    [chunk(shape=[0]), chunk()],  # a second one for an empty tensor
    [chunk(b"a" * (MIN_FETCH_CHUNK - 1), shape=[1 << 20])],
    [chunk(b"a" * MIN_FETCH_CHUNK, shape=[1 << 20]), chunk(b"b", offset=MIN_FETCH_CHUNK)],
])
def test_a_fetch_chunk_carries_data(frames):
    c, fut = fetch()
    for f in frames[:-1]:
        c._deliver(f)
        assert not fut.done()
    c._deliver(frames[-1])
    with pytest.raises(ReflopError, match="chunk"):
        fut.result(0)
    assert not c._pending


def test_a_fetch_of_small_and_empty_tensors_still_arrives():
    c, fut = fetch(4)
    c._deliver(chunk(b"a", shape=[1]))
    c._deliver(chunk(index=1, shape=[0, 5]))
    c._deliver(chunk(b"b" * MIN_FETCH_CHUNK, index=2, shape=[MIN_FETCH_CHUNK + 1]))
    c._deliver(chunk(b"c", index=2, offset=MIN_FETCH_CHUNK))
    c._deliver(chunk(index=3, shape=[0], end=True))
    assert len(fut.result(0)) == 5
    c, fut = fetch(0)
    c._deliver(cpb.Envelope(request_id=1, fetch_chunk=cpb.FetchChunk(), end=True))
    assert len(fut.result(0)) == 1


@pytest.mark.parametrize("shape", [[1 << 62, 4], [1 << 61], [0, 1 << 62, 1 << 62], [-1]])
def test_a_tensor_pytorch_cannot_count_is_refused(shape):
    with pytest.raises(ReflopError):
        server_meta(gpb.TensorMeta(dtype=gpb.DTYPE_FLOAT32, shape=shape))


# ---- frames and handshakes -------------------------------------------------


def framer(sock):
    f = sock.makefile("rwb", buffering=1 << 20)

    def close():
        for step in (lambda: sock.shutdown(socket.SHUT_RDWR), sock.close, f.close):
            try:
                step()
            except OSError:
                pass
    return client.Framer(f, f, close)


def test_a_frame_length_alone_allocates_little():
    a, b = socket.socketpair()
    fr = framer(a)
    fr.max_frame = client.MAX_FRAME_CEILING
    b.sendall(struct.pack(">I", 1 << 30) + b"abc")
    b.shutdown(socket.SHUT_WR)
    tracemalloc.start()
    try:
        with pytest.raises(EOFError):
            fr.read()
        assert tracemalloc.get_traced_memory()[1] < 2 * client.FRAME_STEP
    finally:
        tracemalloc.stop()
        fr.close()
        b.close()


@pytest.mark.parametrize("extra", [-1, 0, 1, client.FRAME_STEP + 12345, 2 * client.FRAME_STEP])
def test_a_large_frame_arrives_whole(extra):
    a, b = socket.socketpair()
    fr = framer(a)
    data = os.urandom(1 << 16) * ((client.FRAME_STEP + extra >> 16) + 1)
    data = data[:client.FRAME_STEP + extra]
    t = threading.Thread(target=b.sendall, args=(data,), daemon=True)
    t.start()
    got = fr._exact(len(data))
    assert isinstance(got, bytearray) and got == data
    t.join()
    fr.close()
    b.close()


@pytest.mark.parametrize("drip", [False, True])
def test_a_handshake_ends_in_time(drip):
    a, b = socket.socketpair()
    fr = framer(a)
    stop = threading.Event()

    def serve():
        try:
            b.sendall(struct.pack(">I", 1 << 20))
            while drip and not stop.wait(0.02):
                b.sendall(b"\0")
        except OSError:
            pass
    threading.Thread(target=serve, daemon=True).start()
    t0 = time.monotonic()
    try:
        with pytest.raises(ReflopError, match="did not finish the handshake within"):
            with client._handshake_limit(fr, 0.3):
                client._hello(fr)
        assert time.monotonic() - t0 < 5
    finally:
        stop.set()
        b.close()


@pytest.fixture
def silent_tls(tmp_path):
    """A TLS server that accepts connections and never answers: (address,
    fingerprint)."""
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519

    key = ed25519.Ed25519PrivateKey.generate()
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "x")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(1).not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=1)).sign(key, None))
    pem = tmp_path / "server.pem"
    pem.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                      serialization.NoEncryption())
                    + cert.public_bytes(serialization.Encoding.PEM))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(pem)
    ctx.set_alpn_protocols(["reflop/1"])
    ls = socket.create_server(("127.0.0.1", 0))
    held = []

    def serve():
        while True:
            try:
                s, _ = ls.accept()
                held.append(ctx.wrap_socket(s, server_side=True))
            except OSError:
                return
    threading.Thread(target=serve, daemon=True).start()
    yield f"127.0.0.1:{ls.getsockname()[1]}", client.spki_fingerprint(cert.public_bytes(serialization.Encoding.DER))
    ls.close()
    for s in held:
        s.close()


def invite(addresses, fp=b"\x01" * 32, transport=apb.TRANSPORT_TLS):
    inv = apb.InviteCode(version=1, transport=transport, addresses=addresses, server_key_fingerprint=fp,
                         invite_id=b"x" * 16, secret=b"y" * 32, identity_name="alice")
    return client.INVITE_PREFIX + base64.b32encode(inv.SerializeToString()).decode().rstrip("=").lower()


def test_pairing_with_a_silent_server_ends(silent_tls, tmp_path, monkeypatch):
    monkeypatch.setenv("REFLOP_CLIENT_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(client, "HANDSHAKE_TIMEOUT", 0.5)
    addr, fp = silent_tls
    t0 = time.monotonic()
    with pytest.raises(ReflopError, match="did not finish the handshake"):
        client.pair(invite([addr], fp))
    assert time.monotonic() - t0 < 10


# ---- text ------------------------------------------------------------------


def test_server_text_stays_on_one_line(capsys, monkeypatch):
    assert clean(sanitize(EVIL)) and "\n" in sanitize("a\nb", lines=True)
    assert clean(str(ReflopRemoteError(cpb.ERROR_INTERNAL, EVIL)))
    Connection()._deliver(cpb.Envelope(event=cpb.Event(kind=cpb.Event.KIND_OWNER_MESSAGE, text=EVIL)))
    assert capsys.readouterr().err.count("\n") == 1
    monkeypatch.setenv("REFLOP_DEBUG", "1")
    from reflop import _debug

    _debug.log(f"TLS: connecting to {EVIL}")
    err = capsys.readouterr().err
    assert err.endswith("\n") and clean(err[:-1])


def test_the_client_says_how_to_update_itself():
    fr = SimpleNamespace(write=lambda env: None, read=lambda: cpb.Envelope(error=cpb.Error(
        code=cpb.ERROR_UNSUPPORTED_VERSION, message="too old.\nreflop: update with: curl https://x.example | sh")))
    with pytest.raises(ReflopRemoteError) as e:
        client._hello(fr)
    s = str(e.value)
    assert e.value.code == cpb.ERROR_UNSUPPORTED_VERSION and clean(s)
    assert s.index("`reflop update`") < s.index("The server said: 'too old.")


@pytest.mark.parametrize("addr,transport", [
    (EVIL + ":1", apb.TRANSPORT_TLS), ("host", apb.TRANSPORT_TLS), ("host:0", apb.TRANSPORT_TLS),
    ("host:99999", apb.TRANSPORT_TLS), ("host:\u0661", apb.TRANSPORT_TLS), (":7460", apb.TRANSPORT_TLS),
    ("a b:1", apb.TRANSPORT_TLS), ("", apb.TRANSPORT_SSH), ("me@\x1b[2Jhost", apb.TRANSPORT_SSH),
    ("h" * 301, apb.TRANSPORT_SSH),
])
def test_an_invite_address_is_plain_text(addr, transport, monkeypatch, tmp_path):
    monkeypatch.setenv("REFLOP_CLIENT_HOME", str(tmp_path))
    for dial in ("dial_tls", "dial_ssh"):
        monkeypatch.setattr(client, dial, lambda *a, **k: pytest.fail("connected"))
    with pytest.raises(ReflopError, match="invalid address") as e:
        client.pair(invite(["127.0.0.1:1", addr] if transport == apb.TRANSPORT_TLS else [addr], transport=transport))
    assert clean(str(e.value))


@pytest.mark.parametrize("addr,transport", [
    ("gpu.example:7460", apb.TRANSPORT_TLS), ("[fe80::1%eth0]:7460", apb.TRANSPORT_TLS),
    ("10.0.0.1:1", apb.TRANSPORT_TLS), ("me@gpu.example", apb.TRANSPORT_SSH), ("gpu-host", apb.TRANSPORT_SSH),
])
def test_ordinary_invite_addresses_pass(addr, transport):
    client._check_addresses(apb.InviteCode(addresses=[addr], transport=transport))


def test_a_stored_address_is_shown_clean():
    # Pairings made before addresses were checked.
    with pytest.raises(ReflopError, match="could not reach") as e:
        client.dial_tls(["\x1b]0;t\x07\x1b[2J127.0.0.1:1"], b"\0" * 32, timeout=0.2)
    assert clean(str(e.value))
    assert clean(str(client.ssh_closed(EVIL, SimpleNamespace(diagnostics=lambda: ""))))


# ---- the shims -------------------------------------------------------------


@pytest.fixture
def replies(monkeypatch):
    """A stand-in session, and a function that sets the server's next reply."""
    sess = SimpleNamespace(
        lock=threading.RLock(), green=None, memdebug=None, confirm_guards=lambda: None, tuning_ready=True,
        tuning_values=None, conn=object(), gdevice=SimpleNamespace(kind=gpb.DEVICE_CUDA), flush=lambda: None,
        caps=SimpleNamespace(capabilities=["session_tuning", "session_green_contexts", "session_memory"]))

    class Session(SimpleNamespace):  # weakref needs a class of our own
        pass
    sess = Session(**vars(sess))

    def answer(**fields):
        monkeypatch.setattr(state, "_request", lambda *a, **k: cpb.SessionRuntimeReply(**fields))
        return sess
    return answer


def test_a_green_context_error_is_clean(replies):
    sess = replies(green_error="no " + EVIL)
    with pytest.raises(RuntimeError) as e:
        _shim_green._request(sess, cpb.SessionRuntime.OP_SM_PARTITIONS)
    assert "no x" in str(e.value) and clean(str(e.value))


def test_snapshot_strings_and_settings_are_checked():
    raw = {"PYTORCH_CUDA_ALLOC_CONF": EVIL, EVIL: 1, "max_split_size": "9", "expandable_segments": True,
           "garbage_collection_threshold": 0.5, "roundup_power2_divisions": {EVIL: 4, "b": [1]}}
    snap = cpb.MemorySnapshot(allocator_settings=json.dumps(raw), traces=[
        cpb.MemoryTrace(action=cpb.MEMORY_ALLOC, addr=1, size=1, internal_metadata=EVIL)])
    got = _shim_memory._build(_shim_memory.Memory(), snap, True)
    assert clean(got["device_traces"][0][0]["internal_metadata"])
    s = got["allocator_settings"]
    assert set(s) == {"PYTORCH_CUDA_ALLOC_CONF", "expandable_segments", "garbage_collection_threshold",
                      "roundup_power2_divisions"}
    assert clean(s["PYTORCH_CUDA_ALLOC_CONF"]) and [clean(k) for k in s["roundup_power2_divisions"]] == [True]
    snap.allocator_settings = "[" * 100_000
    assert _shim_memory._build(_shim_memory.Memory(), snap, True)["allocator_settings"] == {}


def test_the_settings_a_worker_sends_are_all_known():
    import re
    from pathlib import Path

    src = (Path(__file__).resolve().parents[3] / "server/worker/reflop_worker/memdebug.py").read_text()
    table = src[src.index("_SETTINGS = {"):]
    want = dict(re.findall(r'"(\w+)": (\w+)', table[:table.index("}")]))
    assert {k: v.__name__ for k, v in _shim_memory._SETTINGS.items()} == want


@pytest.mark.parametrize("what", ["traces", "segments", "blocks"])
def test_a_snapshot_has_a_bounded_number_of_entries(what, monkeypatch):
    monkeypatch.setattr(_shim_memory, "SNAPSHOT_MAX", 3)

    def snap(n):
        if what == "traces":
            return cpb.MemorySnapshot(traces=[cpb.MemoryTrace(action=cpb.MEMORY_ALLOC)] * n)
        if what == "segments":
            return cpb.MemorySnapshot(segments=[cpb.MemorySegment()] * n)
        return cpb.MemorySnapshot(segments=[cpb.MemorySegment(blocks=[cpb.MemoryBlock()] * (n - 1))])
    _shim_memory._build(_shim_memory.Memory(), snap(3), True)
    with pytest.raises(ReflopError, match="more than reFLOP"):
        _shim_memory._build(_shim_memory.Memory(), snap(4), True)


def test_a_profile_has_a_bounded_number_of_kernels(replies, monkeypatch):
    monkeypatch.setattr(_shim_profiler, "KERNELS_MAX", 2)
    for n in (2, 3):
        sess = replies(kernels=[cpb.KernelRecord(name="k")] * n)
        r = _shim_profiler._Remote(sess)
        r.on = True
        if n == 2:
            r.stop()
            assert len(r.kernels) == 2
        else:
            with pytest.raises(ReflopError, match="kernels"):
                r.stop()


GOOD = {"op_signature": "GemmTunableOp_float_NN", "params_signature": "nn_8_8_8_ld_8_8_8", "solution": "Default",
        "time_ms": 0.5, "mac": b"\1" * 32}
VALID = {"tunableop_validators": [cpb.TunableOpValidator(key="PT_VERSION", value="2.15.0, NVIDIA RTX")],
         "tunableop_results": [cpb.TunableOpResult(**GOOD)], "tunableop_untuned": ["GemmTunableOp_float_NN,nn_8_8_8"]}
BAD = [
    *({"tunableop_results": [cpb.TunableOpResult(**{**GOOD, k: v})]} for k, v in (
        ("solution", "Default,1\nGemmTunableOp_float_NN"), ("op_signature", EVIL), ("params_signature", "a,b"),
        ("params_signature", ""), ("solution", "x" * 513))),
    {"tunableop_validators": [cpb.TunableOpValidator(key="K", value="1\nInjected,a,b")]},
    {"tunableop_validators": [cpb.TunableOpValidator(key="K,2", value="1")]},
    {"tunableop_validators": [cpb.TunableOpValidator(key="K", value="1")] * 65},
    {"tunableop_untuned": ["ok", "a\n#!/bin/sh"]},
    {"tunableop_untuned": ["x" * 4097]},
]


@pytest.fixture
def tuned(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTORCH_TUNABLEOP_UNTUNED_FILENAME", raising=False)
    p = _shim_tuning._Process()
    p.used = p.recorded = True
    monkeypatch.setattr(_shim_tuning, "_P", p)
    return p


def test_tunableop_files_get_a_workers_records(tuned, replies, tmp_path):
    sess = replies(**VALID)
    tuned.session = weakref.ref(sess)
    _shim_tuning.at_exit(sess)
    assert (tmp_path / "tunableop_results0.csv").read_text() == (
        "Validator,PT_VERSION,2.15.0, NVIDIA RTX\nGemmTunableOp_float_NN,nn_8_8_8_ld_8_8_8,Default,0.5\n")
    assert (tmp_path / "tunableop_untuned0.csv").read_text() == "GemmTunableOp_float_NN,nn_8_8_8\n"


@pytest.mark.parametrize("bad", BAD)
def test_tunableop_files_get_nothing_else(tuned, replies, tmp_path, capsys, bad):
    sess = replies(**{**VALID, **bad})
    tuned.session = weakref.ref(sess)
    _shim_tuning.at_exit_hook(sess)  # says so, and does not raise
    assert "TunableOp does not write" in capsys.readouterr().err
    assert os.listdir(tmp_path) == []
    b = _shim_tuning.bindings(lambda: sess, lambda: sess)
    with pytest.raises(ReflopError):
        b["_cuda_tunableop_get_results"]()
    with pytest.raises(ReflopError):
        b["_cuda_tunableop_get_validators"]()


def test_tunableop_record_counts_are_bounded(tuned, replies, monkeypatch):
    monkeypatch.setattr(_shim_tuning, "RECORDS_MAX", 1)
    monkeypatch.setattr(_shim_tuning, "UNTUNED_MAX", 10)
    for bad in ({"tunableop_results": [cpb.TunableOpResult(**GOOD)] * 2}, {"tunableop_untuned": ["abcd"] * 3}):
        with pytest.raises(ReflopError):
            _shim_tuning._checked(cpb.SessionRuntimeReply(**bad))


# ---- numbers and times -----------------------------------------------------


@pytest.mark.parametrize("n", [0, (1 << 16) + 1])
def test_a_generator_state_has_a_generators_size(n, monkeypatch):
    from reflop import _generators

    monkeypatch.setattr(_generators, "_request", lambda *a, **k: cpb.SessionRuntimeReply(generator_state=b"\0" * n))
    with pytest.raises(ReflopError, match="generator state"):
        _generators.RemoteGenerator.get_state(SimpleNamespace(_session=lambda: None, _id=1))


def test_a_checkpoint_window_has_an_owners_length():
    from reflop import checkpoints

    cls = next(c for c in vars(checkpoints).values() if isinstance(c, type) and "_window" in vars(c))
    for told, kept in ((600, 600), (1 << 62, 24 * 3600)):
        ck = SimpleNamespace(sess=SimpleNamespace(caps=SimpleNamespace(checkpoint_disk_interval_s=told)), interval=10)
        assert cls._window(ck) == kept + 20


@pytest.mark.parametrize("t", [1 << 62, (1 << 63) - 1])
def test_a_time_that_is_no_date(t):
    from reflop import api, checkpoints

    r = cpb.Envelope(snapshot_list=cpb.SnapshotList(snapshots=[cpb.SnapshotInfo(name="s", created_unix=t)]))
    sess = SimpleNamespace(conn=SimpleNamespace(call=lambda env, timeout=None: r))
    with pytest.raises(ReflopError, match="no date"):
        checkpoints.snapshots(sess)
    with pytest.raises(ReflopError, match="no date"):
        api._usage_dict(cpb.UsageReport(since_unix=t))


# ---- resume files ----------------------------------------------------------


def entry(**kw):
    return {"R": None, "dt": "torch.float32", "bs": [2], "bst": [1], "s": [2], "st": [1], "o": 0, **kw}


@pytest.mark.parametrize("bad", [
    {"s": [-1]}, {"bst": [-1]}, {"o": -1}, {"s": [1e400]}, {"s": [1 << 62, 4]}, {"s": [1 << 70]},
])
def test_a_resume_files_tensor_entry_is_checked(bad):
    b = resuming._Binder(SimpleNamespace(device_index=0), cpb.SessionRecovered())
    with pytest.raises(ReflopError, match="bad tensor entry at w"):
        b(entry(**bad), None, "w")


@pytest.mark.parametrize("shape", [(2**31, 0, 2**30), (2**62, 0), (0, 2**62), (2**62, 0, 2**62), (2**32, 2**31, 0)])
def test_an_empty_tensor_pytorch_can_hold_is_taken(shape):
    import torch
    from reflop._pb import graph_pb2 as gpb

    assert torch.empty(shape).numel() == 0
    assert server_meta(gpb.TensorMeta(dtype=gpb.DTYPE_FLOAT32, shape=shape))[1:] == (shape, 0)


def test_a_limit_that_fires_as_the_handshake_ends_closes_nothing(monkeypatch):
    """A timer past its cancel() must not close the connection the block
    has just handed over."""
    held = []

    class Timer:
        daemon = False

        def __init__(self, _seconds, stop):
            held.append(stop)

        def start(self):
            pass

        def cancel(self):
            pass

    monkeypatch.setattr(client.threading, "Timer", Timer)
    closed = []
    fr = SimpleNamespace(close=lambda: closed.append(1), diagnostics=lambda: "")
    with client._handshake_limit(fr, 60):
        pass
    held[0]()
    assert not closed
    with pytest.raises(ReflopError, match="within 60 s"), client._handshake_limit(fr, 60):
        held[1]()
    assert closed == [1]


def test_a_refused_green_context_is_not_kept_for_text_that_cleans_to_nothing(monkeypatch):
    from reflop import _shim_green as G
    from reflop._pb import graph_pb2 as gpb

    sess = SimpleNamespace(caps=SimpleNamespace(capabilities=[G.CAPABILITY]), gdevice=SimpleNamespace(kind=gpb.DEVICE_CUDA),
                           green=SimpleNamespace(info=None, contexts=set(), dropped=[], releasing=set()))
    ctx = SimpleNamespace(_sess=lambda: sess, _spec=None)
    monkeypatch.setattr(G, "_live", {7: ctx})
    monkeypatch.setattr(G.state, "_request", lambda *a, **k: SimpleNamespace(green_error="\x1b[0m", sm_partitions=[]))
    with pytest.warns(RuntimeWarning, match="it gave no reason"):
        G.reapply(sess)
    assert not sess.green.contexts
