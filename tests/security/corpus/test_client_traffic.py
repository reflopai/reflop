# SPDX-License-Identifier: Apache-2.0
"""What leaves the Guest, recorded where it leaves (I12), and what a server
can do to the Guest's files and process (I9).

The clients here are real processes that pair, train, save, resume after a
dropped connection, push a dataset and run a script under `reflop run`, over
TLS and over ssh, against recording_server.py. The recording is every byte
inside the connection, the TLS ClientHello, and ssh's arguments and
environment changes."""

from __future__ import annotations

import base64
import getpass
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# Every string and bytes field a client message can carry, and why it says
# nothing about the Guest's machine. A field added to the protocol fails
# test_every_text_field_a_client_can_send_is_listed until it is here too (I12).
FIELDS = {
    # The handshake: this client's kind and version, keys, signatures, and the
    # Owner's own invite and GPU ids.
    "Hello.client_kind", "Hello.client_version",
    "Pair.invite_id", "Pair.public_key", "Pair.mac", "Pair.signature", "Pair.gpu_uuid",
    "Authenticate.public_key", "Authenticate.signature",
    # Identifiers: random, or made by the server.
    "OpenSession.resume_session_id", "RecoverSession.from_session_id", "Execute.graph_hash", "Binding.handle",
    "OutputSpec.handle", "UploadTensor.handle", "Fetch.handles", "Free.handles", "Snapshot.handles",
    "Restore.handles", "Tags.handle", "SessionRuntime.annotate_handle", "SessionRuntime.free_handles",
    "DatasetBinding.dataset_id", "DeleteDataset.dataset_id", "PackChunk.pack_id", "PackCommit.pack_id",
    # Tensors, their checksums and random generator states.
    "UploadTensor.data", "UploadTensor.sha256", "SmallTensor.data", "PackChunk.data", "PackChunk.sha256",
    "GeneratorRequest.state", "SessionRuntime.rng_state",
    # Names the Guest gave things for the server, and one of a fixed list.
    "Snapshot.name", "Snapshot.keys", "Restore.name", "Restore.keys", "DescribeSnapshot.name", "DeleteSnapshot.name",
    "Checkpoint.tag", "PackBegin.name", "PackBegin.manifest", "DatasetBinding.tensor", "NativeBaseline.workload",
    # TunableOp results the Owner's worker measured and signed.
    "SessionRuntime.tunableop_macs", "TunableOpResult.mac", "TunableOpResult.op_signature",
    "TunableOpResult.params_signature", "TunableOpResult.solution", "TunableOpValidator.key",
    "TunableOpValidator.value",
}

# The sitecustomize of every Python process of the run: the client, and the
# script `reflop run` starts, whose own sitecustomize runs this one first. It
# reports the files the process wrote and the names it unpickled.
AUDIT = r'''
import atexit, json, os, sys

def install(directory):
    writes, unpickled = [], []

    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            mode, flags = args[1], args[2] or 0
            if (isinstance(mode, str) and set(mode) & set("wax+")) or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
                writes.append(os.path.abspath(os.fsdecode(args[0])))
        elif event in ("os.rename", "os.mkdir", "os.symlink", "os.link"):
            writes.append(os.path.abspath(os.fsdecode(args[0] if event == "os.mkdir" else args[1])))
        elif event == "pickle.find_class":
            unpickled.append(".".join(map(str, args)))

    def report():  # registered first, so it runs last
        out = json.dumps({"argv": sys.orig_argv[1:], "unpickled": unpickled,
                          "writes": [w for w in writes if "__pycache__" not in w]})
        with open(os.path.join(directory, f"{os.getpid()}.json"), "w") as f:
            f.write(out)

    atexit.register(report)
    sys.addaudithook(audit)

install(os.environ["TRAFFIC_AUDIT"])
'''

CLIENT = r'''
import pathlib, sys, time
import torch
import reflop
from reflop.cli.main import main
from reflop.data import write_pack

def cli(*argv):
    rc = main(list(argv))
    assert rc in (0, None), (argv, rc)

class PrivateArchitecture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.private_layer = torch.nn.Linear(4, 4)
        self.norm = torch.nn.BatchNorm1d(4)

    def forward(self, x):
        return self.norm(self.private_layer(x)).relu()

cli("pair", sys.argv[1], "--name", "privatepairing")
dev = reflop.device()
model = PrivateArchitecture().to(dev)
opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

def step():
    loss = model(torch.randn(8, 4).to(dev)).square().mean()
    opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()

step(); step()
x = torch.arange(200_000.).to(dev)  # an upload in chunks, and a fetch
assert (x + 1).cpu()[-1] == 200_000
reflop.fetch(model.state_dict(), "fetched.safetensors")
reflop.save("snap", {"weights": model.private_layer.weight})
reflop.load("snap")
reflop.snapshots()
reflop.delete_snapshot("snap")

conn = reflop.session.current().conn
reflop.synchronize()
conn.fr.close()  # the network drops; the next request resumes the session
time.sleep(0.3)
step()

pack = write_pack({"x": torch.arange(64.).reshape(16, 4)}, "privatepackdir")
cli("data", "push", str(pack), "--name", "toyset")
cli("data", "ls")
cli("status"); cli("--server", "privatepairing", "status")
cli("usage"); cli("servers"); cli("doctor")
reflop.close()

script = pathlib.Path("private_script.py")
script.write_text("""# private comment
import sys, torch
private_variable = torch.randn(4, 4, device="cuda", requires_grad=True)
(private_variable @ private_variable).sum().backward()
print("ran", private_variable.grad.sum().item())
""")
cli("run", sys.executable, str(script), "--private-argument")
cli("unpair", "privatepairing", "--yes")
'''


def _wait(path: Path, proc: subprocess.Popen) -> dict:
    for _ in range(1200):
        if path.exists():
            return json.loads(path.read_text())
        if proc.poll() is not None:
            raise AssertionError(proc.stderr.read().decode())
        time.sleep(0.05)
    raise AssertionError("the recording server did not start")


@pytest.fixture(scope="module", params=["tls", "ssh"])
def traffic(request, tmp_path_factory):
    """One whole client run: its report, the frames and the raw bytes."""
    from reflop._pb import auth_pb2 as apb
    from reflop._pb import compute_pb2 as cpb

    tmp = tmp_path_factory.mktemp("traffic-" + request.param)
    server_dir, home, cwd, temp = tmp / "server", tmp / "private-home", tmp / "private-cwd", tmp / "private-tmp"
    audit = tmp / "audit"
    for d in (server_dir, home, cwd, temp, audit):
        d.mkdir()
    (audit / "sitecustomize.py").write_text(AUDIT)
    base = {k: v for k, v in os.environ.items() if k in ("PATH", "LANG", "LD_LIBRARY_PATH")}
    base |= {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2", "REFLOP_NO_KEYCHAIN": "1",
             "PYTHONPATH": str(ROOT / "client/python")}
    server = subprocess.Popen([sys.executable, str(HERE / "recording_server.py"), str(server_dir), request.param],
                              env=base | {"HOME": str(server_dir)}, stderr=subprocess.PIPE, cwd=server_dir)
    try:
        at = _wait(server_dir / "server.json", server)
        inv = apb.InviteCode(version=1, server_key_fingerprint=bytes.fromhex(at["fingerprint"]),
                             expires_unix=int(time.time()) + 600)
        env = base | {"HOME": str(home), "REFLOP_CLIENT_HOME": str(home / "reflop"), "USER": "private-user",
                      "LOGNAME": "private-user", "TMPDIR": str(temp), "AWS_SECRET_ACCESS_KEY": "private-secret",
                      "HF_TOKEN": "private-token", "TRAFFIC_AUDIT": str(audit),
                      "PYTHONPATH": os.pathsep.join((base["PYTHONPATH"], str(audit)))}
        if request.param == "tls":
            inv.transport, inv.invite_id, inv.secret = apb.TRANSPORT_TLS, b"v" * 16, b"s" * 32
            inv.addresses.append(f"127.0.0.1:{at['port']}")
        else:
            inv.transport = apb.TRANSPORT_SSH
            inv.addresses.append("owner@gpu.example")
            inv.ssh_host_keys.append("ssh-ed25519 " + base64.b64encode(
                struct.pack(">I", 11) + b"ssh-ed25519" + struct.pack(">I", 32) + b"k" * 32).decode())
            fake = tmp / "ssh"
            fake.write_text(f"""#!{sys.executable} -I
import json, os, socket, sys, threading
with open({str(server_dir / 'ssh.jsonl')!r}, "a") as f:
    f.write(json.dumps({{"argv": sys.argv[1:], "env": dict(os.environ)}}) + "\\n")
if "-G" in sys.argv:  # a question about ssh's configuration: no connection
    sys.exit(0)
s = socket.create_connection(("127.0.0.1", {at['port']}))
def up():
    while data := os.read(0, 1 << 16):
        s.sendall(data)
    s.shutdown(socket.SHUT_WR)
threading.Thread(target=up, daemon=True).start()
while data := s.recv(1 << 16):
    os.write(1, data)
""")
            fake.chmod(0o700)
            env["REFLOP_SSH_COMMAND"] = str(fake)
        code = "reflop1-" + base64.b32encode(inv.SerializeToString()).decode().rstrip("=").lower()
        p = subprocess.run([sys.executable, "-c", CLIENT, code], env=env, cwd=cwd, capture_output=True,
                           text=True, timeout=240)
        assert p.returncode == 0, p.stdout + p.stderr
        assert "ran " in p.stdout, p.stdout + p.stderr  # the script under reflop run
    finally:
        server.kill()
        server.wait()
    streams = [f.read_bytes() for f in sorted(server_dir.glob("stream-*.bin"))]
    frames = []
    for b in streams:
        at = 0
        while at + 4 <= len(b):
            (n,) = struct.unpack_from(">I", b, at)
            frames.append(cpb.Envelope.FromString(b[at + 4:at + 4 + n]))
            at += 4 + n
        assert at == len(b), "bytes outside a frame"
    ssh = server_dir / "ssh.jsonl"
    return {"transport": request.param, "tmp": tmp, "own": (cwd, home, temp), "frames": frames, "streams": streams,
            "hellos": [f.read_bytes() for f in server_dir.glob("hello-*.bin")],
            "ssh": [json.loads(x) for x in ssh.read_text().splitlines()] if ssh.exists() else [],
            "audits": [json.loads(f.read_text()) for f in audit.glob("*.json")]}


def text_fields(msg):
    """(Message.field, value) of every string and bytes field that is set."""
    for fd, v in msg.ListFields():
        many = fd.is_repeated if isinstance(getattr(fd, "is_repeated", None), bool) else fd.label == fd.LABEL_REPEATED
        for x in (v if many else [v]):
            if fd.message_type is not None:
                yield from text_fields(x)
            elif fd.cpp_type == fd.CPPTYPE_STRING:
                yield f"{msg.DESCRIPTOR.name}.{fd.name}", x


def test_the_recording_covers_every_part_of_the_client(traffic):
    kinds = {f.WhichOneof("body") for f in traffic["frames"]}
    want = {"hello", "authenticate", "subscribe_events", "open_session", "close_session", "register_graph", "execute",
            "upload_tensor", "fetch", "free", "snapshot", "restore", "list_snapshots", "delete_snapshot", "pack_begin",
            "pack_chunk", "pack_commit", "list_datasets", "get_usage", "unpair"}
    assert want <= kinds, want - kinds
    assert ("pair" in kinds) == (traffic["transport"] == "tls")  # over SSH the Owner registered the key
    assert any(f.open_session.resume_session_id for f in traffic["frames"]), "no session was resumed"
    assert len(traffic["streams"]) >= 6  # pair, session, resume, the commands, reflop run


def test_every_text_field_a_client_can_send_is_listed():
    from reflop._pb import compute_pb2 as cpb

    found, seen = set(), set()

    def walk(d) -> None:
        if d.full_name in seen:
            return
        seen.add(d.full_name)
        for f in d.fields:
            if f.message_type is not None:
                walk(f.message_type)
            elif f.cpp_type == f.CPPTYPE_STRING:
                found.add(f"{d.name}.{f.name}")

    for f in cpb.Envelope.DESCRIPTOR.fields:
        if f.message_type is not None and f.number < 100:  # client to server
            walk(f.message_type)
    assert found == FIELDS


def test_only_client_messages_leave(traffic):
    sent = {name for f in traffic["frames"] for name, _ in text_fields(f)}
    assert sent <= FIELDS, f"unlisted fields leave the Guest: {sorted(sent - FIELDS)}"


def test_nothing_about_the_guests_machine_leaves(traffic):
    """No path, name, setting or source of the Guest, in any encoding the
    protocol uses (I12)."""
    needles = {"private", str(traffic["tmp"]), sys.executable, sys.prefix, "recording", "PrivateArchitecture"}
    needles |= {x for x in (socket.gethostname(), getpass.getuser()) if len(x) > 3}
    blob = b"".join(traffic["streams"] + traffic["hellos"])
    # The state_dict was only fetched, never sent by name.
    for needle in needles:
        for enc in ("utf-8", "utf-16-le"):
            assert needle.encode(enc) not in blob, needle
        assert base64.b64encode(needle.encode()).rstrip(b"=")[:-1] not in blob, needle


def test_ssh_gets_the_pinned_options_and_no_message(traffic):
    if traffic["transport"] == "tls":
        assert traffic["hellos"] and not traffic["ssh"]
        return
    runs = [r for r in traffic["ssh"] if "-G" not in r["argv"]]
    assert len(runs) == len(traffic["streams"])
    for run in runs:
        assert run["argv"][-3:] == ["--", "owner@gpu.example", "reflop-stdio"]
        joined = " ".join(run["argv"])
        assert "StrictHostKeyChecking=yes" in joined and "private-secret" not in joined
        assert "sendenv" not in joined.lower().replace("sendenv=-*", "") and "setenv" not in joined.lower(), joined


def test_the_server_chooses_no_file_and_no_code(traffic):
    """The server named everything it could "../../../../reflop-server-chose-this"
    (I9). The client wrote only where the Guest or its own configuration says,
    and unpickled nothing."""
    audits = traffic["audits"]
    assert any("-c" in a["argv"][:1] for a in audits), "the client process left no report"
    assert any("--private-argument" in a["argv"] and "-c" not in a["argv"] for a in audits), "reflop run's child left none"
    assert not list(traffic["tmp"].rglob("*server-chose*"))
    allowed = (*(str(d) + os.sep for d in traffic["own"]), "/dev/", "/proc/self/")
    assert [w for a in audits for w in a["writes"] if "server-chose" in w or not w.startswith(allowed)] == []
    assert [u for a in audits for u in a["unpickled"]] == []


# ---- a server with another key (real TLS) -----------------------------------


@pytest.fixture
def wrong_key(tmp_path, monkeypatch):
    """A TLS server, and a pairing with its address that pins another key.
    received() is every byte the client sent it after the TLS handshake."""
    from recording_server import certificate
    from reflop import keys
    from reflop.config import ClientConfig, ServerEntry

    monkeypatch.setenv("REFLOP_CLIENT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("REFLOP_NO_KEYCHAIN", "1")
    ctx, fp = certificate(tmp_path)
    listener = socket.create_server(("127.0.0.1", 0))
    got: list[bytes] = []
    accepted = threading.Semaphore(0)

    def serve() -> None:
        while True:
            try:
                raw, _ = listener.accept()
            except OSError:
                return
            data = b""
            try:
                with ctx.wrap_socket(raw, server_side=True) as tls:
                    tls.settimeout(10)
                    while part := tls.recv(65536):
                        data += part
            except OSError:
                pass
            got.append(data)
            accepted.release()

    server = threading.Thread(target=serve, daemon=True)
    server.start()

    def received(connections: int = 1) -> bytes:
        for _ in range(connections):
            assert accepted.acquire(timeout=20)
        return b"".join(got)

    keys.load_or_create()
    entry = ServerEntry(name="lab", transport="tls", addresses=[f"127.0.0.1:{listener.getsockname()[1]}"],
                        fingerprint=(b"\x07" * 32).hex(), identity="guest")
    ClientConfig(servers={"lab": entry}, default="lab").save()
    yield entry, fp, received
    try:
        listener.shutdown(socket.SHUT_RDWR)  # close() alone does not end accept()
    except OSError:
        pass  # macOS: not connected
    listener.close()
    server.join(timeout=20)


def test_a_server_with_another_key_is_sent_nothing(wrong_key):
    from reflop.client import RemoteConnection
    from reflop.errors import ServerKeyMismatch

    entry, _, received = wrong_key
    with pytest.raises(ServerKeyMismatch, match="different key"):
        RemoteConnection(entry)
    assert received() == b""


def test_pairing_with_a_server_with_another_key_sends_nothing(wrong_key):
    """Not the invite's id, nor a MAC over it."""
    from reflop._pb import auth_pb2 as apb
    from reflop.client import pair
    from reflop.config import ClientConfig
    from reflop.errors import ServerKeyMismatch

    entry, _, received = wrong_key
    inv = apb.InviteCode(version=1, transport=apb.TRANSPORT_TLS, addresses=entry.addresses, invite_id=b"v" * 16,
                         server_key_fingerprint=b"\x08" * 32, secret=b"s" * 32, expires_unix=int(time.time()) + 600)
    code = "reflop1-" + base64.b32encode(inv.SerializeToString()).decode().rstrip("=").lower()
    with pytest.raises(ServerKeyMismatch, match="different key"):
        pair(code, "other")
    assert received() == b""
    assert list(ClientConfig.load().servers) == ["lab"]


def test_unpairing_from_a_server_with_another_key_sends_nothing(wrong_key):
    from reflop.client import UNPAIR_MISMATCH, unpair

    _, _, received = wrong_key
    assert unpair("lab")[1] == UNPAIR_MISMATCH
    assert received() == b""


def test_the_pinned_key_connects(wrong_key):
    """The same listener with its own key pinned gets the Hello: the tests
    above see the pin, not a listener that cannot be reached."""
    import dataclasses

    from reflop.client import dial_tls

    entry, fp, received = wrong_key
    entry = dataclasses.replace(entry, fingerprint=fp.hex())
    fr = dial_tls(entry.addresses, fp)
    fr.wfile.write(b"hello")
    fr.wfile.flush()
    fr.close()
    assert received() == b"hello"


def test_a_server_that_names_another_key_is_not_authenticated_to(monkeypatch):
    """The check inside the protocol, which SSH pipe mode depends on: a
    HelloResponse with another fingerprint ends the handshake after Hello."""
    import io

    from reflop import client
    from reflop._pb import compute_pb2 as cpb
    from reflop.config import ServerEntry
    from reflop.errors import ServerKeyMismatch

    reply = cpb.Envelope(request_id=1, end=True, hello_response=cpb.HelloResponse(
        protocol_version=1, server_nonce=b"n" * 32, server_key_fingerprint=b"\x09" * 32)).SerializeToString()
    sent = io.BytesIO()
    monkeypatch.setattr(client, "dial_ssh", lambda *a, **k: client.Framer(
        io.BytesIO(struct.pack(">I", len(reply)) + reply), sent, lambda: None))
    entry = ServerEntry(name="lab", transport="ssh", addresses=["gpu"], fingerprint=(b"\x07" * 32).hex(), identity="g")
    with pytest.raises(ServerKeyMismatch):
        client._authenticated_framer(entry, None, b"\x07" * 32)
    raw = sent.getvalue()
    assert cpb.Envelope.FromString(raw[4:]).WhichOneof("body") == "hello"
    assert len(raw) == 4 + struct.unpack(">I", raw[:4])[0]


# ---- no executable formats ----------------------------------------------------


def test_the_client_has_no_way_to_run_what_a_server_sends():
    """No unpickling, unmarshalling or evaluating anywhere in the client
    (I9). `reflop run` wraps torch.load for the Guest's own files and calls
    the one it wrapped."""
    import ast

    banned_modules = {"pickle", "cPickle", "_pickle", "dill", "cloudpickle", "marshal", "shelve", "joblib", "jsonpickle",
                      "yaml", "code", "codeop", "runpy"}
    banned_calls = {"eval", "exec", "compile", "__import__"}
    allowed = {"data/tensorpack.py"}  # `reflop data build --from module:function`, which the Guest types
    bad = []
    src = ROOT / "client/python/reflop"
    for f in sorted(src.rglob("*.py")):
        rel = f.relative_to(src).as_posix()
        if rel.startswith("_pb/"):
            continue
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom):
                names = [n.module or ""] if not n.level else []
            elif isinstance(n, ast.Call):
                call = ast.unparse(n.func)
                if call in banned_calls or call in ("torch.load", "torch.jit.load", "torch.package.PackageImporter") or (
                        call in ("importlib.import_module", "import_module") and rel not in allowed
                        and not isinstance(n.args[0], ast.Constant)):
                    bad.append(f"{rel}:{n.lineno}: {call}()")
                continue
            else:
                continue
            bad += [f"{rel}:{n.lineno}: import {m}" for m in names if m.split(".")[0] in banned_modules]
    assert bad == []
