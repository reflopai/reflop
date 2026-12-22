# SPDX-License-Identifier: Apache-2.0
"""Remote connections: TLS (daemon mode) and SSH pipe mode (PLAN.md §15).

Server authentication pins the SHA-256 of the server's SubjectPublicKeyInfo
from the invite. A mismatch is a hard failure before any request is sent
(§12). Client authentication is an Ed25519 signature over the server nonce
and the server key fingerprint.
"""

from __future__ import annotations

import base64
import collections
import contextlib
import hashlib
import hmac
import os
import re
import secrets
import shlex
import shutil
import socket
import ssl
import struct
import subprocess
import threading
import time

from google.protobuf.message import DecodeError

from . import _debug, _sshhost, keys
from ._pb import auth_pb2 as apb
from ._pb import compute_pb2 as cpb
from ._pb import data_pb2 as dpb
from ._pb import graph_pb2 as gpb
from .config import GPU_UUID, ClientConfig, ServerEntry, config_lock, validate_pairing_name
from .connection import Connection, pack_chunk_frame, upload_frame
from .errors import NotPairedError, ReflopError, ReflopRemoteError, ServerKeyMismatch, SessionLostError, sanitize

PROTOCOL_VERSION = 1
AUTH_CONTEXT = b"reflop-auth-v1\x00"
PAIR_CONTEXT = b"reflop-pair-v1\x00"
MAX_FRAME = 64 << 20
# The largest frame the client accepts, whatever the server advertises
# (reflopd's own limit is at most 1 GiB, plus 1 MiB of envelope).
MAX_FRAME_CEILING = (1 << 30) + (1 << 20)
# A frame up to this size is read into one buffer of its size. A larger one's
# buffer grows as its bytes arrive, so a length alone allocates no more
# (ADR-193). Fetch and dataset chunks (4 MiB by default) stay below it.
FRAME_STEP = 8 << 20
# How long the server may take from the connection to AuthResult. reflopd
# itself waits 15 to 30 s for each message. ssh gets longer: its ProxyCommand
# may ask the user to log in.
HANDSHAKE_TIMEOUT = 60.0
SSH_HANDSHAKE_TIMEOUT = 180.0


def frame_limit(server_max_frame: int) -> int:
    """The frame cap after authentication: the server's limit plus envelope
    room, never above the client's own ceiling (SEC_SWEEP M3)."""
    if server_max_frame <= 0:
        return MAX_FRAME
    return min(int(server_max_frame) + (1 << 20), MAX_FRAME_CEILING)

def _repeated(fd) -> bool:
    """FieldDescriptor.label is gone in protobuf 7; is_repeated is newer."""
    if hasattr(fd, "is_repeated"):
        return bool(fd.is_repeated)
    return fd.label == fd.LABEL_REPEATED

_HDR = struct.Struct(">I")
_JOIN_BELOW = 64 << 10  # frames smaller than this go out as one write with their header
INVITE_PREFIX = "reflop1-"


# ---------------------------------------------------------------- framing


class Framer:
    """Strict framing on a byte stream (socket or pipe)."""

    def __init__(self, rfile, wfile, close, fds: tuple[int, ...] = ()) -> None:
        self.rfile = rfile
        self.wfile = wfile
        self._close = close
        # The stream's descriptors, for abandon(): a buffered socket file
        # (TLS) has no fileno() of its own.
        self.fds = tuple(fds)
        self.wlock = threading.Lock()
        self.max_frame = MAX_FRAME
        self.stderr_tail: SshStderr | None = None  # SSH pipe mode only

    def diagnostics(self) -> str:
        """What ssh last wrote to stderr, as " (ssh: ...)", or "" (TLS, or
        ssh said nothing). For error messages only."""
        t = self.stderr_tail.text() if self.stderr_tail is not None else ""
        return f" (ssh: {t})" if t else ""

    def read(self) -> cpb.Envelope:
        hdr = self._exact(4)
        (n,) = _HDR.unpack(hdr)
        if n > self.max_frame:
            raise ReflopError(f"server sent a {n}-byte frame (limit {self.max_frame})")
        env = cpb.Envelope()
        env.ParseFromString(self._exact(n))
        _check_unknown(env)
        return env

    def _exact(self, n: int) -> bytearray:
        # Read into one buffer of the frame's size: no growing, no copy to
        # bytes (ParseFromString takes a bytearray; S4).
        if n > FRAME_STEP:
            return self._exact_large(n)
        buf = bytearray(n)
        self._fill(memoryview(buf), 0)
        return buf

    def _fill(self, view: memoryview, got: int) -> None:
        n = len(view)
        while got < n:
            k = self.rfile.readinto(view[got:])
            if not k:
                raise EOFError("connection closed")
            got += k

    def _exact_large(self, n: int) -> bytearray:
        """_exact for a frame over FRAME_STEP: the buffer doubles each time
        the bytes received have filled it."""
        buf, got = bytearray(FRAME_STEP), 0
        while True:
            with memoryview(buf) as view:
                self._fill(view, got)
            got = len(buf)
            if got == n:
                return buf
            buf *= 2  # in place; the bytes added are read over
            del buf[n:]

    def write(self, env: cpb.Envelope) -> None:
        data = env.SerializeToString(deterministic=True)
        with self.wlock:
            if len(data) < _JOIN_BELOW:
                self.wfile.write(_HDR.pack(len(data)) + data)
            else:  # a large frame: no copy to put the header in front
                self.wfile.write(_HDR.pack(len(data)))
                self.wfile.write(data)
            self.wfile.flush()

    def write_upload(self, prefix: bytes, part) -> None:
        """One upload frame: the serialized envelope before the chunk
        (connection.upload_frame), then the chunk, without joining them."""
        with self.wlock:
            self.wfile.write(_HDR.pack(len(prefix) + len(part)) + prefix)
            if len(part):
                self.wfile.write(part)
            self.wfile.flush()

    def close(self) -> None:
        self._close()

    def abandon(self) -> None:
        """In a forked child: let go of the parent's stream without touching
        it (GH#325). Closing would shut the parent's socket down or kill its
        ssh, and a buffered write flushed at exit would reach the parent's
        TLS stream. So the child's copies of the descriptors are pointed at
        /dev/null, which leaves the parent's open, and close does nothing."""
        self._close = lambda: None
        fds = set(self.fds)
        for f in (self.rfile, self.wfile):
            try:
                fds.add(f.fileno())
            except (OSError, ValueError):
                pass  # already closed
        if not fds:
            return
        null = os.open(os.devnull, os.O_RDWR)
        try:
            for fd in fds:
                os.dup2(null, fd)
        finally:
            os.close(null)


def _check_unknown(msg) -> None:
    from google.protobuf import unknown_fields

    if len(unknown_fields.UnknownFieldSet(msg)) > 0:
        # Fail closed (I11). The usual cause is a server, or an invite from one, newer than this client: a reflopd
        # from 0.9.1 on refuses clients it knows to be too old with its own message (GH#356, ADR-174).
        raise ReflopError(f"server message has unknown fields: the Owner's reflopd is probably newer than this reflop "
                          f"client ({_version()}). Update it with `reflop update` or `pip install -U reflop`, then "
                          "try again.")
    for fd, v in msg.ListFields():
        if fd.message_type is None or (_repeated(fd) and fd.message_type.GetOptions().map_entry):
            continue
        for x in (v if _repeated(fd) else [v]):
            _check_unknown(x)


def spki_fingerprint(der_cert: bytes) -> bytes:
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    cert = x509.load_der_x509_certificate(der_cert)
    spki = cert.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return hashlib.sha256(spki).digest()


class TLSConnectionRefused(ReflopError):
    def __init__(self, message: str, ports: list[int]) -> None:
        super().__init__(message)
        self.ports = tuple(dict.fromkeys(ports))


def dial_tls(addresses: list[str], fingerprint: bytes, timeout: float = 15.0,
             *, read_timeout: float | None = None) -> Framer:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE  # replaced by the pinned SPKI check below
    ctx.set_alpn_protocols(["reflop/1"])
    last: Exception | None = None
    refused_ports = []
    for addr in addresses:
        host, _, port = addr.rpartition(":")
        host = host.strip("[]")
        try:
            shown = sanitize(addr, 300)
            _debug.log(f"TLS: connecting to {addr}")
            raw = socket.create_connection((host, int(port)), timeout=timeout)
            tls = ctx.wrap_socket(raw, server_hostname=None)
            der = tls.getpeercert(binary_form=True)
            if der is None or not hmac.compare_digest(spki_fingerprint(der), fingerprint):
                tls.close()
                raise ServerKeyMismatch(
                    f"the server at {shown} presented a different key than the one pinned at pairing. "
                    "This could be an impersonation attempt; nothing was sent. If the Owner reinstalled reflopd, "
                    "pair again with a new invite.")
            _debug.log(f"TLS: connected to {addr}, server key matches the pinned key")
            tls.settimeout(read_timeout)
            tls.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            f = tls.makefile("rwb", buffering=1 << 20)

            def close(tls=tls, f=f):
                # Unblock the reader thread first: closing a buffered file
                # whose read() is in progress would deadlock on its lock.
                for step in (lambda: tls.shutdown(socket.SHUT_RDWR), tls.close, f.close):
                    try:
                        step()
                    except OSError:
                        pass
            return Framer(f, f, close, fds=(tls.fileno(),))
        except ServerKeyMismatch:
            raise
        except OSError as e:
            _debug.log(f"TLS: {addr}: {e}")
            last = e
            if isinstance(e, ConnectionRefusedError):
                refused_ports.append(int(port))
    message = f"could not reach the server ({sanitize(', '.join(addresses), 300)}): {last}"
    if refused_ports:
        raise TLSConnectionRefused(message, refused_ports)
    raise ReflopError(message)


def ssh_command(target: str, keyfile, fingerprint_hex: str, host_keys: list[str],
                port: int | None = None, *, key_id: str = "", timeout: float | None = None) -> list[str]:
    """The ssh argv for SSH pipe mode. With host keys recorded at pairing,
    ssh trusts only those (SEC_SWEEP L6); without, it checks the user's
    known_hosts and never accepts an unknown key. Of the user's ssh
    configuration only what reaches the host is used (ADR-195)."""
    ssh = os.environ.get("REFLOP_SSH_COMMAND") or shutil.which("ssh")
    if ssh is None:
        raise ReflopError("ssh is not installed")
    cmd = [ssh, "-T", *_sshhost.BASE_OPTIONS, *_sshhost.known_hosts_options(fingerprint_hex, host_keys, key_id),
           *_sshhost.user_options(ssh, target, port, bool(host_keys), timeout or 30), "-i", str(keyfile)]
    if port:
        cmd += ["-p", str(port)]
    return cmd + ["--", target, "reflop-stdio"]


class SshStderr:
    """The last few lines ssh wrote to stderr (ADR-026).

    ssh says why it failed there (host key mismatch, "Permission denied
    (publickey)", connection refused, DNS), and reflopd's own stderr on the
    server arrives the same way. All of it is untrusted: memory is bounded,
    every line is sanitized and cut short, and the text is only ever shown
    in an error message. Nothing parses it or acts on it.
    """

    LINES = 8
    LINE_BYTES = 300

    def __init__(self, stream) -> None:
        self._stream = stream
        self._lines: collections.deque[str] = collections.deque(maxlen=self.LINES)
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()

    def _drain(self) -> None:
        partial = b""
        try:
            while True:
                chunk = self._stream.read(4096)
                if not chunk:
                    break
                *done, partial = (partial + chunk).split(b"\n")
                for line in done:
                    self._add(line)
                # Keep the start of an overlong line, drop the rest of it.
                partial = partial[:self.LINE_BYTES]
        except (OSError, ValueError):
            pass
        self._add(partial)

    def _add(self, raw: bytes) -> None:
        line = sanitize(raw[:self.LINE_BYTES].decode("utf-8", "replace"), self.LINE_BYTES).strip()
        if line:
            _debug.log(f"ssh: {line}")
            with self._lock:
                self._lines.append(line)

    def text(self, wait: float = 1.0) -> str:
        """The kept lines joined by "; ". Waits up to `wait` seconds for ssh
        to finish writing: its stdout can close before its stderr is read."""
        self._thread.join(wait)
        with self._lock:
            return "; ".join(self._lines)


def dial_ssh(target: str, key, fingerprint_hex: str, host_keys: list[str], port: int | None = None,
             *, key_id: str = "", timeout: float | None = None) -> Framer:
    cmd = ssh_command(target, keys.ssh_key_file(key, key_id), fingerprint_hex, host_keys, port, key_id=key_id,
                      timeout=timeout)
    _debug.log(f"ssh: starting {shlex.join(cmd)}")
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    timer = None
    if timeout is not None:
        timer = threading.Timer(timeout, p.kill)
        timer.daemon = True
        timer.start()

    def close():
        if timer is not None:
            timer.cancel()
            p.kill()
            p.wait()
            p.stdout.close()
        try:
            p.stdin.close()
        except OSError:
            pass
        if timer is None:
            p.terminate()

    fr = Framer(p.stdout, p.stdin, close, fds=(p.stdout.fileno(), p.stdin.fileno()))
    fr.stderr_tail = SshStderr(p.stderr)
    return fr


def ssh_closed(target: str, fr: Framer, hint: str = "") -> ReflopError:
    """The error for an ssh connection that ended before the handshake did."""
    return ReflopError(f"ssh to {sanitize(target, 300)} closed before the reflop handshake{fr.diagnostics()}.{hint}")


# ---------------------------------------------------------------- handshake


@contextlib.contextmanager
def _handshake_limit(fr: Framer, seconds: float):
    """Close fr if the block takes longer than seconds: a server that
    accepts the connection and says nothing, or says it a byte at a time,
    must not hold the program (ADR-193)."""
    lock = threading.Lock()  # the block's end or the limit: whichever is first
    first = ""

    def settle(what: str) -> str:
        nonlocal first
        with lock:
            first = first or what
            return first

    def stop() -> None:
        if settle("late") == "late":
            fr.close()

    timer = threading.Timer(seconds, stop)
    timer.daemon = True
    timer.start()
    try:
        yield
    except Exception as e:
        if settle("ended") == "ended":
            raise
        raise ReflopError(f"the server did not finish the handshake within {seconds:.0f} s{fr.diagnostics()}") from e
    finally:
        timer.cancel()
    if settle("ended") == "late":  # it fired as the block ended: fr is closed
        raise ReflopError(f"the server did not finish the handshake within {seconds:.0f} s")


def _handshake_seconds(ssh: bool) -> float:
    return SSH_HANDSHAKE_TIMEOUT if ssh else HANDSHAKE_TIMEOUT


def _hello(fr: Framer) -> cpb.HelloResponse:
    fr.write(cpb.Envelope(request_id=1, hello=cpb.Hello(protocol_versions=[PROTOCOL_VERSION], opset_versions=[1],
                                                        client_kind="python", client_version=_version())))
    env = fr.read()
    if env.WhichOneof("body") == "error":
        if env.error.code == cpb.ERROR_UNSUPPORTED_VERSION:
            # How to update is this client's to say, not the server's (ADR-193).
            raise ReflopRemoteError(env.error.code, f"this reflop client ({_version()}) and the server do not work "
                                    "together. Update the client with `reflop update` or `pip install -U reflop`, "
                                    "then try again; if it is current, the Owner's reflopd is older. The server "
                                    f"said: {sanitize(env.error.message, 300)!r}")
        raise ReflopRemoteError.from_pb(env.error)
    if env.WhichOneof("body") != "hello_response":
        raise ReflopError("unexpected reply to Hello")
    return env.hello_response


def _version() -> str:
    from . import __version__

    return __version__


def _authenticate(fr: Framer, key, nonce: bytes, fp: bytes) -> apb.AuthResult:
    pub = keys.public_bytes(key)
    sig = key.sign(AUTH_CONTEXT + nonce + fp + pub)
    fr.write(cpb.Envelope(request_id=3, authenticate=apb.Authenticate(public_key=pub, signature=sig)))
    env = fr.read()
    if env.WhichOneof("body") == "error":
        raise ReflopRemoteError.from_pb(env.error)
    if env.WhichOneof("body") != "auth_result":
        raise ReflopError("unexpected reply to Authenticate")
    return env.auth_result


def decode_invite(code: str) -> apb.InviteCode:
    code = code.strip()
    if not code.startswith(INVITE_PREFIX):
        raise ValueError("not a reflop invite code (it starts with reflop1-)")
    body = code[len(INVITE_PREFIX):].upper()
    raw = base64.b32decode(body + "=" * (-len(body) % 8))
    inv = apb.InviteCode()
    inv.ParseFromString(raw)
    _check_unknown(inv)
    if inv.version != 1:
        raise ValueError("unsupported invite version")
    return inv


def _check_addresses(inv: apb.InviteCode) -> None:
    """Refuse an address that is not plain text without spaces: it is stored
    and shown. TLS dials host:port."""
    for a in inv.addresses:
        ok = 0 < len(a) <= 300 and a.isprintable() and not any(ch.isspace() for ch in a)
        if ok and inv.transport == apb.TRANSPORT_TLS:
            host, _, port = a.rpartition(":")
            ok = bool(host) and port.isascii() and port.isdigit() and 0 < int(port) < 65536
        if not ok:
            raise ReflopError(f"invite has an invalid address: {sanitize(a, 100)!r}")


def _expired_message(expires_unix: int, now: float) -> str:
    """Issue #5: show both times, so a wrong clock on this machine shows."""
    def utc(t: float) -> str:
        return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(t))

    late = int(now - expires_unix)
    days, rest = divmod(late, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, seconds = divmod(rest, 60)
    parts = [f"{n}{u}" for n, u in ((days, "d"), (hours, "h"), (minutes, "m")) if n] or [f"{seconds}s"]
    return (f"this invite expired at {utc(expires_unix)}, and this machine's clock says {utc(now)} "
            f"({' '.join(parts)} later). If the Owner made the invite recently, this machine's clock or date "
            "is probably wrong: compare `date -u` here and on the Owner's machine. Otherwise ask the Owner "
            "for a new invite.")


def pair(code: str, name: str | None = None) -> ServerEntry:
    """Redeem an invite and save its endpoint, credential and GPU scope."""
    inv = decode_invite(code)
    now = time.time()
    if inv.expires_unix and inv.expires_unix < now:
        raise ReflopError(_expired_message(inv.expires_unix, now))
    fp = inv.server_key_fingerprint
    if len(fp) != 32:
        raise ReflopError("invite has no server key fingerprint")
    if not inv.addresses or inv.transport not in (apb.TRANSPORT_TLS, apb.TRANSPORT_SSH):
        raise ReflopError("invite has no address or uses an unsupported transport")
    _check_addresses(inv)
    if inv.gpu_uuid and not GPU_UUID.fullmatch(inv.gpu_uuid):
        raise ReflopError("invite has an invalid GPU UUID")
    with config_lock():
        cfg = ClientConfig.load()
        _check_not_paired(cfg, fp.hex(), inv.gpu_uuid)
        if name is not None:
            validate_pairing_name(name)
        name = name or _default_name(inv, cfg)
        if name in cfg.servers:
            raise ReflopError(f"the pairing name {name!r} is already in use; pick another --name")
        entry = _redeem(inv, name)
        if not cfg.servers:
            cfg.default = entry.name
        cfg.servers[entry.name] = entry
        cfg.save()
        return entry


def _redeem(inv: apb.InviteCode, name: str) -> ServerEntry:
    fp = inv.server_key_fingerprint
    ssh = inv.transport == apb.TRANSPORT_SSH
    if not inv.gpu_uuid:
        key_id = ""
    elif ssh:
        if len(inv.ssh_guest_public_key) != 32:
            raise ReflopError("SSH invite is missing the GPU pairing public key")
        key_id = inv.ssh_guest_public_key.hex()
    else:
        key_id = hashlib.sha256(fp + inv.gpu_uuid.encode("ascii")).hexdigest()
    try:
        key = keys.pairing_key(key_id, create=bool(inv.gpu_uuid) and not ssh)
    except FileNotFoundError:
        if not (ssh and key_id):
            raise
        raise ReflopError("this SSH invite is for a different key; run `reflop key --ssh --new` and send it to the Owner") from None
    if ssh and key_id and not hmac.compare_digest(keys.public_bytes(key), inv.ssh_guest_public_key):
        raise ReflopError("the local SSH pairing key does not match the invite")
    host_keys: list[str] = []
    if ssh:
        try:
            host_keys = _sshhost.normalize(inv.ssh_host_keys)
        except ValueError as e:
            raise ReflopError(f"invite: SSH host key: {e}") from None
        fr = dial_ssh(inv.addresses[0], key, fp.hex(), host_keys, key_id=key_id)
    else:
        fr = dial_tls(list(inv.addresses), fp)
    try:
        with _handshake_limit(fr, _handshake_seconds(ssh)):
            try:
                hr = _hello(fr)
            except (EOFError, OSError):
                if not ssh:
                    raise
                raise ssh_closed(inv.addresses[0], fr, " Check that the invite is for your SSH pairing key "
                                 "and that `ssh` to that address works.") from None
            _debug.log("handshake: server key matches the invite")
            if not hmac.compare_digest(hr.server_key_fingerprint, fp):
                raise ServerKeyMismatch("the server's key does not match the invite")
            if not ssh:
                pub = keys.public_bytes(key)
                msg = PAIR_CONTEXT + hr.server_nonce + fp + inv.invite_id + pub
                mac = hmac.new(inv.secret, msg, hashlib.sha256).digest()
                fr.write(cpb.Envelope(request_id=2, pair=apb.Pair(invite_id=inv.invite_id, public_key=pub, mac=mac,
                                                                  signature=key.sign(msg), gpu_uuid=inv.gpu_uuid)))
                env = fr.read()
                if env.WhichOneof("body") == "error":
                    raise ReflopRemoteError.from_pb(env.error)
                if env.WhichOneof("body") != "pair_result":
                    raise ReflopError("unexpected reply to Pair")
            ar = _authenticate(fr, key, hr.server_nonce, fp)
            _verify_pairing(ar, inv.gpu_uuid)
            if not ssh and env.pair_result.identity_id != ar.identity_id:
                raise ReflopError("the authenticated identity does not match the pairing result")
    finally:
        fr.close()
    return ServerEntry(
        name=name, transport="ssh" if ssh else "tls", addresses=list(inv.addresses), fingerprint=fp.hex(),
        identity=sanitize(ar.identity_name, 80), identity_id=ar.identity_id.hex(), ssh_host_keys=host_keys,
        gpu_uuid=ar.gpu_uuid, gpu_name=sanitize(inv.gpu_name, 80), key_id=key_id)


def _verify_pairing(ar: apb.AuthResult, gpu_uuid: str, identity_id: str = "") -> None:
    if ar.gpu_uuid != gpu_uuid:
        raise ReflopError("the authenticated GPU does not match the pairing")
    if gpu_uuid and (len(ar.identity_id) != 16 or (identity_id and ar.identity_id.hex() != identity_id)):
        raise ReflopError("the authenticated Guest identity does not match the pairing")


def _check_not_paired(cfg: ClientConfig, fingerprint_hex: str, gpu_uuid: str = "") -> None:
    """Check GPU pairings by hardware UUID and legacy pairings by daemon key."""
    for n, s in cfg.servers.items():
        if gpu_uuid:
            if s.gpu_uuid == gpu_uuid:
                raise ReflopError(f"this GPU is already paired as {n!r}; run `reflop use {n}` to select it")
            continue
        if s.gpu_uuid:
            continue
        if hmac.compare_digest(s.fingerprint, fingerprint_hex):
            raise ReflopError(
                f"this machine is already paired with that server, as {s.identity!r} (local name {n!r}). "
                f"To pair again, run `reflop unpair {n}` first. If the Owner has not unpaired you yet, they "
                f"run `reflopd unpair {s.identity}`; then ask them for a new invite.")


def _default_name(inv: apb.InviteCode, cfg: ClientConfig) -> str:
    base = "gpu"
    separator = ""
    if inv.gpu_uuid:
        words = re.findall(r"[a-z0-9]+", sanitize(inv.gpu_name, 80).lower())
        if words and words[0] in ("nvidia", "geforce", "quadro", "tesla"):
            model = [word for word in words if not re.fullmatch(
                r"nvidia|geforce|quadro|tesla|[0-9]+gb|hbm[0-9]*e?|pcie|sxm[0-9]*", word)]
            words = ["nvidia", *(model or [inv.gpu_uuid[-8:]])]
        base = "-".join(words)[:64].rstrip("-") or f"gpu-{inv.gpu_uuid[-8:]}"
        separator = "-"
    elif inv.addresses:
        host = inv.addresses[0].split("@")[-1].rsplit(":", 1)[0].strip("[]")
        if host and host not in ("127.0.0.1", "localhost", "::1"):
            base = "".join(ch for ch in host if ch.isalnum() or ch in "-_.")[:32] or "gpu"
    name, i = base, 2
    while name in cfg.servers:
        name, i = f"{base}{separator}{i}", i + 1
    return name


# ---------------------------------------------------------------- connection


def _authenticated_framer(entry: ServerEntry, key, fp: bytes, *, timeout: float | None = None):
    _debug.log(f"connecting to {entry.name} ({entry.transport}, {', '.join(entry.addresses)})")
    ssh = entry.transport == "ssh"
    if ssh:
        fr = dial_ssh(entry.addresses[0], key, entry.fingerprint, entry.ssh_host_keys,
                      entry.ssh_port, key_id=entry.key_id, timeout=timeout)
    elif timeout is not None:
        fr = dial_tls(entry.addresses, fp, timeout, read_timeout=timeout)
    else:
        fr = dial_tls(entry.addresses, fp)
    try:
        with _handshake_limit(fr, _handshake_seconds(ssh) if timeout is None else timeout):
            try:
                hr = _hello(fr)
                if not hmac.compare_digest(hr.server_key_fingerprint, fp):
                    raise ServerKeyMismatch("the server's key does not match the pinned key")
                _debug.log("handshake: server key matches the pinned key")
                try:
                    auth = _authenticate(fr, key, hr.server_nonce, fp)
                except ReflopRemoteError as e:
                    if e.code != cpb.ERROR_UNAUTHENTICATED:
                        raise
                    raise NotPairedError(e.code, not_paired_message(entry)) from None
                _verify_pairing(auth, entry.gpu_uuid, entry.identity_id)
            except (EOFError, OSError):
                if not ssh:
                    raise
                raise ssh_closed(
                    entry.addresses[0], fr,
                    f" If sshd rejected this machine's key, the Owner has probably unpaired you: run `reflop unpair "
                    f"{entry.name}` to forget this server. `reflop doctor` checks the connection.") from None
    except BaseException:
        fr.close()
        raise
    _debug.log(f"authenticated as {sanitize(auth.identity_name, 64)!r}")
    return fr, auth


def pairing_online(entry: ServerEntry) -> bool:
    """Check the pairing's advertised devices with a short authentication probe."""
    try:
        key = keys.pairing_key(entry.key_id) if entry.key_id else keys.load_existing()
        fr, auth = _authenticated_framer(entry, key, bytes.fromhex(entry.fingerprint), timeout=3.0)
        fr.close()
    except (ReflopError, OSError, EOFError, ValueError, DecodeError) as e:
        _debug.log(f"status: {entry.name}: {e}")
        return False
    return any(d.device.kind == gpb.DEVICE_CUDA or (not entry.gpu_uuid and d.device.kind == gpb.DEVICE_CPU)
               for d in auth.capabilities.devices)


class RemoteConnection(Connection):
    KEEPALIVE = 30.0  # seconds between pings
    # Read-only defaults for what _read_loop reads, so a connection built
    # without __init__ still reports a drop; _init_reopen sets the real ones.
    _resumable = False
    _finished = False
    _pings: frozenset | set = frozenset()

    def __init__(self, entry: ServerEntry, kind: str = "auto", *, key=None, numerics: dict | None = None) -> None:
        super().__init__()
        self._init_reopen()
        self.entry = entry
        self.want_numerics = numerics
        self.key = keys.pairing_key(entry.key_id) if key is None else key
        self.fp = bytes.fromhex(entry.fingerprint)
        self.session_id = b""
        self._open()
        self.caps = self.auth.capabilities
        if self.caps.limits.upload_chunk_bytes:
            self.chunk_bytes = int(self.caps.limits.upload_chunk_bytes)
        try:
            self.gdevice = self._choose_device(kind)
            self.open_session()
        except BaseException:
            self.close()
            raise
        threading.Thread(target=self._keepalive, daemon=True).start()

    def _init_reopen(self) -> None:
        """Reconnect state (ADR-109): one lock orders every reopen;
        _resumable says whether the last drop left nothing in flight but
        pings; _finished is set by close() and never cleared."""
        self._reopen = threading.RLock()
        self._resumable = False
        # Set while a reconnect or recover() opens the session on a new
        # connection: other threads must not send before that is done.
        self._opening = False
        self._finished = False
        self._stop = threading.Event()
        self._pings: set[int] = set()

    def forked_in_child(self) -> None:
        super().forked_in_child()
        self._finished = True  # never reconnect
        fr = getattr(self, "fr", None)
        if fr is not None:
            fr.abandon()

    def same_identity(self, other: Connection) -> bool:
        return (isinstance(other, RemoteConnection) and self.fp == other.fp
                and bool(self.auth.identity_id) and self.auth.identity_id == other.auth.identity_id)

    def cpu_peer(self) -> RemoteConnection:
        """Open the CPU using the pinned Owner and Guest key of this session."""
        peer = RemoteConnection(self.entry, kind="cpu", key=self.key)
        if not self.same_identity(peer):
            peer.close()
            raise ReflopError("the authenticated Guest identity changed while opening the Owner's CPU session")
        return peer

    def _open(self) -> None:
        self.fr, self.auth = _authenticated_framer(self.entry, self.key, self.fp)
        lim = self.auth.capabilities.limits
        self.fr.max_frame = frame_limit(lim.max_frame_bytes)
        if lim.max_fetch_bytes:
            self.max_response_bytes = min(self.max_response_bytes, int(lim.max_fetch_bytes))
        self.closed = False
        self._reader = threading.Thread(target=self._read_loop, args=(self.fr,), daemon=True)
        self._reader.start()
        self._subscribe()

    def _subscribe(self) -> None:
        rid = next(self._ids)
        self.fr.write(cpb.Envelope(request_id=rid, subscribe_events=cpb.SubscribeEvents()))

    def _choose_device(self, kind: str) -> gpb.Device:
        devs = [d.device for d in self.caps.devices]
        if kind in ("auto", "cuda"):
            for d in devs:
                if d.kind == gpb.DEVICE_CUDA:
                    return d
            if self.entry.gpu_uuid:
                raise ReflopError(f"the paired GPU {self.entry.name!r} is unavailable")
            if kind == "cuda":
                raise ReflopError("the server has no GPU")
        for d in devs:
            if d.kind == gpb.DEVICE_CPU:
                return d
        if kind == "cpu":
            raise ReflopError("the selected Owner exposes no CPU device")
        raise ReflopError("the server exposes no usable device")

    def capabilities(self):
        return self.caps

    def open_session(self, seed: int | None = None) -> None:
        from . import _numerics

        # tensor._outmeta_device: output layouts follow the GPU (GH#237).
        req = cpb.OpenSession(device=self.gdevice, capability_metas=True)
        if seed is not None:
            req.has_seed, req.seed = True, seed
        if self.want_numerics:
            # The server takes all four switches from a request: the ones
            # not asked for keep the Owner's defaults.
            req.numerics.CopyFrom(_numerics.request(self.caps.numerics, self.want_numerics))
        _debug.log("opening a session")
        r = self.call(cpb.Envelope(open_session=req), timeout=300)
        _debug.log("session opened")
        self.session_id = r.session_opened.session_id
        self.effective_seed = r.session_opened.seed
        self.numerics = r.session_opened.numerics
        if self.want_numerics:
            got = _numerics.as_dict(self.numerics)
            off = {k: v for k, v in self.want_numerics.items() if got[k] != v}
            if off:  # __init__ closes the connection, and with it the session
                raise ReflopError(f"the server did not apply the requested numerics {off}; it runs this session "
                                  f"with {got}. Update reflopd, or open the device without numerics=")
        if r.session_opened.enabled_op_ids:
            # This session's device may support fewer operators than the
            # server's first device (e.g. CUDA-only fused kernels on the CPU).
            del self.caps.enabled_op_ids[:]
            self.caps.enabled_op_ids.extend(r.session_opened.enabled_op_ids)

    def new_session(self) -> None:
        """Open a fresh server session after the old one was lost (reflop.recover)."""
        with self._reopen:
            self._new_session()

    def _new_session(self) -> None:
        if self._finished:
            raise SessionLostError(cpb.ERROR_SESSION_LOST, "connection is closed")
        self._opening = True
        try:
            if self.closed:
                self._open()
                try:
                    if self.entry.gpu_uuid:
                        kind = "cuda" if self.gdevice.kind == gpb.DEVICE_CUDA else "cpu"
                        self.caps.CopyFrom(self.auth.capabilities)
                        self.gdevice = self._choose_device(kind)
                    if self.session_id:
                        self._end_detached(self.session_id)
                except BaseException:
                    self.closed = True
                    self.fr.close()
                    raise
            self.open_session()
        finally:
            self._opening = False

    def _end_detached(self, old: bytes) -> None:
        """After a drop, reflopd keeps the old session waiting for its
        client, and RecoverSession refuses a session that is still running:
        resume it and end it, keeping its checkpoint, as reflop.resume's
        takeover does (GH#268)."""
        try:
            r = self.call(cpb.Envelope(open_session=cpb.OpenSession(device=self.gdevice, resume_session_id=old)),
                          timeout=60)
        except ReflopRemoteError as e:
            if "attached" in e.message:
                raise ReflopError("the server has not noticed yet that the connection dropped: call "
                                  "reflop.recover() again in a minute") from None
            return  # it ended already; its checkpoint, if any, is on the Owner's disk
        if r.session_opened.resumed:
            self.call(cpb.Envelope(close_session=cpb.CloseSession(keep_checkpoint=True)), timeout=60)

    def end_for_recovery(self) -> None:
        """reflop.recover() on a session that may still be running (ADR-152):
        end it the way a crash does, keeping its checkpoint, but only if
        reflopd holds one; otherwise reflopd refuses (ReflopRemoteError) and
        the session keeps running. A dropped connection is left to
        _new_session, which ends the detached session (GH#268); a server
        without "require_checkpoint" is left as it was."""
        with self._reopen:
            if self.closed or not self.session_id or "require_checkpoint" not in self.caps.capabilities:
                return
            try:
                # reflopd may first write the checkpoint to disk, for up to 60 s.
                self.call(cpb.Envelope(close_session=cpb.CloseSession(keep_checkpoint=True, require_checkpoint=True)),
                          timeout=120)
            except SessionLostError:
                return  # the connection dropped meanwhile: _new_session handles it as any drop

    def abandon_session(self, old: bytes) -> None:
        """reflop.recover() failed after opening a new session: end that
        session and name old again, so that recover() can be retried."""
        with self._reopen:
            if not self.closed and self.session_id and self.session_id != old:
                try:
                    self.call(cpb.Envelope(close_session=cpb.CloseSession()), timeout=60)
                except Exception:  # noqa: BLE001 - the retry opens another one anyway
                    pass
            self.session_id = old

    def _read_loop(self, fr: Framer) -> None:
        try:
            while True:
                self._deliver(fr.read())
        except Exception as e:  # noqa: BLE001 - connection ended
            if fr is self.fr:
                # Mark it closed before diagnostics(), which may wait for ssh:
                # a request sent meanwhile must reconnect, not write to a dead
                # pipe. _resumable is set first, so a request that sees
                # closed also sees this drop's _resumable (GH#269).
                on_purpose = self.closed
                with self._lock:
                    # Only a drop with nothing in flight but keepalive pings
                    # may be resumed: a failed request leaves the session in
                    # a state the program has not seen. Under the lock that
                    # request() registers under: a request counted here or
                    # one that sees closed.
                    busy = any(rid not in self._pings for rid in self._pending)
                    self._resumable = not (on_purpose or busy or self._finished)
                    self.closed = True
                why = "" if on_purpose else fr.diagnostics()
                _debug.log(f"connection ended: {e}{why}")
                self._fail_all(SessionLostError(cpb.ERROR_SESSION_LOST, f"connection to the server lost: {e}{why}"))

    def _send(self, env: cpb.Envelope) -> None:
        if self.closed or self._opening:
            self._ensure_open()
        self.fr.write(env)

    def _send_upload(self, rid: int, u: cpb.UploadTensor, part: memoryview) -> None:
        if self.closed or self._opening:
            self._ensure_open()
        self.fr.write_upload(upload_frame(rid, u, part), part)

    def _send_pack_chunk(self, rid: int, c: dpb.PackChunk, data) -> None:
        if self.closed or self._opening:
            self._ensure_open()
        self.fr.write_upload(pack_chunk_frame(rid, c, data), data)

    def _ensure_open(self) -> None:
        """A request on a dropped connection: re-attach to the same server
        session when the drop left nothing in flight (the server keeps a
        session for its TTL, 30 minutes by default); otherwise raise."""
        with self._reopen:
            if self._finished:
                raise SessionLostError(cpb.ERROR_SESSION_LOST, "connection is closed")
            if not self.closed:
                # Another thread reconnected meanwhile, or this one is
                # opening the session (_reopen is reentrant).
                return
            if not self._resumable or not self.session_id:
                raise SessionLostError(cpb.ERROR_SESSION_LOST,
                                       "the connection to the server was lost while requests were in flight")
            self._reconnect()

    def _reconnect(self) -> None:
        """Re-attach to the same server session; called with _reopen held."""
        _debug.log("reconnecting to resume the session")
        self._opening = True
        try:
            self._resume()
        finally:
            self._opening = False
        _debug.log("session resumed")

    def _resume(self) -> None:
        try:
            self._open()
        except Exception as e:  # noqa: BLE001 - the dial failed: the next request tries again
            raise SessionLostError(cpb.ERROR_SESSION_LOST, f"could not reconnect to the server to resume the "
                                   f"session (the next request tries again): {e}") from e
        self._resumable = False  # one resume per drop, counted once the dial worked
        try:
            r = self.call(cpb.Envelope(open_session=cpb.OpenSession(device=self.gdevice,
                                                                    resume_session_id=self.session_id)), timeout=60)
            if not r.session_opened.resumed:
                raise SessionLostError(cpb.ERROR_SESSION_LOST, "the server session could not be resumed")
        except BaseException as e:
            self.closed = True
            self.fr.close()
            if isinstance(e, SessionLostError):
                raise
            raise SessionLostError(cpb.ERROR_SESSION_LOST, f"the server session could not be resumed: {e}") from e
        self.numerics = r.session_opened.numerics

    def _keepalive(self) -> None:
        """Ping every 30 s for the connection's whole life, across
        reconnects, so idle NAT and SSH timeouts do not drop it. A dropped
        connection is not pinged: the program's next request reconnects."""
        while not self._stop.wait(self.KEEPALIVE):
            if self.closed:
                continue
            env = cpb.Envelope(ping=cpb.Ping(nonce=secrets.randbits(63)))
            try:
                fut = self.request(env)
            except Exception:  # noqa: BLE001 - dropped meanwhile; the next round checks again
                continue
            # A drop in the moment before this line counts the ping as a
            # request in flight, which only makes the drop not resumable.
            with self._lock:
                if env.request_id in self._pending:
                    self._pings.add(env.request_id)
            fut.add_done_callback(lambda _f, rid=env.request_id: self._ping_done(rid))

    def _ping_done(self, rid: int) -> None:
        with self._lock:
            self._pings.discard(rid)

    def take_over(self, old: bytes) -> None:
        """reflop.resume (ADR-075): end this connection's session, which
        holds nothing yet; end the session old if it still waits for its
        client, keeping its checkpoint; then open a new session to recover
        old into."""
        self.call(cpb.Envelope(close_session=cpb.CloseSession()), timeout=60)
        self.session_id = b""
        try:
            r = self.call(cpb.Envelope(open_session=cpb.OpenSession(device=self.gdevice, resume_session_id=old)),
                          timeout=60)
        except ReflopRemoteError as e:
            if "attached" in e.message:
                self.open_session()
                raise ReflopError("the earlier run's session is still connected to its process: stop that process "
                                  "first (if it has just died, try again in a minute)") from None
            r = None  # it ended already; its checkpoint, if any, is on the Owner's disk
        if r is not None and r.session_opened.resumed:
            self.call(cpb.Envelope(close_session=cpb.CloseSession(keep_checkpoint=True)), timeout=60)
        self.open_session()

    def close(self, keep_checkpoint: bool = False) -> None:
        # First, so no request after this point reconnects (a keepalive
        # ping included).
        self._finished = True
        self._stop.set()
        try:
            if not self.closed and self.session_id:
                self.request(cpb.Envelope(close_session=cpb.CloseSession(keep_checkpoint=keep_checkpoint))).result(10)
        except Exception:  # noqa: BLE001
            pass
        self.closed = True
        self.fr.close()


def not_paired_message(entry: ServerEntry) -> str:
    return (f"{entry.name} no longer accepts this machine's key: the Owner has revoked or unpaired "
            f"{entry.identity!r}. Run `reflop unpair {entry.name}` to forget this server; to use it again, "
            "pair with a new invite from the Owner.")


# ---------------------------------------------------------------- unpair

# What the server side did when `reflop unpair` told it (ADR-025).
UNPAIR_REVOKED = "revoked"          # the server revoked this machine's key now
UNPAIR_ALREADY = "already"          # the server had already stopped accepting the key
UNPAIR_UNREACHABLE = "unreachable"  # could not connect
UNPAIR_MISMATCH = "mismatch"        # a different server key: nothing was sent
UNPAIR_UNSUPPORTED = "unsupported"  # reflopd too old to know Unpair
UNPAIR_SKIPPED = "skipped"          # --local
UNPAIR_FAILED = "failed"            # anything else; detail says what


def unpair(name: str | None = None, local_only: bool = False) -> tuple[ServerEntry, str, str]:
    """Forget a paired server. Unless local_only, first tell it, which
    revokes this machine's key there. The local entry is removed whatever
    the server says: a server that cannot be reached must not keep a Guest
    from forgetting it. Returns (entry, outcome, detail)."""
    with config_lock():
        cfg = ClientConfig.load()
        entry = cfg.get(name)
        outcome, detail = (UNPAIR_SKIPPED, "") if local_only else _tell_unpair(entry)
        forget(cfg, entry.name)
        return entry, outcome, detail


def _tell_unpair(entry: ServerEntry) -> tuple[str, str]:
    try:
        key = keys.pairing_key(entry.key_id)
        fp = bytes.fromhex(entry.fingerprint)
    except (OSError, ValueError) as e:
        return UNPAIR_FAILED, sanitize(str(e), 300)
    try:
        if entry.transport == "ssh":
            fr = dial_ssh(entry.addresses[0], key, entry.fingerprint, entry.ssh_host_keys, entry.ssh_port,
                          key_id=entry.key_id)
        else:
            fr = dial_tls(entry.addresses, fp)
    except ServerKeyMismatch:
        return UNPAIR_MISMATCH, ""
    except (ReflopError, OSError) as e:
        return UNPAIR_UNREACHABLE, sanitize(str(e), 300)
    try:
        with _handshake_limit(fr, _handshake_seconds(entry.transport == "ssh")):
            hr = _hello(fr)
            if not hmac.compare_digest(hr.server_key_fingerprint, fp):
                return UNPAIR_MISMATCH, ""
            try:
                ar = _authenticate(fr, key, hr.server_nonce, fp)
            except ReflopRemoteError as e:
                if e.code == cpb.ERROR_UNAUTHENTICATED:
                    return UNPAIR_ALREADY, ""
                raise
            _verify_pairing(ar, entry.gpu_uuid, entry.identity_id)
            fr.write(cpb.Envelope(request_id=4, unpair=cpb.Unpair()))
            env = fr.read()
            body = env.WhichOneof("body")
            if body == "unpaired":
                return UNPAIR_REVOKED, ""
            if body == "error":
                if env.error.code == cpb.ERROR_PROTOCOL:
                    return UNPAIR_UNSUPPORTED, ""
                if env.error.code == cpb.ERROR_UNAUTHENTICATED:
                    return UNPAIR_ALREADY, ""
                raise ReflopRemoteError.from_pb(env.error)
            return UNPAIR_FAILED, "unexpected reply to Unpair"
    except (EOFError, BrokenPipeError):
        # SSH: sshd no longer lets this key in, or the connection dropped.
        return UNPAIR_UNREACHABLE, "the connection closed" + fr.diagnostics()
    except (ReflopError, OSError) as e:
        return UNPAIR_FAILED, sanitize(str(e), 300)
    finally:
        fr.close()


def forget(cfg: ClientConfig, name: str) -> None:
    """Remove a server from the config, with its pinned SSH host keys."""
    entry = cfg.servers.pop(name)
    if cfg.default == name:
        cfg.default = "" if entry.gpu_uuid else next((n for n, e in cfg.servers.items() if not e.gpu_uuid), "")
    cfg.save()
    if not any(s.fingerprint == entry.fingerprint and s.key_id == entry.key_id for s in cfg.servers.values()):
        _sshhost.forget(entry.fingerprint, entry.key_id)


def connect(server: str | None = None, kind: str = "auto", numerics: dict | None = None) -> RemoteConnection:
    entry = ClientConfig.load().get(server)
    return RemoteConnection(entry, kind=kind, numerics=numerics)


def admin(server: str | None = None):
    """An authenticated connection without a session (data and snapshot admin)."""
    entry = ClientConfig.load().get(server)
    conn = RemoteConnection.__new__(RemoteConnection)
    Connection.__init__(conn)
    conn._init_reopen()
    conn.entry = entry
    conn.key = keys.pairing_key(entry.key_id)
    conn.fp = bytes.fromhex(entry.fingerprint)
    conn._open()
    conn.caps = conn.auth.capabilities
    if conn.caps.limits.upload_chunk_bytes:
        conn.chunk_bytes = int(conn.caps.limits.upload_chunk_bytes)
    conn.session_id = b""
    return conn

