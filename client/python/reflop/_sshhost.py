# SPDX-License-Identifier: Apache-2.0
"""SSH host-key pinning for SSH pipe mode (SEC_SWEEP L6).

SSH invites carry the server's sshd host keys. They go into a known_hosts
file owned by reflop, under a HostKeyAlias tied to the server's reflop key,
and ssh runs with StrictHostKeyChecking=yes and without a configuration file.
The user's own known_hosts and ssh_config settings therefore cannot vouch for
an impostor. Mirrors pkg/sshhost (reflopd, libreflop) and clib/go/sshargs.go.
"""

from __future__ import annotations

import base64
import os
import re
import shlex
import struct
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import quote

from .config import config_dir
from .errors import ReflopError, sanitize

TYPES = ("ssh-ed25519", "ecdsa-sha2-nistp256", "ecdsa-sha2-nistp384", "ecdsa-sha2-nistp521", "ssh-rsa")
MAX_KEYS = 4

# Options for every SSH pipe connection, pinned or not. ssh reads no
# configuration file (-F none): options cannot take back what a file adds to
# a list, such as SendEnv or another IdentityFile. user_options() brings back
# what the connection itself needs (ADR-195).
BASE_OPTIONS = ("-F", "none", "-o", "PreferredAuthentications=publickey", "-o", "IdentityAgent=none",
                "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "-o", "IdentitiesOnly=yes",
                "-o", "ForwardAgent=no", "-o", "ForwardX11=no", "-o", "ClearAllForwardings=yes",
                "-o", "PermitLocalCommand=no", "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no")

# What user_options keeps of the user's ssh configuration: how to reach the
# host, by the names `ssh -G` prints. HostKeyAlgorithms is left out: a list
# given by name stops ssh from asking for the type of the pinned key first.
_REACH = ("hostname", "port", "user")
_KEEP = ("addressfamily", "bindaddress", "bindinterface", "canonicaldomains", "ciphers", "compression",
         "connectionattempts", "connecttimeout", "ipqos", "kexalgorithms", "macs", "proxyusefdpass", "rekeylimit",
         "serveralivecountmax", "tcpkeepalive",
         "requiredrsasize", "revokedhostkeys")  # these two only refuse keys
# Without pinned keys (paired before 0.1.6) the user's own settings decide
# which host keys ssh trusts.
_KEEP_UNPINNED = ("checkhostip", "globalknownhostsfile", "hostkeyalias", "knownhostscommand", "userknownhostsfile",
                  "verifyhostkeydns")


def user_options(ssh: str, target: str, port: int | None, pinned: bool, timeout: float = 30) -> list[str]:
    """The user's ssh settings for target that say how to reach it, as
    options. `ssh -G` prints them and connects to nothing."""
    args = ["-p", str(port)] if port else []
    # With the command: a "Match command" or "Match sessiontype" may choose the
    # route. ssh refuses one next to a RemoteCommand of the user's.
    mine = _settings([ssh, "-G", "-o", "RemoteCommand=none", *args, "--", target, "reflop-stdio"], target, timeout)
    default = _settings([ssh, "-G", "-F", "none", *args, "--", target, "reflop-stdio"], target, timeout)
    out = []
    for k in _REACH:
        if k in mine:
            v = mine[k]
            # ssh expands HostName again: "%" (an IPv6 zone) must be doubled.
            # Newer versions expand User too; ask only if it matters.
            if "%" in v and (k == "hostname" or k == "user" and _settings(
                    [ssh, "-G", "-F", "none", "-o", "User=a%%b", "--", "h"], target, timeout).get("user") == "a%b"):
                v = v.replace("%", "%%")
            out += ["-o", f"{k}={_word(v)}"]
    for k in _KEEP + (() if pinned else _KEEP_UNPINNED):
        if k in mine and mine[k] != default.get(k):
            v = mine[k]
            if k.endswith("knownhostsfile"):
                v = _files(k, v)
            elif k == "revokedhostkeys":
                v = _word(v.replace("%", "%%"))  # expanded again, like HostName
            out += ["-o", f"{k}={v}"]
    if mine.get("proxyjump", "none") != "none":
        out += ["-o", "proxycommand=" + _jump(ssh, mine["proxyjump"])]
    elif mine.get("proxycommand", "none") != "none":
        out += ["-o", "proxycommand=" + mine["proxycommand"]]
    return out


def _word(v: str) -> str:
    """One word of an option, quoted if ssh would read it as another."""
    if not re.search(r"[\s\"'\\#]", v):
        return v
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _files(key: str, value: str) -> str:
    """The files of a list as `ssh -G` prints it: one space between two, and
    no quotes around a name that has spaces itself. The files that exist say
    where such a name ends. ssh prints the user's files with their "%h"
    expanded and expands them again; it never expands the global ones."""
    words, out = value.split(" "), []
    while words:
        n = next((n for n in range(len(words), 1, -1) if os.path.isfile(os.path.expanduser(" ".join(words[:n])))), 1)
        name = " ".join(words[:n])
        out.append(_word(name.replace("%", "%%") if key == "userknownhostsfile" else name))
        words = words[n:]
    return " ".join(out)


def _settings(cmd: list[str], target: str, timeout: float) -> dict[str, str]:
    try:
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ReflopError(f"cannot run ssh: {e}") from None
    if p.returncode != 0:
        why = sanitize(p.stderr.decode(errors="replace").strip(), 300)
        raise ReflopError(f"ssh cannot read its settings for {sanitize(target, 300)} (ssh: {why})")
    out: dict[str, str] = {}
    for line in p.stdout.decode(errors="surrogateescape").splitlines():
        k, _, v = line.partition(" ")
        out.setdefault(k.lower(), v)
    return out


def _jump(ssh: str, hops: str) -> str:
    """ProxyJump as the ProxyCommand ssh makes of it, but without -F: the
    jump hosts are the user's own, with the user's settings for them."""
    first, _, last = hops.rpartition(",")
    cmd = [ssh] + (["-J", first] if first else [])
    if last.startswith("ssh://"):
        dest = last
    else:
        user, at, host = last.rpartition("@")
        dest = "ssh://" + quote(user, safe="") + at + host  # ssh decodes a URI: "+" is a space there
    return " ".join(shlex.quote(c).replace("%", "%%") for c in cmd) + " -W '[%h]:%p' -- " + \
        shlex.quote(dest).replace("%", "%%")


def parse(line: str) -> tuple[str, bytes]:
    """Check a "type base64 [comment]" line; return (type, key blob)."""
    f = line.split()
    if len(f) < 2:
        raise ValueError('expected "type base64"')
    if f[0] not in TYPES:
        raise ValueError(f"unsupported host key type {f[0][:40]!r}")
    try:
        blob = base64.b64decode(f[1], validate=True)
    except ValueError:
        raise ValueError("malformed host key") from None
    if len(blob) < 4 or len(blob) > 2048:
        raise ValueError("malformed host key")
    (n,) = struct.unpack(">I", blob[:4])
    if n > len(blob) - 4 or blob[4:4 + n] != f[0].encode():
        raise ValueError("host key type does not match its data")
    return f[0], blob


def normalize(lines) -> list[str]:
    """Validate invite host keys and return them as "type base64" lines."""
    if len(lines) > MAX_KEYS:
        raise ValueError("too many SSH host keys in the invite")
    out = []
    for line in lines:
        t, blob = parse(line)
        out.append(f"{t} {base64.b64encode(blob).decode()}")
    return out


def alias(fingerprint_hex: str) -> str:
    return "reflop-" + fingerprint_hex


def quote_option(path: str) -> str:
    if any(c in path for c in '"\n\r'):
        raise ValueError(f"unsupported character in path {path!r}")
    return '"' + path.replace("%", "%%") + '"'


def known_hosts_options(fingerprint_hex: str, host_keys: list[str], key_id: str = "") -> list[str]:
    """ssh options that trust only host_keys; [] if none were recorded."""
    if not host_keys:
        return []
    a = alias(fingerprint_hex)
    data = "".join(f"{a} {k}\n" for k in normalize(host_keys))
    d = config_dir() / "ssh_known_hosts"
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = d / _pin_name(fingerprint_hex, key_id)
    try:
        same = path.read_text() == data
    except OSError:
        same = False
    if not same:
        _write_atomic(path, data)
    return ["-o", "UserKnownHostsFile=" + quote_option(str(path)), "-o", "GlobalKnownHostsFile=/dev/null",
            "-o", "HostKeyAlias=" + a, "-o", "CheckHostIP=no"]


def _pin_name(fingerprint_hex: str, key_id: str) -> str:
    return f"{fingerprint_hex}-{key_id}" if key_id else fingerprint_hex


def forget(fingerprint_hex: str, key_id: str = "") -> None:
    """Delete the host keys pinned for a server (`reflop unpair`)."""
    name = _pin_name(fingerprint_hex, key_id)
    if not re.fullmatch(r"[0-9a-f]{64}(?:-[0-9a-f]{64})?", name):
        return  # not a name this module wrote
    try:
        (config_dir() / "ssh_known_hosts" / name).unlink()
    except FileNotFoundError:
        pass


def _write_atomic(path: Path, data: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix="." + path.name + ".tmp-")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(data)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
