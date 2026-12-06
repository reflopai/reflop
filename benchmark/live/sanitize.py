# SPDX-License-Identifier: Apache-2.0
"""Make a live-suite run safe to publish.

    python -m live.sanitize run <results/RUN> <out_dir>     copy run.json and <suite>.json, scrubbed (no logs/)
    python -m live.sanitize text <in.md> <out.md> --run <results/RUN>
                                                          scrub a document with the names that run recorded
    python -m live.sanitize check <path>...               exit 1 if anything private is left

A run records the Owner's and Guest's host names, addresses, user paths, GPU UUIDs, `reflop status` and
`reflopd status` output and the command lines of processes on the Owner's GPU. `run` drops the status texts,
process command lines and network peer details, and in every remaining string replaces IP addresses, home
directories, GPU UUIDs (whole or cut short), SSH public keys, invite codes, Tailscale MagicDNS names, the run's own
server and host names, this machine's host name and the user names in its paths with placeholders. `check` looks for
the patterns `run` replaces, in every text file; it cannot know names a run did not record, so read a document before
publishing it.
"""

from __future__ import annotations

import getpass
import json
import re
import socket
import sys
from pathlib import Path

IPV4 = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
IPV6 = re.compile(r"(?<![\w:])(?=[0-9a-fA-F:]*[a-fA-F])[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{0,4}){3,7}(?![\w:])")
HOMES = re.compile(r"(/Users/|/home/)(?!<user>)[^/\s'\"`:;,)\]]+")
WIN_HOMES = re.compile(r"(?i)\b([a-z]:[\\/]+users[\\/]+)(?!<user>)[^\\/\s'\"`:;,)\]]+")
ROOT_HOME = re.compile(r"(?<![\w/.~-])/root(?=/|\b)")
# A whole UUID, or one cut short (`reflopd status` and some messages print a prefix): 8 hex digits are enough.
GPU_UUID = re.compile(r"(?i)\bgpu-[0-9a-f]{8}(?:-[0-9a-f]{1,12}){0,4}")
SSH_KEY = re.compile(r"\b(ssh-(?:ed25519|rsa|dss)|ecdsa-sha2-nistp\d+|sk-ssh-ed25519@openssh\.com|"
                     r"sk-ecdsa-sha2-nistp256@openssh\.com) +AAAA[0-9A-Za-z+/]+=*")
INVITE = re.compile(r"reflop1-[A-Za-z0-9_\-.~+=/]+")
MAGICDNS = re.compile(r"(?i)\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.ts\.net\b")
PATTERNS = {"IP address": IPV4, "IPv6 address": IPV6, "home directory": HOMES, "Windows home directory": WIN_HOMES,
            "root's home directory": ROOT_HOME, "GPU UUID": GPU_UUID, "SSH public key": SSH_KEY,
            "invite code": INVITE, "MagicDNS name": MAGICDNS}

# Names that are not private and appear everywhere (the suite's own pairing and identity names).
GENERIC = {"e2e", "local", "guest", "default", "localhost"}
DROP_RUN_KEYS = ("reflop_status", "reflopd_status_start", "reflopd_status_end")


def names_of(run: dict) -> list[str]:
    """Host and server names a run recorded (pairing name, ssh host, Tailscale peers)."""
    s = run.get("settings") or {}
    out = [s.get("server"), s.get("owner_ssh")]
    owner = s.get("owner") or ""
    if owner.startswith("ssh "):
        out.append(owner[4:])
    for k in ("network_start", "network_end"):
        ts = (run.get(k) or {}).get("tailscale") or {}
        out.append(ts.get("peer"))
    found = set()
    for n in out:
        if isinstance(n, str) and len(n) >= 3 and n not in ("(none)", "none"):
            found.add(n)
            found.add(n.split("@")[-1].split(".")[0])     # user@host.domain -> host
    return sorted((n for n in found if len(n) >= 3 and n.lower() not in GENERIC), key=len, reverse=True)


def local_names() -> list[str]:
    """This machine's host name, long and short: the sanitizer runs where the suite ran (the Guest), and a run can
    carry that name in paths, prompts and tracebacks without recording it as a setting."""
    out = set()
    try:
        h = socket.gethostname()
    except OSError:
        return []
    for n in (h, h.split(".")[0], h.removesuffix(".local")):
        if len(n) >= 3 and n.lower() not in GENERIC:
            out.add(n)
    return sorted(out, key=len, reverse=True)


def users_in(texts: list[str]) -> set[str]:
    """User names from home directories in the run (a temporary directory can carry them outside one), and the
    user running the sanitizer, who usually ran the suite."""
    found = {m.group(0).split("/")[2] for t in texts for m in HOMES.finditer(t)}
    try:
        found.add(getpass.getuser())
    except Exception:  # noqa: BLE001 - no user name to add
        pass
    return {u for u in found if len(u) >= 3 and u.lower() not in GENERIC}


def strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for x in obj:
            yield from strings(x)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from strings(v)


def scrub(text: str, names: list[str]) -> str:
    # Keys and invites first: a name or address could otherwise cut one in two and leave the rest readable.
    text = SSH_KEY.sub(lambda m: m.group(1) + " <key>", text)
    text = INVITE.sub("reflop1-<invite>", text)
    text = MAGICDNS.sub("<host>.ts.net", text)
    for n in names:
        text = re.sub(rf"(?<![\w]){re.escape(n)}(?![\w])", "<server>", text, flags=re.I)
    text = GPU_UUID.sub("gpu-<uuid>", text)
    text = IPV4.sub("<ip>", text)
    text = IPV6.sub("<ip>", text)
    text = WIN_HOMES.sub(lambda m: m.group(1) + "<user>", text)
    text = ROOT_HOME.sub("/<root>", text)
    return HOMES.sub(lambda m: m.group(1) + "<user>", text)


def walk(obj, names):
    if isinstance(obj, str):
        return scrub(obj, names)
    if isinstance(obj, list):
        return [walk(x, names) for x in obj]
    if isinstance(obj, dict):
        return {scrub(k, names): walk(v, names) for k, v in obj.items()}
    return obj


def sanitize_run_json(run: dict) -> dict:
    run = {k: v for k, v in run.items() if k not in DROP_RUN_KEYS}
    s = dict(run.get("settings") or {})
    for k in ("owner_ssh", "owner"):
        if s.get(k):
            s[k] = "local" if str(s[k]).startswith("local") else "<owner>"
    run["settings"] = s
    for k in ("owner_gpu_start", "owner_gpu_end"):
        g = run.get(k)
        if isinstance(g, dict):
            run[k] = {kk: v for kk, v in g.items() if kk != "processes"}
            run[k]["processes"] = [{"used_memory_mib": p.get("used_memory_mib"), "reflop_worker": p.get("reflop_worker")}
                                   for p in g.get("processes", [])]
    for k in ("network_start", "network_end"):
        n = run.get(k)
        if isinstance(n, dict):
            ts = n.get("tailscale") or {}
            run[k] = {kk: v for kk, v in n.items() if kk.startswith("ping") and isinstance(v, (int, float, dict))
                      and not isinstance(v, bool)}
            if isinstance(n.get("interface"), str):
                run[k]["interface"] = n["interface"]
            if ts.get("path"):
                run[k]["tailscale_path"] = ts["path"]
    return run


def run_names(src: Path) -> list[str]:
    """Every name to replace in a run: its server and host names and the user names it contains."""
    run = json.loads((src / "run.json").read_text())
    texts = [t for f in sorted(src.glob("*.json")) for t in strings(json.loads(f.read_text()))]
    return sorted(set(names_of(run)) | set(local_names()) | users_in(texts), key=len, reverse=True)


def sanitize_run(src: Path, dst: Path) -> list[str]:
    run = json.loads((src / "run.json").read_text())
    names = run_names(src)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "run.json").write_text(json.dumps(walk(sanitize_run_json(run), names), separators=(",", ":")) + "\n")
    for f in sorted(src.glob("*.json")):
        if f.name != "run.json":
            d = json.loads(f.read_text())
            (dst / f.name).write_text(json.dumps(walk(d, names), separators=(",", ":")) + "\n")
    return names


def leaks(text: str) -> list[str]:
    return [f"{what}: {m.group(0)!r}" for what, rx in PATTERNS.items() for m in rx.finditer(text)]


def text_of(f: Path) -> str | None:
    """A file's text, or None for a binary file (an image)."""
    b = f.read_bytes()
    if b"\0" in b:
        return None
    try:
        return b.decode()
    except UnicodeDecodeError:
        return None


def check(paths: list[Path]) -> int:
    """Every text file, whatever its name: a report can hold SVG figures, notes and data in any format."""
    bad = 0
    for p in paths:
        for f in sorted(p.rglob("*") if p.is_dir() else [p]):
            t = text_of(f) if f.is_file() else None
            for found in leaks(t or "")[:5]:
                print(f"{f}: {found}")
                bad += 1
    return 1 if bad else 0


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if a[:1] == ["run"] and len(a) == 3:
        names = sanitize_run(Path(a[1]), Path(a[2]))
        print(f"wrote {a[2]} ({len(names)} names replaced)")
        return 0
    if a[:1] == ["text"] and len(a) == 5 and a[3] == "--run":
        names = run_names(Path(a[4]))
        Path(a[2]).write_text(scrub(Path(a[1]).read_text(), names))
        return 0
    if a[:1] == ["check"] and len(a) >= 2:
        return check([Path(x) for x in a[1:]])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
