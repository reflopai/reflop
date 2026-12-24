# SPDX-License-Identifier: Apache-2.0
"""Make a live-suite run safe to publish.

    python -m live.sanitize run <results/RUN> <out_dir>     copy run.json and <suite>.json, scrubbed (no logs/)
    python -m live.sanitize text <in.md> <out.md> --run <results/RUN>
                                                          scrub a Markdown document with the names that run recorded
    python -m live.sanitize check <path>...               exit 1 if anything private is left

A run records the Owner's and Guest's host names, addresses, user paths, GPU UUIDs, `reflop status` and
`reflopd status` output and the command lines of processes on the Owner's GPU. `run` drops the status texts,
process command lines and network peer details, and in every remaining string replaces IP addresses, home
directories, the names in temporary directories, GPU UUIDs (whole or cut short) and other UUIDs, SSH public keys, key fingerprints (whole or cut short),
MAC and email addresses, invite codes, Tailscale MagicDNS names, the run's own server and host names, the Owner's user
name, this machine's host name and the user names in its paths with placeholders. `check` looks for the patterns `run`
replaces, in every text file; it cannot know names a run did not record (a host name that is not the ssh alias, for
example), so read a document before publishing it.
"""

from __future__ import annotations

import getpass
import json
import re
import socket
import sys
from pathlib import Path

from .markdown import outside_code

IPV4 = re.compile(r"(?<![A-Za-z0-9])(?<!\d\.)(?:\d{1,3}\.){3}\d{1,3}(?![A-Za-z0-9])(?!\.\d)")
IPV6 = re.compile(r"(?<![\w:])(?=[0-9a-fA-F:]*[a-fA-F])[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{0,4}){3,7}(?![\w:])")
# A short form ("fe80::1%en0") or one of digits only. Addresses in use start with a group of four digits, which
# keeps slices ("x[1::2]") and C++ names ("c10::") out.
IPV6_SHORT = re.compile(r"(?<![\w:])(?:[23][0-9a-fA-F]{3}|[fF][c-fC-F][0-9a-fA-F]{2})(?=[0-9a-fA-F:]*::)"
                        r"(?::{1,2}[0-9a-fA-F]{1,4}){0,7}(?:::)?(?:%[\w.-]+)?(?![\w:])")
IPV6_DIGITS = re.compile(r"(?<![\w:])[23]\d{3}(?::\d{1,4}){7}(?![\w:])")
MAC = re.compile(r"(?i)(?<![\w:-])[0-9a-f]{2}(?:([:-])[0-9a-f]{2})(?:\1[0-9a-f]{2}){4}(?![\w:-])")
# A second and third word only if they start with a capital and the path goes on ("/Users/John Smith/x").
HOMES = re.compile(r"(/Users/|/home/)(?!<user>)[^/\s'\"`:;,)\]]+(?:(?: [A-Z][\w.-]*){1,2}(?=/))?")
WIN_HOMES = re.compile(r"(?i:\b([a-z]:[\\/]+users[\\/]+))(?!<user>)[^\\/\s'\"`:;,)\]]+"
                       r"(?:(?: [A-Z][\w.-]*){1,2}(?=[\\/]))?")
ROOT_HOME = re.compile(r"(?<![\w/.~-])/root(?=/|\b)")
TILDE_HOME = re.compile(r"(?<![\w/~.])~(?!reflop/)[a-z_][a-z0-9_-]*(?=/)")
RUN_USER = re.compile(r"(/run/user/)\d+")
# A path in a temporary directory, macOS's own included. Its names can hold a user or a project ("/tmp/build-1000/
# -home-kim-proj/x.py"), so only the last one stays, and that only below another directory. A name can hold spaces: in
# quotes the path ends where they do, and a string that is one path ends it too, unless a file name comes before a
# space ("/tmp/a/x.py differs from b/y.py"). Elsewhere the rule is the one of HOMES.
TMP_DIR = r"((?:/+private)?(?:(?:/+var)?/+tmp|/+var/+folders)/+)(?!<tmp>(?![\w.<-]))"
TMP_WORD = r"(?:<[a-z]+>|[^/\s'\"`:;,)\]|\\<>])+"
TMP_SPACED = rf"{TMP_WORD}(?: {TMP_WORD})*"
TMP_QUOTED = re.compile(rf"(?<=['\"`]){TMP_DIR}({TMP_SPACED}(?:/+{TMP_SPACED})*)(?=/*\\*['\"`])")
TMP_PLAIN = r"(?:[^/\s.'\"`:;,)\]|\\<>]+ )*" + TMP_WORD
TMP_WHOLE = re.compile(rf"\A{TMP_DIR}({TMP_PLAIN}(?:/+{TMP_PLAIN})*)(?=/*\Z)")
TMP_NAME = rf"{TMP_WORD}(?:(?: [A-Z][\w.-]*){{1,2}}(?=/))?"
TMP = re.compile(rf"(?<![\w.~/-])(?<!<user>){TMP_DIR}({TMP_NAME}(?:/+{TMP_NAME})*)")
# A whole UUID, or one cut short (`reflopd status` and some messages print a prefix): 8 hex digits are enough.
GPU_UUID = re.compile(r"(?i)(?<![A-Za-z0-9])(gpu|mig)-[0-9a-f]{8}(?:-[0-9a-f]{1,12}){0,4}")
UUID = re.compile(r"(?i)(?<![A-Za-z0-9])[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}(?![A-Za-z0-9])")
SSH_KEY = re.compile(r"\b(ssh-(?:ed25519|rsa|dss)|ecdsa-sha2-nistp\d+|sk-ssh-ed25519@openssh\.com|"
                     r"sk-ecdsa-sha2-nistp256@openssh\.com) +AAAA[0-9A-Za-z+/]+=*")
# The key without its type in front: every body starts with the type's length and name.
SSH_KEY_BODY = re.compile(r"AAAA(?:[BC]3NzaC1|E2VjZHNh|GnNrLXNz|InNrLWVj)[0-9A-Za-z+/]*=*")
SSH_FINGERPRINT = re.compile(r"\b(SHA256:)[0-9A-Za-z+/]{8,}=*")
# reFLOP's own fingerprints, whole or cut short: "key db3d…", "identity key: f6bd…", {"fingerprint": "…"}.
KEY_LABEL = r"(?:key|fingerprint)s?"
KEY_FINGERPRINT = re.compile(rf"(?i)(?<![A-Za-z0-9])({KEY_LABEL}(?:[\"']?\s*[:=]\s*[\"']?|\s+))[0-9a-f]{{16,64}}(?![0-9a-z])")
INVITE = re.compile(r"reflop1-[A-Za-z0-9_\-.~+=/]+")
MAGICDNS = re.compile(r"(?i)\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.ts\.net\b")
# Not the names of ssh algorithms, and not a git remote.
EMAIL = re.compile(r"(?i)(?<![\w.+-])(?!git@)[\w.+-]+@(?!openssh\.com|libssh\.org)[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}(?![\w-])")
PATTERNS = {"IP address": IPV4, "IPv6 address": IPV6, "short IPv6 address": IPV6_SHORT, "IPv6 address in digits": IPV6_DIGITS,
            "MAC address": MAC, "home directory": HOMES, "Windows home directory": WIN_HOMES,
            "root's home directory": ROOT_HOME, "~user directory": TILDE_HOME, "user's runtime directory": RUN_USER,
            "temporary directory": TMP,
            "GPU UUID": GPU_UUID, "UUID": UUID, "SSH public key": SSH_KEY, "SSH key body": SSH_KEY_BODY,
            "SSH key fingerprint": SSH_FINGERPRINT, "key fingerprint": KEY_FINGERPRINT, "invite code": INVITE,
            "MagicDNS name": MAGICDNS, "email address": EMAIL}

# The reports are built from these fields and values, so they are never replaced in a text. A server with such a name is
# replaced in the settings only.
REPORT_WORDS = {"pass", "fail", "xfail", "skip", "settings", "suites", "suite", "description", "meta", "cases", "metrics",
                "counts", "status", "detail", "group", "seconds", "name"}
# Names that are not private and appear everywhere: the suite's own pairing and identity names, the client's default
# pairing name, and account names that say nothing.
GENERIC = {"e2e", "local", "guest", "default", "localhost", "gpu", "root", "reflop", "user"} | REPORT_WORDS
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
            found.add(n.split("@")[-1])                   # user@host.domain -> host.domain, host, user
            found.add(n.split("@")[-1].split(".")[0])
            found.update(n.split("@")[:-1])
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


# What scrub() writes, and no other word in angle brackets: that can be a name.
PLACEHOLDER = re.compile(r"((?:gpu-|mig-|reflop1-)?<(?:email|host|invite|ip|key|mac|owner|root|server|tmp|uid|user|uuid)>"
                         r"(?:\.ts\.net)?)")


ESCAPE = re.compile(r"(\\+[nrt])")


def patterns(text: str) -> str:
    # Longer forms go before the ones they contain.
    text = SSH_KEY.sub(lambda m: m.group(1) + " <key>", text)
    text = SSH_KEY_BODY.sub("<key>", text)
    text = SSH_FINGERPRINT.sub(lambda m: m.group(1) + "<key>", text)
    text = KEY_FINGERPRINT.sub(lambda m: m.group(1) + "<key>", text)
    text = INVITE.sub("reflop1-<invite>", text)
    text = EMAIL.sub("<email>", text)
    text = MAGICDNS.sub("<host>.ts.net", text)
    text = GPU_UUID.sub(lambda m: m.group(1).lower() + "-<uuid>", text)
    text = UUID.sub("<uuid>", text)
    for rx in (MAC, IPV4, IPV6_SHORT, IPV6_DIGITS, IPV6):
        text = rx.sub("<ip>" if rx is not MAC else "<mac>", text)
    text = WIN_HOMES.sub(lambda m: m.group(1) + "<user>", text)
    text = ROOT_HOME.sub("/<root>", text)
    text = HOMES.sub(lambda m: m.group(1) + "<user>", text)
    text = TILDE_HOME.sub("~<user>", text)
    for rx in (TMP_QUOTED, TMP_WHOLE, TMP):
        text = rx.sub(lambda m: m.group(1) + "<tmp>" + "".join(m.group(2).rpartition("/")[1:] if "/" in m.group(2) else ()),
                      text)
    return RUN_USER.sub(lambda m: m.group(1) + "<uid>", text)


def names_rx(names: list[str]) -> re.Pattern:
    return re.compile(r"(?<![\w])(?:" + "|".join(map(re.escape, names)) + r")(?![\w])", re.I)


def scrub(text: str, names: list[str]) -> str:
    # A name with an address or an identifier in it ("box-100.64.0.1.lan") goes first and whole: the patterns would
    # replace its middle and leave the rest readable.
    if whole := [n for n in names if (p := patterns(n)) != n and not PLACEHOLDER.fullmatch(p)]:
        text = names_rx(whole).sub("<server>", text)
    # The other names last: a name such as "gpu" or "fd7a" could otherwise cut a UUID, a key or an address in two and
    # leave the rest readable.
    text = patterns(text)
    # Literal "\n" text (a quoted log): its "n" hides the start of an address. Not before the pass above, which needs
    # "C:\Users\nick" whole.
    if ESCAPE.search(text):
        text = "".join(p if i % 2 else patterns(p) for i, p in enumerate(ESCAPE.split(text)))
    if names:
        rx = names_rx(names)
        parts = PLACEHOLDER.split(text)     # odd entries are placeholders already
        text = "".join(p if i % 2 else rx.sub("<server>", p) for i, p in enumerate(parts))
    return text


# A placeholder in Markdown with the backslashes before it, and the Windows path that puts a single one there.
MD_PLACEHOLDER = re.compile(rf"(\\*){PLACEHOLDER.pattern}")
WIN_PATH_END = re.compile(r"(?i)\b[a-z]:\\users\Z")


def scrub_markdown(text: str, names: list[str]) -> str:
    """scrub(), with the placeholders escaped outside code: GitHub takes `<server>` for an HTML tag (GH#402). Other
    angle brackets are the author's own Markdown."""
    def escape(piece: str) -> str:
        def one(m):
            slashes, ph = m[1], m[2]
            if slashes == "\\" and WIN_PATH_END.search(piece[:m.start()]):
                slashes = slashes * 2                     # part of the path, not an escape
            elif len(slashes) % 2 and ph[0] == "<":
                return m[0]                               # escaped already
            return slashes + ph.replace("<", "\\<")
        return MD_PLACEHOLDER.sub(one, piece)
    return outside_code(scrub(text, names), escape)


def scrub_value(key: str, v, names: list[str]):
    """The value of a JSON field. A fingerprint there has no word in front of it to know it by."""
    if isinstance(v, str) and re.search(rf"(?i)(?:^|_){KEY_LABEL}$", key) and re.fullmatch(r"(?i)[0-9a-f]{16,64}…?", v):
        return "<key>"
    return walk(v, names)


def keys(obj) -> set[str]:
    if isinstance(obj, list):
        return {k for x in obj for k in keys(x)}
    if isinstance(obj, dict):
        return set(obj) | {k for x in obj.values() for k in keys(x)}
    return set()


def renamed_values(obj, names: list[str], key: str = "") -> set[str]:
    """The fields whose whole value is one of the names: a user name can also be a measurement's label."""
    if isinstance(obj, dict):
        return {f for k, v in obj.items() for f in renamed_values(v, names, k)}
    if isinstance(obj, list):
        return {f for x in obj for f in renamed_values(x, names, key)}
    return {f"{key}={obj}"} if isinstance(obj, str) and key != "server" and obj.lower() in map(str.lower, names) else set()


def walk(obj, names):
    if isinstance(obj, str):
        return scrub(obj, names)
    if isinstance(obj, list):
        return [walk(x, names) for x in obj]
    if isinstance(obj, dict):
        return {scrub(k, names): scrub_value(k, v, names) for k, v in obj.items()}
    return obj


def sanitize_run_json(run: dict) -> dict:
    run = {k: v for k, v in run.items() if k not in DROP_RUN_KEYS}
    s = dict(run.get("settings") or {})
    for k in ("owner_ssh", "owner"):
        if s.get(k):
            s[k] = "local" if str(s[k]).startswith("local") else "<owner>"
    if str(s.get("server")).lower() in REPORT_WORDS:
        s["server"] = "<server>"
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
    run = sanitize_run_json(run)
    (dst / "run.json").write_text(json.dumps(walk(run, names), separators=(",", ":")) + "\n")
    fields, values = keys(run), set()
    for f in sorted(src.glob("*.json")):
        if f.name != "run.json":
            d = json.loads(f.read_text())
            (dst / f.name).write_text(json.dumps(walk(d, names), separators=(",", ":")) + "\n")
            fields |= keys(d)
            values |= renamed_values(d, names)
    # A field can be a name (results by server), so names are replaced there too. If a name is also a field of the
    # suite's own ("status"), the copy has lost that field: say so.
    if lost := sorted(k for k in fields if scrub(k, names) != scrub(k, [])):
        print(f"warning: replaced as field names too: {', '.join(lost)}; check that the reports still read {dst}",
              file=sys.stderr)
    # The same for a value the reports select by ("policy": "resident").
    if values:
        print(f"warning: replaced as whole values too: {', '.join(sorted(values))}; check that the reports still read "
              f"{dst}", file=sys.stderr)
    return names


def leaks(text: str) -> list[str]:
    # A Markdown report escapes the placeholders ("/home/\\<user>").
    text = re.sub(rf"\\+(?={PLACEHOLDER.pattern})", "", text)
    # In JSON a line break is written as \n, and its "n" would look like the start of the next word.
    texts = {text, ESCAPE.sub("  ", text)}
    return sorted({f"{what}: {m.group(0)!r}" for what, rx in PATTERNS.items() for t in texts for m in rx.finditer(t)})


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
        Path(a[2]).write_text(scrub_markdown(Path(a[1]).read_text(), names))
        return 0
    if a[:1] == ["check"] and len(a) >= 2:
        return check([Path(x) for x in a[1:]])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
