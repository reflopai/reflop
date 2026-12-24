#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pin the server compute runtime (PLAN.md §4.2, ADR-008).

Resolves each runtime variant with `uv pip compile`, then picks the exact
wheel file per architecture and records its URL and SHA-256. The output,
server/reflopd/internal/runtime/lock.json, is embedded into reflopd, so a
reflopd release fixes every byte of the runtime it installs. Guests can
never trigger, choose or modify this.

    python3 codegen/lock_runtime.py            # rewrite lock.json
    python3 codegen/lock_runtime.py --only filelock==4.3.3
                                               # move the named packages alone

--only takes requirements (a name, or a name with a version). Every other pin
and the CPython build stay as they are, to the byte, and the run fails if a
named package does not fit beside them, or adds or drops another one.

Supply chain (ADR-110). Each name resolves from one index only: torch from
its PyTorch index, which is marked explicit so nothing else is read from
it, and every other package from PyPI. A package that appears on PyPI under
a name the PyTorch index also hosts (the 2022 torchtriton pattern) is
therefore never picked over the other. The CPython build is downloaded,
its SHA-256 checked against the release's SHA256SUMS, and its GitHub
provenance attestation verified with `gh attestation verify` (needs the gh
CLI; REFLOP_LOCK_SKIP_ATTESTATION=1 skips it, with a warning). The new pins
are printed against the previous lock.json, by host, for review.
"""

from __future__ import annotations

import argparse
import hashlib
import html.parser
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "server/reflopd/internal/runtime/lock.json"
PY_MINOR = "3.12"
ARCHES = ("x86_64", "aarch64")
# Packages never installed into the runtime. triton is a JIT compiler; the
# worker never compiles kernels (invariant I1), so it is left out entirely.
EXCLUDE = {"triton"}

VARIANTS = {
    # name: (torch requirement, index, cuda, min driver, min cc, max cc)
    "cu132": ("torch==2.15.0", "https://download.pytorch.org/whl/cu132", "13.2", "580.65.06", [7, 5], [12, 1]),
    "cu126": ("torch==2.14.1", "https://download.pytorch.org/whl/cu126", "12.6", "525.60.13", [5, 0], [9, 0]),
    "cpu": ("torch==2.15.0", "https://download.pytorch.org/whl/cpu", "", "", None, None),
}
EXTRA = ["protobuf>=5.29,<7"]


class Links(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            d = dict(attrs)
            if "href" in d:
                self.links.append((d["href"], ""))

    def handle_data(self, data):
        if self.links and not self.links[-1][1]:
            self.links[-1] = (self.links[-1][0], data.strip())


def fetch(url: str, accept: str = "text/html") -> bytes:
    req = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": "reflop-lock/1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def files_for(index: str, name: str) -> list[tuple[str, str, str]]:
    """Return (filename, url, sha256) for every file of a project."""
    out = []
    if "pypi.org" in index:
        data = json.loads(fetch(f"https://pypi.org/simple/{norm(name)}/", "application/vnd.pypi.simple.v1+json"))
        for f in data["files"]:
            if "sha256" in f.get("hashes", {}):
                out.append((f["filename"], f["url"], f["hashes"]["sha256"]))
        return out
    base = f"{index}/{norm(name)}/"
    try:
        page = fetch(base).decode()
    except Exception:
        return out
    p = Links()
    p.feed(page)
    for href, text in p.links:
        url = urllib.parse.urljoin(base, href)
        m = re.search(r"#sha256=([0-9a-f]{64})", url)
        if not m:
            continue
        fn = urllib.parse.unquote(text or url.split("/")[-1].split("#")[0])
        out.append((fn, url.split("#")[0], m.group(1)))
    return out


def wheel_score(fn: str, version: str, arch: str) -> int | None:
    if not fn.endswith(".whl"):
        return None
    parts = fn[:-4].split("-")
    if len(parts) < 5:
        return None
    ver = urllib.parse.unquote(parts[1])
    if ver != version:
        return None
    py, abi, plat = parts[-3], parts[-2], parts[-1]
    cp = "cp" + PY_MINOR.replace(".", "")
    pys = py.split(".")
    if cp in pys and abi in (cp, "abi3", "none"):
        s = 30
    elif any(x.startswith("cp3") for x in pys) and abi == "abi3":
        s = 20
    elif ("py3" in pys or "py2.py3" in py) and abi == "none":
        s = 10
    else:
        return None
    ok = False
    for pl in plat.split("."):
        if pl == "any":
            ok = True
        m = re.fullmatch(r"manylinux_2_(\d+)_" + arch, pl)
        if m and int(m.group(1)) <= 28:
            ok = True
            s += int(m.group(1)) / 100
        if pl in (f"manylinux2014_{arch}", f"manylinux1_{arch}", f"manylinux2010_{arch}"):
            ok = True
    return int(s * 100) if ok else None


PYPI = "https://pypi.org/simple"


def project(req: str, index: str) -> str:
    """A pyproject.toml whose torch comes only from index (explicit), and
    everything else only from PyPI."""
    deps = ", ".join(json.dumps(r) for r in [req, *EXTRA])
    return (f'[project]\nname = "reflop-runtime-lock"\nversion = "0"\nrequires-python = ">={PY_MINOR}"\n'
            f"dependencies = [{deps}]\n\n"
            f'[[tool.uv.index]]\nname = "pytorch"\nurl = "{index}"\nexplicit = true\n\n'
            f'[tool.uv.sources]\ntorch = {{ index = "pytorch" }}\n')


def req_name(req: str) -> str:
    return norm(re.match(r"[A-Za-z0-9._-]*[A-Za-z0-9]", req)[0])


def resolve(variant: str, arch: str, only: list[str] = (), old: list[dict] = ()) -> list[dict]:
    """The wheels of one variant. With only, the pins in old but for the packages it names."""
    req, index, *_ = VARIANTS[variant]
    moved = {req_name(r) for r in only}
    kept = {p["name"]: p for p in old if p["name"] not in moved}
    with tempfile.TemporaryDirectory() as d:
        pyproject = Path(d) / "pyproject.toml"
        pyproject.write_text(project(req, index))
        constraints = Path(d) / "constraints.txt"
        constraints.write_text("".join(f"{r}\n" for r in [*only, *(f"{n}=={p['version']}" for n, p in kept.items())]))
        out = subprocess.run(
            ["uv", "pip", "compile", "-q", str(pyproject), "--python-version", PY_MINOR,
             "--python-platform", f"{arch}-manylinux_2_28", "--default-index", PYPI, "--no-header", "--no-annotate",
             "-c", str(constraints)],
            check=True, stdout=subprocess.PIPE, text=True).stdout
    pins = []
    for line in out.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, version = line.split("==")
        if norm(name) in EXCLUDE:
            continue
        if norm(name) in kept:
            pins.append(kept[norm(name)])
            continue
        if only and norm(name) not in moved:
            sys.exit(f"lock_runtime: {', '.join(only)} would add {name}=={version} to {variant}/{arch}")
        best = None
        # The file comes from the index the name resolved from.
        for fn, url, sha in files_for(index if norm(name) == "torch" else PYPI, name):
            sc = wheel_score(fn, version, arch)
            if sc is not None and (best is None or sc > best[0]):
                best = (sc, fn, url, sha)
        if best is None:
            sys.exit(f"lock_runtime: no wheel for {name}=={version} on {arch}")
        pins.append({"name": norm(name), "version": version, "file": best[1], "url": best[2], "sha256": best[3]})
        print(f"  {variant}/{arch}: {best[1]}", file=sys.stderr)
    if only and (gone := {p["name"] for p in old} - {p["name"] for p in pins}):
        sys.exit(f"lock_runtime: with {', '.join(only)}, {variant}/{arch} has no {', '.join(sorted(gone))}")
    return pins


def python_build() -> dict:
    rel = json.loads(fetch("https://api.github.com/repos/astral-sh/python-build-standalone/releases/latest", "application/json"))
    tag = rel["tag_name"]
    sums = fetch(f"https://github.com/astral-sh/python-build-standalone/releases/download/{tag}/SHA256SUMS").decode()
    res = {"release": tag}
    for arch in ARCHES:
        pat = re.compile(rf"^([0-9a-f]{{64}})\s+(cpython-({re.escape(PY_MINOR)}\.\d+)\+{tag}-{arch}-unknown-linux-gnu-install_only\.tar\.gz)$")
        for line in sums.splitlines():
            m = pat.match(line.strip())
            if m:
                res[arch] = {"file": m.group(2), "sha256": m.group(1),
                             "url": f"https://github.com/astral-sh/python-build-standalone/releases/download/{tag}/{m.group(2)}"}
                res["version"] = m.group(3)
    for arch in ARCHES:
        if arch not in res:
            sys.exit(f"lock_runtime: no CPython {PY_MINOR} build for {arch} in {tag}")
        verify_provenance(res[arch])
    return res


PBS_REPO = "astral-sh/python-build-standalone"


def verify_provenance(build: dict) -> None:
    """Download one CPython build, check its SHA-256 and verify its GitHub
    provenance attestation (SLSA, signed by the project's release workflow)."""
    if os.environ.get("REFLOP_LOCK_SKIP_ATTESTATION") == "1":
        print(f"lock_runtime: WARNING: not verifying the provenance of {build['file']}", file=sys.stderr)
        return
    gh = shutil.which("gh")
    if gh is None:
        sys.exit("lock_runtime: the gh CLI is needed to verify the CPython build's attestation "
                 "(or set REFLOP_LOCK_SKIP_ATTESTATION=1)")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / build["file"]
        req = urllib.request.Request(build["url"], headers={"User-Agent": "reflop-lock/1"})
        h = hashlib.sha256()
        with urllib.request.urlopen(req, timeout=300) as r, path.open("wb") as f:
            while chunk := r.read(1 << 20):
                h.update(chunk)
                f.write(chunk)
        if h.hexdigest() != build["sha256"]:
            sys.exit(f"lock_runtime: {build['file']} does not match SHA256SUMS")
        subprocess.run([gh, "attestation", "verify", str(path), "--repo", PBS_REPO], check=True,
                       stdout=subprocess.DEVNULL)
    print(f"  provenance verified: {build['file']}", file=sys.stderr)


def add_sizes(lock: dict) -> None:
    """Record each file's length: reflopd stops a download there. The hash
    still decides what is installed."""
    files = [b for b in lock["python"].values() if isinstance(b, dict)]
    files += [w for v in lock["variants"].values() for ws in v["wheels"].values() for w in ws]
    for f in files:
        if "size" in f:
            continue  # kept from the previous lock
        req = urllib.request.Request(f["url"], method="HEAD", headers={"User-Agent": "reflop-lock/1"})
        with urllib.request.urlopen(req, timeout=60) as r:
            f["size"] = int(r.headers["Content-Length"])


def review(old: dict, new: dict) -> None:
    """Print what changed against the previous lock, by host, for review."""
    def pins(lock):
        out = {}
        for v, var in lock.get("variants", {}).items():
            for arch, ws in var.get("wheels", {}).items():
                for w in ws:
                    out[(v, arch, w["name"])] = (w["version"], urllib.parse.urlsplit(w["url"]).hostname)
        return out
    a, b = pins(old), pins(new)
    hosts: dict[str, int] = {}
    for _key, (_ver, host) in b.items():
        hosts[host] = hosts.get(host, 0) + 1
    print("pins by host: " + ", ".join(f"{h} {n}" for h, n in sorted(hosts.items())), file=sys.stderr)
    for key in sorted(a.keys() | b.keys()):
        if a.get(key) != b.get(key):
            was = "-" if key not in a else f"{a[key][0]} ({a[key][1]})"
            now = "-" if key not in b else f"{b[key][0]} ({b[key][1]})"
            print(f"  {'/'.join(key)}: {was} -> {now}", file=sys.stderr)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="+", default=[], metavar="REQ", help="move these packages and nothing else")
    only = ap.parse_args(argv).only
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    pinned = {w["name"] for v in old.get("variants", {}).values() for ws in v["wheels"].values() for w in ws}
    if missing := sorted({req_name(r) for r in only} - pinned):
        sys.exit(f"lock_runtime: --only takes packages of the lock; not in it: {', '.join(missing)}")
    lock = {"format": 1, "python": old["python"] if only else python_build(), "variants": {}}
    for v, (req, _index, cuda, drv, ccmin, ccmax) in VARIANTS.items():
        lock["variants"][v] = {
            "torch": req.split("==")[1], "cuda": cuda, "min_driver": drv,
            "min_cc": ccmin, "max_cc": ccmax,
            "wheels": {arch: resolve(v, arch, only, old["variants"][v]["wheels"][arch] if only else ())
                       for arch in ARCHES},
        }
    add_sizes(lock)
    review(old, lock)
    OUT.write_text(json.dumps(lock, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}; review the changes above before committing it", file=sys.stderr)


if __name__ == "__main__":
    main()
