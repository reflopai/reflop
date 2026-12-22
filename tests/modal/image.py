# SPDX-License-Identifier: Apache-2.0
"""The Owner image: a clean Debian with reflopd installed by the release's own install.sh.

Layers, cheapest to change last:
  1. Debian + the tools install.sh needs (curl, ssh-keygen) and an unprivileged
     `owner` account. Modal runs containers as root; reflopd is meant to run
     as a normal user (doctor fails as root), so everything runs as `owner`.
  2. `install.sh --server --version vX.Y.Z` from that tag: downloads the
     release, checks the signature and SHA-256, installs /usr/local/bin/reflopd.
  3. `reflopd runtime install --variant cu132`: the pinned CPython + PyTorch
     (about 5 GB), downloaded once at build time on a CPU builder so that no
     GPU second is spent on it. Every file is checked against the build's lock.
  4. A test venv on top of that runtime (pytest and the test-only packages)
     and the tag's source tree (or --source's), for the in-container pytest stage.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[2]
APP_NAME = "reflop-modal-compat"
OWNER_HOME = "/home/owner"
REFLOP_HOME = f"{OWNER_HOME}/reflop"
SRC = "/opt/reflop-src"
TESTENV = "/opt/reflop-testenv"
REMOTE_DIR = "/opt/reflop-modal"
OVERRIDE = "/opt/reflopd-override"
BENCH_DIR = "/opt/reflop-bench"  # benchmark/per-latency and benchmark/live from this checkout
TEST_PACKAGES = "pytest hypothesis pyyaml protobuf cryptography safetensors numpy pillow"
# The same version on both sides: the GPT-2 workload compares a model built from a config.
TRANSFORMERS = "transformers==5.27.0"
# Built for the runtime's torch (2.15.0+cu132); --no-deps keeps pip from replacing that torch.
TORCHVISION = "torchvision==0.29.2"
TORCH_INDEX = "https://download.pytorch.org/whl/cu132"


def commit_of(ref: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--verify", f"{ref}^{{commit}}"],
                          check=True, capture_output=True, text=True).stdout.strip()


def cache_dir() -> Path:
    """Where builds are kept between runs: a directory of this user's that no one else can write to. In the shared
    temporary directory another user could put a tree under the expected name first, and the run would use it."""
    d = Path.home() / ".cache" / "reflop-modal"
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = d.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        raise SystemExit(f"{d} is not a directory of yours; remove it and try again")
    if stat.S_IMODE(st.st_mode) & 0o022:  # what is in it may not be this harness's
        raise SystemExit(f"others can write to {d}; remove it and try again")
    return d


def filled(out: Path, fill) -> Path:
    """`out`, made by `fill(directory)` the first time. It gets its name only when it is complete."""
    if not out.is_dir():
        tmp = Path(tempfile.mkdtemp(prefix=out.name + ".", dir=out.parent))
        try:
            fill(tmp)
            try:
                tmp.rename(out)
            except OSError:
                if not out.is_dir():  # else another run finished the same build first
                    raise
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return out


def source_tree(version: str, commit: str | None = None) -> Path:
    """The files the in-container tests need, from the tag or from `commit` (--source), extracted to a cache dir."""
    rev, key = (commit, commit[:12]) if commit else (f"v{version}", f"v{version}")

    def fill(out: Path) -> None:
        archive = subprocess.run(
            ["git", "-C", str(REPO), "archive", rev, "--", "client", "server/worker", "tests",
             "opset", "proto", "codegen", "spikes", "install.sh", "server/reflopd/internal/selfupdate/testdata",
             "server/reflopd/internal/suspend/helper.py"],
            check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(out)], input=archive, check=True)

    return filled(cache_dir() / f"src-{key}", fill)


def build_source(version: str, commit: str) -> tuple[Path, Path]:
    """reflopd (worker embedded) and the client wheel, built from `commit` for --source; cached per commit.

    Refuses a commit whose version or runtime lock differs from the release's: the Sandbox keeps the release's
    runtime, and the Guest venv pins the release's version."""
    m = re.search(r'^__version__ = "([^"]+)"', show_at(commit, "client/python/reflop/__init__.py"), re.M)
    if not m or m.group(1) != version:
        raise SystemExit(f"--source {commit[:12]} is version {m and m.group(1)}, not {version}: "
                         f"pass --version with the release it is based on")
    lock = "server/reflopd/internal/runtime/lock.json"
    if show_at(commit, lock) != show_at(f"v{version}", lock):
        raise SystemExit(f"--source {commit[:12]} changes the runtime lock; the Sandbox only has v{version}'s runtime")

    def fill(out: Path) -> None:
        archive = subprocess.run(["git", "-C", str(REPO), "archive", commit], check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(out)], input=archive, check=True)
        describe = subprocess.run(["git", "-C", str(REPO), "describe", "--tags", "--always", commit], check=True,
                                  capture_output=True, text=True).stdout.strip()
        subprocess.run(["make", "-C", str(out), "build", f"VERSION={describe}", f"COMMIT={commit}"], check=True)
        subprocess.run(["uv", "build", "-q", "--wheel", "--out-dir", str(out / "dist"), str(out / "client" / "python")],
                       check=True)

    out = filled(cache_dir() / f"build-{commit[:12]}", fill)
    return out / "bin" / "reflopd", next((out / "dist").glob("reflop-*.whl"))


def show_at(rev: str, path: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), "show", f"{rev}:{path}"], check=True, capture_output=True,
                          text=True).stdout


def owner_image(version: str, variant: str = "cu132", reflopd_binary: Path | None = None,
                source_commit: str | None = None) -> modal.Image:
    """reflopd_binary: a local build to test instead of the release's (mounted at OVERRIDE; the Sandbox copies
    it over /usr/local/bin/reflopd before any stage). The release's runtime stays: the build must have the
    release's runtime lock, so that it accepts that runtime. source_commit: the in-container tests come from
    that commit instead of the tag."""
    tag = f"v{version}"
    as_owner = f"runuser -u owner -- env HOME={OWNER_HOME} REFLOP_HOME={REFLOP_HOME}"
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("curl", "ca-certificates", "openssh-client", "procps", "iproute2", "util-linux", "kmod")
        .run_commands("useradd -m -u 1000 -s /bin/bash owner")
        .run_commands(
            f"curl -fsSL --proto '=https' -o /tmp/install.sh "
            f"https://raw.githubusercontent.com/reflopai/reflop/{tag}/install.sh",
            f"REFLOP_INSTALL_DIR=/usr/local/bin sh /tmp/install.sh --server --version {tag} 2>&1 | tee /opt/install.log",
            "reflopd version",
        )
        .run_commands(
            f"{as_owner} reflopd runtime install --variant {variant} 2>&1 | tail -n 20",
            f"{as_owner} reflopd runtime list",
            f"rm -rf {REFLOP_HOME}/runtime/downloads",
        )
        .run_commands(
            # The runtime's own CPython, so the in-container tests use the
            # same torch build the workers use. The runtime stays untouched:
            # test packages go into a venv that only sees its site-packages.
            f"py=$(ls -d {REFLOP_HOME}/runtime/*/python/bin/python3 | head -n 1) && "
            f"$py -m venv --system-site-packages {TESTENV} && "
            f"{TESTENV}/bin/python -m pip install -q {TEST_PACKAGES} {TRANSFORMERS}",
            f"{TESTENV}/bin/python -m pip install -q --no-deps --index-url {TORCH_INDEX} {TORCHVISION}",
            f"{TESTENV}/bin/python -c 'import torch, torchvision, transformers; print(torch.__version__, "
            f"torchvision.__version__, transformers.__version__)'",
            f"chown -R owner:owner {TESTENV}",
        )
        .add_local_dir(source_tree(version, source_commit), SRC, copy=True)
        .run_commands(f"chown -R owner:owner {SRC}")
        .add_local_dir(Path(__file__).parent / "remote", REMOTE_DIR)
        .add_local_dir(REPO / "benchmark" / "per-latency", f"{BENCH_DIR}/per-latency",
                       ignore=["results", "data", "graphs", "**/__pycache__"])
        .add_local_dir(REPO / "benchmark" / "live", f"{BENCH_DIR}/live", ignore=["**/__pycache__", "results"])
    )
    if reflopd_binary is not None:
        image = image.add_local_file(reflopd_binary, OVERRIDE)
    return image
