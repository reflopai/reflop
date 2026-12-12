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
     and the tag's source tree, for the in-container pytest stage.
"""

from __future__ import annotations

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


def source_tree(version: str) -> Path:
    """The tag's files that the in-container tests need, extracted to a cache dir."""
    out = Path(tempfile.gettempdir()) / f"reflop-modal-src-v{version}"
    if not (out / "spikes").is_dir():
        out.mkdir(parents=True, exist_ok=True)
        archive = subprocess.run(
            ["git", "-C", str(REPO), "archive", f"v{version}", "--", "client", "server/worker", "tests",
             "opset", "proto", "codegen", "spikes", "install.sh", "server/reflopd/internal/selfupdate/testdata",
             "server/reflopd/internal/suspend/helper.py"],
            check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(out)], input=archive, check=True)
    return out


def owner_image(version: str, variant: str = "cu132", reflopd_binary: Path | None = None) -> modal.Image:
    """reflopd_binary: a local build to test instead of the release's (mounted at OVERRIDE; the Sandbox copies
    it over /usr/local/bin/reflopd before any stage). The release's runtime stays: the build must be the same
    version, so that it accepts that runtime."""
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
        .add_local_dir(source_tree(version), SRC, copy=True)
        .run_commands(f"chown -R owner:owner {SRC}")
        .add_local_dir(Path(__file__).parent / "remote", REMOTE_DIR)
        .add_local_dir(REPO / "benchmark" / "per-latency", f"{BENCH_DIR}/per-latency",
                       ignore=["results", "data", "graphs", "**/__pycache__"])
        .add_local_dir(REPO / "benchmark" / "live", f"{BENCH_DIR}/live", ignore=["**/__pycache__", "results"])
    )
    if reflopd_binary is not None:
        image = image.add_local_file(reflopd_binary, OVERRIDE)
    return image
