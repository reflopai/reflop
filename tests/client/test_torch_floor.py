# SPDX-License-Identifier: Apache-2.0
"""GH#337 regression: the client declared PyTorch 2.6+, but `import reflop`
failed before 2.10 with an ImportError of a private PyTorch helper, which
did not say which PyTorch was needed. The floor is now `device.MIN_TORCH`,
the same in pyproject.toml and the docs, and an older PyTorch gets an error
that names it. CI's "oldest PyTorch" job runs the client tests on the floor
itself."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import reflop  # noqa: F401  (reflop.device is the function; the module is below)
import torch

device = sys.modules["reflop.device"]
ROOT = Path(__file__).resolve().parents[2]
NEED = ".".join(map(str, device.MIN_TORCH))


def test_pyproject_declares_the_floor():
    text = (ROOT / "client/python/pyproject.toml").read_text()
    pins = re.findall(r'"torch>=([0-9.]+)"', text)
    assert pins == [NEED], pins


@pytest.mark.parametrize(("path", "phrase"), [
    ("README.md", f"PyTorch ≥ {NEED}"),
    ("client/python/README.md", f"PyTorch {NEED}+"),
    ("docs/GUEST_GUIDE.md", f"PyTorch {NEED} or newer"),
    ("benchmark/requirements.txt", f"torch>={NEED}"),
])
def test_docs_name_the_floor(path, phrase):
    assert phrase in (ROOT / path).read_text()


def test_this_torch_has_what_the_floor_stands_for():
    # The helper register() imports; if a newer floor is ever needed for
    # something else, MIN_TORCH moves with it.
    from torch.utils import backend_registration

    assert device.torch_supported()
    assert hasattr(backend_registration, "_setup_privateuseone_for_python_backend")


@pytest.mark.parametrize(("version", "parsed"), [
    ("2.10.0", (2, 10)),
    ("2.15.0+cu132", (2, 15)),
    ("2.10.0a0+git1234abc", (2, 10)),
    ("2.9.1+cpu", (2, 9)),
    ("3.0.0.dev20270101", (3, 0)),
    ("2.11rc1", (2, 11)),
])
def test_torch_version_parsing(monkeypatch, version, parsed):
    monkeypatch.setattr(torch, "__version__", version)
    assert device.torch_version() == parsed
    assert device.torch_supported() == (parsed >= device.MIN_TORCH)


def _run(code: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "client/python"), str(ROOT / "server/worker")]),
           "REFLOP_NO_KEYCHAIN": "1", "CUDA_VISIBLE_DEVICES": ""}
    return subprocess.run([sys.executable, "-W", "ignore", "-c", textwrap.dedent(code)], env=env,
                          capture_output=True, text=True, timeout=300)


OLD_TORCH = """
import torch
torch.__version__ = "2.9.1+cpu"
"""


def test_older_torch_imports_and_device_names_the_floor():
    # `import reflop` must still work, so `reflop doctor` and `reflop update`
    # can run; registering is left to reflop.device(), which says why not.
    r = _run(OLD_TORCH + """
import reflop
print("backend", torch._C._get_privateuse1_backend_name())
try:
    reflop.device(local="cpu")
except reflop.ReflopError as e:
    print("reflop error:", e)
""")
    assert r.returncode == 0, r.stderr[-3000:]
    assert "backend privateuseone" in r.stdout
    assert f"reflop error: reflop needs PyTorch {NEED} or newer; this is torch 2.9.1+cpu" in r.stdout


def test_doctor_fails_on_older_torch(tmp_path):
    r = _run(OLD_TORCH + f"""
import os, sys
os.environ["HOME"] = {str(tmp_path)!r}
os.environ["REFLOP_CLIENT_HOME"] = {str(tmp_path / "client")!r}
from reflop.doctor import doctor
sys.exit(doctor())
""")
    assert r.returncode != 0
    assert f"FAIL torch 2.9.1+cpu (reflop needs ≥ {NEED};" in r.stdout
