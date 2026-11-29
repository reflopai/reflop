# SPDX-License-Identifier: Apache-2.0
"""#38 regression: PyTorch's autograd engine sizes its per-device queues at
the first backward of the process. Without another accelerator, a CPU
backward before the reflop device was registered left no queue for it, and
every later reflop backward failed an internal assert in engine.cpp.
`import reflop` now registers the device when no other accelerator has one
(device.register_early). With CUDA, importing must not register: reflop
would become PyTorch's accelerator and break local CUDA backward (GH#55).

Each case runs in a fresh interpreter: the engine starts once per process."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

CPU_BACKWARD = """
x = torch.ones(3, requires_grad=True)
torch.autograd.grad((x * 2).sum(), x)
"""

REFLOP_BACKWARD = """
d = reflop.device(index=61, local="cpu")
w = torch.ones(3, device=d, requires_grad=True)
(w * 3).sum().backward()
print("grad", w.grad.cpu().tolist())
"""


def _run(code: str, cuda_visible: str | None = "") -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "client/python"), str(ROOT / "server/worker")]),
           "REFLOP_NO_KEYCHAIN": "1"}
    if cuda_visible is None:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        env["CUDA_VISIBLE_DEVICES"] = cuda_visible
    return subprocess.run([sys.executable, "-W", "ignore", "-c", textwrap.dedent(code)], env=env,
                          capture_output=True, text=True, timeout=300)


def _cpu_only() -> bool:
    import torch

    return torch.backends.mps.is_available() is False


pytestmark = pytest.mark.skipif(not _cpu_only(), reason="MPS is always visible: no client without an accelerator")


def test_cpu_backward_between_import_and_device():
    r = _run("import torch, reflop\n" + CPU_BACKWARD + REFLOP_BACKWARD)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "grad [3.0, 3.0, 3.0]" in r.stdout


def test_import_registers_without_another_accelerator():
    r = _run("import torch, reflop\nprint('acc', torch.accelerator.current_accelerator())\n"
             "print('device is the function', callable(reflop.device))")
    assert r.returncode == 0, r.stderr[-3000:]
    assert "acc reflop" in r.stdout and "device is the function True" in r.stdout


def test_backward_before_import_says_so():
    # Nothing can resize the engine's queues once it started; the error
    # says what happened instead of PyTorch's internal assert.
    code = "import torch\n" + CPU_BACKWARD + "import reflop\n" + """
try:
""" + textwrap.indent(REFLOP_BACKWARD, "    ") + """
except reflop.ReflopError as e:
    print("reflop error:", e)
"""
    r = _run(code)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "reflop error:" in r.stdout and "Import reflop before the first backward" in r.stdout
    assert "INTERNAL ASSERT" not in r.stdout


def test_another_privateuse1_backend_still_imports():
    # Another backend in PrivateUse1: import works; reflop.device() refuses.
    r = _run("""
import torch
torch.utils.rename_privateuse1_backend("other")
import reflop
try:
    reflop.device(index=62, local="cpu")
except RuntimeError as e:
    print("refused:", e)
""")
    assert r.returncode == 0, r.stderr[-3000:]
    assert "refused:" in r.stdout and "'other' backend" in r.stdout


def test_import_with_cuda_leaves_local_cuda_backward_alone():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    r = _run("""
import torch, reflop
print("acc", torch.accelerator.current_accelerator())
x = torch.ones(3, device="cuda", requires_grad=True)
(x * 2).sum().backward()
torch.cuda.synchronize()
print("local cuda grad", x.grad.cpu().tolist())
""", cuda_visible=None)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "acc cuda" in r.stdout and "local cuda grad [2.0, 2.0, 2.0]" in r.stdout
