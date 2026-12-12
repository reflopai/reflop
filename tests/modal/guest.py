# SPDX-License-Identifier: Apache-2.0
"""A throwaway Guest on this workstation: a uv venv with reflop from PyPI (or --source's wheel).

Everything lives in one temporary directory: the venv, the client home
(REFLOP_CLIENT_HOME, with REFLOP_NO_KEYCHAIN=1 so the private key is a file
there and never reaches the desktop keyring), and the v<version> (or --source)
source tree for the live suite. `remove()` deletes it all, keys included.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from image import REPO, TRANSFORMERS


class GuestEnv:
    def __init__(self, version: str, root: Path | None = None, keep: bool = False,
                 wheel: Path | None = None, commit: str | None = None):
        self.version = version
        self.wheel, self.commit = wheel, commit
        self.keep = keep
        self.root = root or Path(tempfile.mkdtemp(prefix="reflop-modal-guest-"))
        self.venv = self.root / "venv"
        self.home = self.root / "client-home"
        self.src = self.root / f"src-v{version}"
        self.py = self.venv / "bin" / "python"

    def env(self, **extra) -> dict:
        e = {k: v for k, v in os.environ.items() if not k.startswith(("REFLOP_", "E2E_", "VIRTUAL_ENV"))}
        e.update(REFLOP_CLIENT_HOME=str(self.home), REFLOP_NO_KEYCHAIN="1", PYTHONNOUSERSITE="1")
        e.update({k: str(v) for k, v in extra.items()})
        return e

    def create(self, extras: tuple[str, ...] = (TRANSFORMERS, "psutil", "torchvision")) -> str:
        self.home.mkdir(parents=True, exist_ok=True)
        os.chmod(self.home, 0o700)
        subprocess.run(["uv", "venv", "-q", "--python", "3.12", str(self.venv)], check=True)
        subprocess.run(
            ["uv", "pip", "install", "-q", "--python", str(self.py),
             "--index-url", "https://download.pytorch.org/whl/cpu", "--extra-index-url", "https://pypi.org/simple",
             "--index-strategy", "unsafe-best-match", str(self.wheel) if self.wheel else f"reflop=={self.version}", "torch", "numpy", *extras],
            check=True)
        out = subprocess.run([str(self.py), "-c", "import reflop, torch; print(reflop.__version__, reflop.__file__, "
                              "torch.__version__)"], check=True, capture_output=True, text=True,
                             env=self.env()).stdout.strip()
        if not out.startswith(self.version + " ") or str(self.venv) not in out:
            raise RuntimeError(f"wrong client in the temporary venv: {out}")
        # The tag's (or --source's) live suite, for the stages that reuse it (it is not part of the wheel).
        self.src.mkdir(exist_ok=True)
        archive = subprocess.run(["git", "-C", str(REPO), "archive", self.commit or f"v{self.version}", "--", "benchmark/live",
                                  "benchmark/requirements.txt", "benchmark/run_full.sh"], check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(self.src)], input=archive, check=True)
        return out

    def reflop(self, *args: str, timeout: float = 300, **env) -> dict:
        return self.run([str(self.venv / "bin" / "reflop"), *args], timeout=timeout, **env)

    def run(self, cmd: list[str], timeout: float = 300, cwd: str | None = None, **env) -> dict:
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=self.env(**env), cwd=cwd)
            return {"cmd": cmd[1:], "rc": p.returncode, "out": p.stdout, "err": p.stderr}
        except subprocess.TimeoutExpired as e:
            return {"cmd": cmd[1:], "rc": None, "out": (e.stdout or b"").decode(errors="replace")
                    if isinstance(e.stdout, bytes) else (e.stdout or ""), "err": "timeout"}

    def remove(self) -> None:
        if not self.keep:
            shutil.rmtree(self.root, ignore_errors=True)
