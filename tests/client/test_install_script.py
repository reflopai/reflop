# SPDX-License-Identifier: Apache-2.0
"""install.sh's help and its choice of where the client goes (BUGS #75).

Regressions: `curl … | sh -s -- -h` printed nothing (the help was read from
"$0", which is `sh` there), and REFLOP_PYTHON was ignored when uv was
installed and no venv was active, while inside a venv the message named
$VIRTUAL_ENV although the client went to REFLOP_PYTHON's environment.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "install.sh"
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX sh")


@posix_only
def test_help_works_when_piped_to_sh():
    r = subprocess.run(["sh", "-s", "--", "-h"], stdin=SCRIPT.open("rb"), capture_output=True, text=True,
                       timeout=30)
    assert r.returncode == 0
    assert "--server" in r.stdout and "REFLOP_PYTHON" in r.stdout


@pytest.fixture(scope="module")
def venv_python(tmp_path_factory):
    d = tmp_path_factory.mktemp("venv")
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(d)], check=True)
    return str(d / "bin" / "python")


def target(tmp_path, *, uv: bool, **env_extra) -> str:
    """client_target and $py from install.sh, with only python3 (and a fake
    uv) on PATH."""
    bindir = tmp_path / ("bin-uv" if uv else "bin")
    if not bindir.exists():
        bindir.mkdir()
        (bindir / "python3").symlink_to(shutil.which("python3") or sys.executable)
        if uv:
            (bindir / "uv").write_text("#!/bin/sh\nexit 0\n")
            (bindir / "uv").chmod(0o755)
    env = {"PATH": str(bindir), "HOME": str(tmp_path), "REFLOP_INSTALL_TEST": "1", **env_extra}
    r = subprocess.run(["/bin/sh", "-c", '. "$0"; pick_python; printf "%s %s\\n" "$(client_target)" "$py"',
                        str(SCRIPT)], env=env, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


@posix_only
def test_where_the_client_goes(tmp_path, venv_python):
    venv = str(Path(venv_python).parents[1])
    # Defaults: the active venv, else a uv tool, else a private venv.
    assert target(tmp_path, uv=True, VIRTUAL_ENV=venv) == f"venv {venv}/bin/python"
    assert target(tmp_path, uv=True) == "uv-tool python3"
    assert target(tmp_path, uv=False) == "private python3"
    # REFLOP_PYTHON wins over uv: a venv's Python gets the client in its venv,
    assert target(tmp_path, uv=True, REFLOP_PYTHON=venv_python) == f"venv {venv_python}"
    # and a Python that is not a venv's makes the private venv, never a uv tool.
    # (Not sys._base_executable: on Python 3.10 that is the outer venv's when a venv made this one.)
    base = f"{sys.base_prefix}/bin/python{sys.version_info[0]}.{sys.version_info[1]}"
    assert target(tmp_path, uv=True, REFLOP_PYTHON=base) == f"private {base}"


@posix_only
@pytest.mark.parametrize("version,want", [("0.9.0", "0.9.0"), ("0.9.0-rc1", "0.9.0rc1"), ("1.2.3-b10", "1.2.3b10")])
def test_wheel_names_use_the_pep440_version(tmp_path, version, want):
    # GH#280: the build names v0.9.0-rc1's wheel reflop-0.9.0rc1-…, and the
    # installer looked for reflop-0.9.0-rc1-… in checksums.txt.
    r = subprocess.run(["/bin/sh", "-c", '. "$0"; python_version "$1"', str(SCRIPT), version],
                       env={"PATH": "/usr/bin:/bin", "REFLOP_INSTALL_TEST": "1"}, capture_output=True, text=True,
                       timeout=30)
    assert r.returncode == 0 and r.stdout == want + "\n", r.stderr


@posix_only
@pytest.mark.parametrize("tag", ["v0.9.0-rc.1", "0.9.0-beta1", "v0.9.0+build", "v0.9"])
def test_refuses_tags_that_are_not_releases(tmp_path, tag):
    # Before anything is downloaded. No curl or wget on PATH, so a regression
    # fails here instead of asking GitHub.
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for tool in ("uname", "grep", "sed", "tr", "mktemp", "rm"):
        if shutil.which(tool):
            (bindir / tool).symlink_to(shutil.which(tool))
    r = subprocess.run(["/bin/sh", str(SCRIPT), "--version", tag], env={"PATH": str(bindir), "HOME": str(tmp_path)},
                       capture_output=True, text=True, timeout=30)
    assert r.returncode != 0 and "not a reflop release tag" in r.stderr, r.stderr
