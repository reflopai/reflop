# SPDX-License-Identifier: Apache-2.0
"""remote/pytest_split.py runs every test once, whatever part its file is in."""

from __future__ import annotations

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("remote") / "pytest_split.py"


def run(cwd: Path, *paths: str, parts: int = 2) -> tuple[int, list[str], str]:
    p = subprocess.run([sys.executable, str(SCRIPT), "--out", str(cwd / "out"), "--parts", str(parts), *paths], cwd=cwd,
                       capture_output=True, text=True, timeout=120)
    names = [c.get("name") for c in ET.parse(cwd / "out.xml").getroot().iter("testcase") if c.get("classname")]
    return p.returncode, sorted(names), (cwd / "out.txt").read_text() + p.stdout


@pytest.fixture
def tree(tmp_path):
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
    for f, body in {"a/test_one.py": "def test_1(): pass\ndef test_2(): pass\n",
                    "a/test_two.py": "import pytest\n@pytest.mark.skip\ndef test_3(): pass\n",
                    "b/test_clock.py": "import time\ndef test_4(): time.monotonic()\n",
                    "b/test_module_skip.py": "import pytest\npytest.importorskip('no_such_module')\n"}.items():
        (tmp_path / f).write_text(body)
    return tmp_path


def test_every_test_runs_once(tree):
    code, names, text = run(tree, "a", "b")
    assert (code, names) == (0, ["test_1", "test_2", "test_3", "test_4"]), text
    assert "4 cases ran, 4 collected" in text
    assert (tree / "out-alone.xml").exists()  # test_clock.py


@pytest.mark.parametrize("path", ["a/test_one.py", "b/test_clock.py"])
def test_a_failure_in_any_part_fails_the_run(tree, path):
    (tree / path).write_text((tree / path).read_text() + "def test_bad(): assert False\n")
    code, names, text = run(tree, "a", "b")
    assert code == 1 and "test_bad" in names, text


def test_a_file_that_does_not_import_fails_the_run(tree):
    (tree / "a/test_broken.py").write_text("import no_such_module\n")
    code, _, text = run(tree, "a", "b")
    assert code not in (0, 5), text


def test_a_path_that_does_not_exist_fails_the_run(tree):
    code, names, text = run(tree, "a", "no_such_dir")
    assert code not in (0, 5), text
    code, names, text = run(tree, "no_such_dir")
    assert code not in (0, 5) and not names, text
