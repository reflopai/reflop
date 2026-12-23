# SPDX-License-Identifier: Apache-2.0
"""scripts/release_notes.py: the release page shows CHANGELOG.md's section
for the version (GH#403)."""
import pathlib
import re
import subprocess
import sys

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "release_notes.py"
sys.path.insert(0, str(SCRIPT.parent))

from release_notes import CHANGELOG, section, unwrap  # noqa: E402

TEXT = """# Changelog

## 1.2.10 (2026-01-02)

ten

## 1.2.1 (2026-01-01)

A paragraph that
goes on.

### Fixed

- An item that
  goes on ([#1](u)).
- Another:
  - nested, which
    goes on.

```sh
one
two
```

| a | b |
|---|---|
| 1 | 2 |

## 1.2.0
"""


def test_a_section_is_the_versions_own_with_its_lines_joined():
    assert section(TEXT, "1.2.1") == """A paragraph that goes on.

### Fixed

- An item that goes on ([#1](u)).
- Another:
  - nested, which goes on.

```sh
one
two
```

| a | b |
|---|---|
| 1 | 2 |"""
    assert section(TEXT, "1.2.10") == "ten"
    assert section(TEXT, "1.2") == section(TEXT, "1.2.0") == section(TEXT, "1x2.1") == ""


def test_no_word_of_the_changelog_is_lost():
    text = CHANGELOG.read_text()
    assert unwrap(text).split() == text.split()
    for v in re.findall(r"^## (\d\S+)", text, re.M):
        assert section(text, v), v


@pytest.mark.parametrize("body, ok", [("{notes}\n\n## Install\n", True), ("## Install\n", False), ("", False)])
def test_the_check_fails_without_the_section(body, ok):
    v = re.search(r"^## (\d\S+)", CHANGELOG.read_text(), re.M).group(1)
    notes = subprocess.run([sys.executable, str(SCRIPT), v], capture_output=True, text=True, check=True).stdout
    body = body.format(notes=notes).replace("\n", "\r\n")  # as GitHub may return it
    p = subprocess.run([sys.executable, str(SCRIPT), v, "--check"], input=body.encode(), capture_output=True)
    assert (p.returncode == 0) is ok, p.stderr


def test_a_version_without_a_section_fails():
    assert subprocess.run([sys.executable, str(SCRIPT), "99.0.0"], capture_output=True).returncode == 1


def test_the_release_uses_and_checks_the_notes():
    # With changelog.disable GoReleaser ignores --release-notes and says nothing.
    assert "changelog" not in yaml.safe_load((ROOT / ".goreleaser.yaml").read_text())
    steps = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())["jobs"]["release"]["steps"]
    runs = "\n".join(s.get("run", "") for s in steps)
    assert 'scripts/release_notes.py "${GITHUB_REF_NAME#v}" > "$RUNNER_TEMP/notes.md"' in runs
    assert 'scripts/release_notes.py "${TAG#v}" --check' in runs
    assert any("--release-notes=${{ runner.temp }}/notes.md" in s.get("with", {}).get("args", "") for s in steps)
