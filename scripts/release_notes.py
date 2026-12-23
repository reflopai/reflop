#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A version's section of CHANGELOG.md, as the text of its GitHub release.

    scripts/release_notes.py 0.9.6 > notes.md
    gh release view v0.9.6 --json body --jq .body | scripts/release_notes.py 0.9.6 --check

GitHub shows every line break of a release text, so the wrapped lines of a
paragraph or a list item are joined. --check reads a release's text from
stdin and fails unless it holds the section (release.yml runs both)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

CHANGELOG = Path(__file__).resolve().parents[1] / "CHANGELOG.md"
STARTS = re.compile(r"\s*([-*+] |\d+[.)] |#|\||>|```)")


def section(changelog: str, version: str) -> str:
    """The section's text without its heading, or an empty string."""
    m = re.search(rf"^## {re.escape(version)}(?: [^\n]*)?\n(.*?)(?=^## |\Z)", changelog, re.M | re.S)
    return unwrap(m.group(1)).strip() if m else ""


def unwrap(text: str) -> str:
    out: list[str] = []
    fenced = joins = False  # joins: the last line is text that may go on
    for line in text.splitlines():
        fence = line.lstrip().startswith("```")
        if joins and not fenced and line.strip() and not STARTS.match(line):
            out[-1] = out[-1].rstrip() + " " + line.strip()
            continue
        out.append(line)
        if fence:
            fenced = not fenced
        joins = bool(line.strip()) and not fence and not fenced and not line.lstrip().startswith(("#", "|"))
    return "\n".join(out)


def main(argv: list[str]) -> int:
    if not argv or argv[1:] not in ([], ["--check"]):
        print(__doc__, file=sys.stderr)
        return 2
    notes = section(CHANGELOG.read_text(), argv[0])
    if not notes:
        print(f"CHANGELOG.md has no section for {argv[0]}", file=sys.stderr)
        return 1
    if argv[1:]:
        if notes not in sys.stdin.read().replace("\r\n", "\n"):
            print(f"the release's text does not hold CHANGELOG.md's section for {argv[0]}", file=sys.stderr)
            return 1
        return 0
    print(notes)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
