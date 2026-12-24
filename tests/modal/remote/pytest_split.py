# SPDX-License-Identifier: Apache-2.0
"""Runs the given pytest paths in the container as parallel processes, to spend fewer GPU minutes.

Test files that look at GPU memory or at a clock run afterwards, one at a time, since what the others allocate
would change their results. The parts together run what one pytest over the same paths collects: the counts are
compared, and a difference fails the stage.

  python pytest_split.py --out /tmp/pytest --parts 3 tests/client tests/security/corpus

Writes <out>.txt (every part's output) and <out>.xml (their JUnit reports in one file). Exits with pytest's
code: 0, or the first part's that is not 0.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ALONE = re.compile(r"mem_get_info|memory_reserved|max_memory|memory_allocated|set_per_process_memory|OutOfMemory|"
                   r"out of memory|device_memory|perf_counter|time\.monotonic")
# Names those functions only to check that reFLOP refuses them. It takes minutes, so it is a part of its own.
OWN_PART = "tests/client/test_shim.py"
PYTEST = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]


def test_files(paths: list[str]) -> list[str]:
    """The test files under `paths`, in the order pytest runs them."""
    out: list[str] = []
    for p in map(Path, paths):
        out += [str(p)] if p.is_file() else sorted(str(f) for f in p.rglob("test_*.py"))
    return list(dict.fromkeys(out))


def split(files: list[str], n: int) -> tuple[list[list[str]], list[str]]:
    """(n parts of about the same size and OWN_PART, to run together; the files to run alone). A part keeps
    pytest's order."""
    size = {f: Path(f).stat().st_size for f in files}
    own = [f for f in files if f == OWN_PART]
    alone = [f for f in files if f not in own and ALONE.search(Path(f).read_text())]
    rest = [f for f in files if f not in set(alone + own)]
    parts: list[list[str]] = [[] for _ in range(n)]
    total, seen = sum(size[f] for f in rest) or 1, 0
    for f in rest:
        parts[min(n - 1, seen * n // total)].append(f)
        seen += size[f]
    return [p for p in [*parts, own] if p], alone


def collected(paths: list[str]) -> tuple[int, int]:
    """(the tests one pytest collects, its exit code)."""
    p = subprocess.run([*PYTEST, "--collect-only", *paths], capture_output=True, text=True)
    if p.returncode not in (0, 5):
        print(p.stdout[-2000:], p.stderr[-2000:])
    return sum("::" in line for line in p.stdout.splitlines()), p.returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", type=int, default=4)
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args()
    parts, alone = split(test_files(a.paths), a.parts)
    codes, reports, ran = [], [], []

    def start(name: str, files: list[str]):
        out = f"{a.out}-{name}"
        ran.append(out)
        with open(f"{out}.txt", "w") as log:
            return subprocess.Popen([*PYTEST, "-rs", f"--junitxml={out}.xml", *files], stdout=log,
                                    stderr=subprocess.STDOUT)

    running = [start(str(i), p) for i, p in enumerate(parts)]
    whole, code = collected(a.paths)
    codes.append(code)
    codes += [p.wait() for p in running]
    if alone:
        codes.append(start("alone", alone).wait())
    root, cases = ET.Element("testsuites"), 0
    with open(f"{a.out}.txt", "w") as txt:
        for out in ran:
            txt.write(f"##### {out}\n{Path(out + '.txt').read_text()}\n")
            if Path(out + ".xml").exists():
                reports.append(ET.parse(out + ".xml").getroot())
        for r in reports:
            root.extend(r.iter("testsuite"))
        cases = sum(1 for _ in root.iter("testcase"))
        # A module skipped as a whole is one JUnit case and collects nothing.
        cases -= sum(1 for c in root.iter("testcase") if not c.get("classname"))
        txt.write(f"##### {cases} cases ran, {whole} collected by one pytest\n")
    ET.ElementTree(root).write(f"{a.out}.xml")
    if cases != whole:
        print(f"the parts ran {cases} cases, one pytest collects {whole}")
        return 3
    return next((c for c in codes if c not in (0, 5)), 0)


if __name__ == "__main__":
    sys.exit(main())
