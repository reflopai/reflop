# SPDX-License-Identifier: Apache-2.0
"""The README says how many operators a Guest can use. It said 596 when the
opset had 598: the number is counted here, from the worker's own table."""

from __future__ import annotations

import re
from pathlib import Path

from reflop_worker.ops_generated import FLAG_BANNED, OPS

README = (Path(__file__).resolve().parents[3] / "README.md").read_text()


def test_readme_counts_the_operators():
    names = [spec.name for spec in OPS.values() if not spec.flags & FLAG_BANNED]
    native = sum(n.startswith("reflop.") for n in names)
    said = re.search(r"(\d+) operators \((\d+) PyTorch overloads, (\d+) reFLOP-native\)", README)
    assert said and [int(x) for x in said.groups()] == [len(names), len(names) - native, native]
    assert re.findall(r"wall of (\d+) operators", README) == [str(len(names))]
