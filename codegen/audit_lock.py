#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""List the known advisories of the pinned runtime (GH#368).

    python3 codegen/audit_lock.py      # exits 1 if a pin has one

Asks osv.dev about every package and version in lock.json. An advisory is a
reason to look, not proof of a problem: many are in code the worker never
runs. `codegen/lock_runtime.py --only <package>` moves one pin.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

LOCK = Path(__file__).resolve().parent.parent / "server/reflopd/internal/runtime/lock.json"
OSV = "https://api.osv.dev/v1/querybatch"


def pins(lock: dict) -> list[tuple[str, str]]:
    """Every (package, version), without the +cu132 of a PyTorch build: advisories name the plain version."""
    return sorted({(w["name"], w["version"].split("+")[0])
                   for v in lock["variants"].values() for wheels in v["wheels"].values() for w in wheels})


def main() -> int:
    wanted = pins(json.loads(LOCK.read_text()))
    found = []
    todo = [(n, v, {}) for n, v in wanted]
    for _ in range(50):
        body = {"queries": [{"version": v, "package": {"name": n, "ecosystem": "PyPI"}, **page} for n, v, page in todo]}
        req = urllib.request.Request(OSV, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            results = json.load(r)["results"]
        if len(results) != len(todo):
            sys.exit(f"audit_lock: asked {len(todo)} questions, got {len(results)} answers")
        found += [(n, v, x["id"]) for (n, v, _page), res in zip(todo, results) for x in res.get("vulns", [])]
        # An answer can come in pages, and a slow one as a page with nothing on it.
        todo = [(n, v, {"page_token": res["next_page_token"]}) for (n, v, _page), res in zip(todo, results)
                if res.get("next_page_token")]
        if not todo:
            break
    else:
        sys.exit("audit_lock: osv.dev keeps sending pages; no complete answer")
    found.sort()
    for n, v, vid in found:
        print(f"{n} {v}: https://osv.dev/vulnerability/{vid}")
    print(f"{len(wanted)} pins, {len(found)} advisories")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
