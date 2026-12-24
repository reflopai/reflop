# SPDX-License-Identifier: Apache-2.0
"""Cost bounds and the spending ledger for the Modal compatibility pipeline.

Modal has no enforceable account-wide spending cap and its billing counter lags
by minutes to hours, so the pipeline never relies on it. Before every paid
resource it reserves the worst case: every resource at its rate for the whole
hard timeout of the Sandbox, times a safety factor. A stage that does not fit
in what is left of the ceiling is not launched. After the stage, the reservation
is replaced by the observed wall time (still at the worst-case rate), which is
an upper bound of what Modal bills for it.

The ledger is a JSON file outside git (default: tests/modal/.ledger.json) that
keeps every reservation and settlement across runs, so a second invocation
knows what the first one spent.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

# USD per hour, from `modal billing rates` on 2026-12-11. Sandboxes pay the
# sandbox CPU and memory rates (3x the Function rates).
GPU_RATES = {
    "T4": 0.54,
    "L4": 0.74,
    "A10": 0.99,
    "L40S": 1.99,
    "A100-40GB": 2.19,
    "A100-80GB": 2.69,
    "RTX-PRO-6000": 3.39,
    "H100": 4.29,
    "H200": 4.99,
    "B200": 7.49,
    "B300": 8.99,
}
SANDBOX_CPU_PER_CORE_HOUR = 0.1419
SANDBOX_MEM_PER_GIB_HOUR = 0.024
FUNCTION_CPU_PER_CORE_HOUR = 0.0473      # image builds run as Functions
FUNCTION_MEM_PER_GIB_HOUR = 0.008
EGRESS_PER_GIB = 0.04
# Slack on top of every reservation: Modal bills from container start, may
# bill a few seconds past terminate, and rounds memory up.
SAFETY = 1.25

DEFAULT_CEILING = 30.0                   # the $30 hard usage cap; SAFETY and the rebase margin cover billing lag
LEDGER = Path(os.environ.get("REFLOP_MODAL_LEDGER") or Path(__file__).with_name(".ledger.json"))


@dataclass(frozen=True)
class Resources:
    gpu: str | None
    cpu: float
    mem_gib: float
    egress_gib: float = 0.5

    def hourly(self) -> float:
        g = 0.0
        if self.gpu:                     # "H100" or Modal's "H100:2" (two cards)
            name, _, n = self.gpu.partition(":")
            g = GPU_RATES[name] * int(n or 1)
        return g + self.cpu * SANDBOX_CPU_PER_CORE_HOUR + self.mem_gib * SANDBOX_MEM_PER_GIB_HOUR

    def worst_case(self, seconds: float) -> float:
        """Upper bound for running these resources `seconds` long, egress included."""
        return round(SAFETY * (self.hourly() * seconds / 3600 + self.egress_gib * EGRESS_PER_GIB), 4)

    def seconds_for(self, amount: float) -> int:
        """The longest run whose worst case is at most `amount`."""
        left = (amount - 0.001) / SAFETY - self.egress_gib * EGRESS_PER_GIB  # worst_case rounds
        return max(0, int(left / self.hourly() * 3600))


def image_build_bound(minutes: float = 30, cpu: float = 4, mem_gib: float = 16) -> float:
    """Worst case for building the image once (Modal bills builds as Function time)."""
    hourly = cpu * FUNCTION_CPU_PER_CORE_HOUR + mem_gib * FUNCTION_MEM_PER_GIB_HOUR
    return round(SAFETY * hourly * minutes / 60, 4)


class BudgetExceeded(RuntimeError):
    pass


class Ledger:
    """Append-only record of reservations and settlements, persisted after every change."""

    def __init__(self, path: Path = LEDGER, ceiling: float = DEFAULT_CEILING):
        self.path = path
        self.ceiling = ceiling
        self.entries: list[dict] = []
        if path.exists():
            self.entries = json.loads(path.read_text())["entries"]

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"ceiling": self.ceiling, "entries": self.entries}, indent=2))
        tmp.replace(self.path)

    def committed(self) -> float:
        """Settled amounts plus open reservations: the most that may have been spent. A rebase entry
        replaces everything before it with a billed figure."""
        total = 0.0
        for e in self.entries:
            if e.get("rebase") is not None:
                total = e["rebase"]
            else:
                total += e["settled"] if e["settled"] is not None else e["reserved"]
        return round(total, 4)

    def rebase(self, billed: float, margin: float, note: str = "") -> None:
        """Replace the upper bounds so far with Modal's billed total plus a margin for billing lag.
        Refused while a reservation is open: that run's cost is not in the bill yet."""
        if any(e.get("rebase") is None and e["settled"] is None for e in self.entries):
            raise BudgetExceeded("a reservation is still open; settle it before rebasing")
        self.entries.append({"label": "rebase", "rebase": round(billed + margin, 4), "reserved": 0, "settled": 0,
                             "started": time.time(), "ended": time.time(),
                             "detail": {"billed": billed, "margin": margin, "upper_bound_before": self.committed(),
                                        "note": note}})
        self._save()

    def remaining(self) -> float:
        return round(self.ceiling - self.committed(), 4)

    def reserve(self, label: str, amount: float, detail: dict | None = None) -> int:
        if amount > self.remaining():
            raise BudgetExceeded(
                f"{label}: worst case ${amount:.2f} does not fit; ${self.remaining():.2f} left of the "
                f"${self.ceiling:.2f} ceiling (committed ${self.committed():.2f})")
        self.entries.append({"label": label, "reserved": round(amount, 4), "settled": None,
                             "started": time.time(), "ended": None, "detail": detail or {}})
        self._save()
        return len(self.entries) - 1

    def settle(self, idx: int, amount: float, **detail) -> None:
        e = self.entries[idx]
        # Never settle below zero or above the reservation: the reservation was the bound.
        e["settled"] = round(max(0.0, min(amount, e["reserved"])), 4)
        e["ended"] = time.time()
        e["detail"].update(detail)
        self._save()

    def summary(self) -> dict:
        return {"ceiling": self.ceiling, "committed_upper_bound": self.committed(),
                "remaining": self.remaining(), "entries": self.entries}
