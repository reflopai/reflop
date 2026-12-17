# SPDX-License-Identifier: Apache-2.0
"""a16 every PyTorch call of the `reflop run` compatibility review (GH#316, GH#330), from live/torch_calls.py, under
`reflop run`: a supported call passes its program (its result checked against native PyTorch), a limited one fails the
documented way (xfail; one that works is a failure, XPASS), a call that needs an Owner allowance is skipped when the
Owner has not given it. Needs a CUDA Owner. Per-category counts are its metrics."""

from __future__ import annotations

import json
import os
import signal
import subprocess
from collections import Counter

from live.harness import E2E, PY, REFLOP_EXE, ROOT, Expected, Skip, Suite, env_for, json_lines, tail
from live.torch_calls import CALLS, classify

HELPER = str(E2E / "helpers" / "torch_calls.py")
RESTART = 75  # the helper's exit status when the rest of the rows need a new process


def native_absent() -> list[int]:
    """The rows whose API this PyTorch lacks, asked of PyTorch without the shim."""
    p = subprocess.run([PY, HELPER, "--list-absent"], capture_output=True, text=True, env=env_for(), cwd=ROOT,
                       stdin=subprocess.DEVNULL, timeout=300, check=True)
    return json.loads([line for line in p.stdout.splitlines() if line.startswith("[")][-1])


def run_rows(indices: list[int], absent: list[int]) -> tuple[dict[int, dict], list[str]]:
    """Run the rows in as few processes as it takes: a row that ends its
    process (a crash) is recorded, and the rest run in a new one. Also
    returns how processes ended abnormally after their last row (a crash or
    hang in cleanup), which fails the category too."""
    results: dict[int, dict] = {}
    problems: list[str] = []
    todo = list(indices)
    flag = "--absent=" + ",".join(map(str, absent))
    while todo:
        # Its own process group: on a timeout the program `reflop run`
        # started goes too, with its session.
        p = subprocess.Popen([REFLOP_EXE, "run", PY, "-u", HELPER, flag, *map(str, todo)], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=env_for(), cwd=ROOT, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        try:
            out, err = p.communicate(timeout=120 + 70 * len(todo))
            code = p.returncode
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            out, err = p.communicate()
            code = "timeout"
        for d in json_lines(out):
            results[d["index"]] = d
        rest = [i for i in todo if i not in results]
        if not rest and code not in (0, RESTART):
            problems.append(f"the process ended ({code}) after its last row: {tail(err, 800)}")
        if rest and code != RESTART:
            results[rest[0]] = {"outcome": "raised", "error": "crash",
                                "message": f"the process ended ({code}) during this row: {tail(err, 800)}"}
            rest = rest[1:]
        todo = rest
    return results, problems


def main():
    s = Suite("a16_torch_calls", "every torch call of the reflop run review: pass, or the documented error")
    counts: dict[int, Counter] = {}
    absent = native_absent()
    for category in sorted({c.category for c in CALLS}):
        rows = [i for i, c in enumerate(CALLS) if c.category == category]
        results, problems = run_rows(rows, absent)
        n = counts.setdefault(category, Counter())
        for i in rows:
            row = CALLS[i]
            d = results[i]
            status, detail = classify(row, d["outcome"], d.get("error", ""), d.get("message", ""))
            n[status] += 1

            def case(status=status, detail=detail, d=d):
                if status == "xfail":
                    raise Expected(detail)
                if status == "skip":
                    raise Skip(detail)
                if status == "fail":
                    raise AssertionError(detail + ("\n" + d["traceback"] if d.get("traceback") else ""))
                return detail or "native result"

            s.case(f"c{category}/{row.call}", case)
        if problems:
            def ended(problems=problems):
                raise AssertionError("\n".join(problems))

            s.case(f"c{category}/process", ended)
        s.metric("calls", category=category, **{k: n[k] for k in ("pass", "xfail", "skip", "fail")})
    s.finish()


if __name__ == "__main__":
    main()
