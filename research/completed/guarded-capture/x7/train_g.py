# SPDX-License-Identifier: Apache-2.0
"""Run benchmark/llm-lora/train.py with `reflop.capture` replaced by the spike's gcapture, unmodified otherwise.

    python research/completed/guarded-capture/x7/train_g.py --backend reflop --mode capture --packed-check ...

Prints one more JSON line at exit: {"kind": "gcapture", ...} with what gcapture did.
"""

from __future__ import annotations

import atexit
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "..", "..", "..", "..", "benchmark", "llm-lora", "train.py")

sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.abspath(TRAIN)))

import gcapture  # noqa: E402
import reflop  # noqa: E402

made = []


def _gcapture(fn=None, **_kw):
    g = gcapture.gcapture(fn)
    made.append(g)
    return g


@atexit.register
def _report() -> None:
    for g in made:
        print(json.dumps({"kind": "gcapture", "counts": dict(g.counts), "guard_checks": g.guard_checks,
                          "guard_failures": g.guard_failures, "plans": len(g.plans)}), flush=True)


reflop.capture = _gcapture
sys.argv = [TRAIN, *sys.argv[1:]]
runpy.run_path(TRAIN, run_name="__main__")
