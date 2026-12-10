# SPDX-License-Identifier: Apache-2.0
"""Where a step's reads fall: nodes per segment, and which segments write stored tensors.

A guarded replay can fail at a guard only if nothing before it changed a stored tensor in place (buffer donation,
ADR-120; releasing an overwritten handle at the start, ADR-123), so a guard's position decides how much of those
a guarded program has to give up. Prints, per workload, the nodes in each segment (split at the step's reads), the
handles each segment rebinds, and the share of the step's nodes before the last read.

    PYTHONPATH=server/worker benchmark/.venv/bin/python research/completed/guarded-capture/baseline/positions.py
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import reflop  # noqa: E402
import torch  # noqa: E402
from reflop import session as _session  # noqa: E402
from reflop.trace import GraphBuilder  # noqa: E402
from torch.utils._pytree import tree_map  # noqa: E402

NAMES = ["llm_nomask", "llm_nomask_lora", "llm_mask_full", "llm_pad_max", "llm_packed", "amp_foreach", "bool_mask"]


def main() -> None:
    from workloads import WORKLOADS

    torch.set_num_threads(4)
    dev = reflop.device(local="cpu")
    segs: list = []
    orig_build = GraphBuilder.build
    orig_ex = _session.Session._execute

    def build(gb):
        b = orig_build(gb)
        segs.append([len(b.graph.nodes), 0])
        return b

    def execute(sess, outputs, specs, owners, *a, **k):
        r = orig_ex(sess, outputs, specs, owners, *a, **k)
        from reflop._pb import compute_pb2 as cpb

        segs[-1][1] = sum(1 for s in specs if s.kind == cpb.OutputSpec.KIND_REBIND)
        return r

    GraphBuilder.build = build
    _session.Session._execute = execute
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else NAMES
    for name in only:
        step, data = WORKLOADS[name](dev, 6)
        for args in data:
            args = tree_map(lambda t: t.to(dev) if isinstance(t, torch.Tensor) else t, args)
            reflop.step_boundary()
            segs.clear()
            step(*args)
            reflop.step_boundary()
        total = sum(n for n, _ in segs)
        before = sum(n for n, _ in segs[:-1])
        print(f"{name:18s} segments (nodes, rebinds): {segs}  nodes before the last read: {before}/{total} "
              f"({100 * before / max(total, 1):.1f} %)  rebinds before it: {sum(r for _, r in segs[:-1])}")


if __name__ == "__main__":
    main()
