# SPDX-License-Identifier: Apache-2.0
"""aten._int_mm on CUDA (GH#236): cuBLASLt has no int8 kernel for some
shapes, and which ones depends on the GPU. On T4, L4 and A100 it refuses
every self.size(0) that is not a multiple of 32 (H100 and the RTX 5070 take
some of them), so the precheck refuses those, and every shape it accepts
runs."""

from __future__ import annotations

import pytest
import torch
from reflop_worker import prechecks

RULE = prechecks.CHECKS["aten._int_mm.default"]


def _accepts(m, k, n, cuda):
    try:
        RULE({"self": torch.empty(m, k, dtype=torch.int8, device="meta"),
              "mat2": torch.empty(k, n, dtype=torch.int8, device="meta")}, cuda)
    except RuntimeError:
        return False
    return True


def test_rule():
    assert not _accepts(33, 32, 32, True)  # the parity case T4, L4, A100 and H100 refuse
    assert not _accepts(17, 8, 8, True)  # T4, L4 and A100 refuse it; H100 and the RTX 5070 run it
    assert _accepts(32, 32, 40, True) and _accepts(1024, 8, 8, True)
    assert _accepts(33, 32, 40, False)  # the CPU kernel takes any shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_every_accepted_shape_runs():
    ms = [17, 19, 24, 31, 32, 33, 40, 47, 64, 65, 96, 100, 128, 130, 257, 511, 512, 1000, 1024]
    ks = [8, 16, 24, 32, 40, 48, 64, 72, 128, 136, 256, 1000, 1024]
    ns = [8, 16, 24, 32, 40, 48, 56, 64, 72, 128, 136, 256, 1000, 1024]
    refused = []
    for m in ms:
        for k in ks:
            for n in ns:
                if not _accepts(m, k, n, True):
                    continue
                a = torch.ones(m, k, dtype=torch.int8, device="cuda")
                b = torch.ones(k, n, dtype=torch.int8, device="cuda")
                try:
                    out = torch._int_mm(a, b)
                except RuntimeError as e:
                    refused.append((m, k, n, str(e).splitlines()[0][:80]))
                    continue
                assert out.shape == (m, n) and bool((out == k).all()), (m, k, n)
    assert not refused, f"{len(refused)} accepted shapes cuBLASLt refuses (m, k, n): {refused[:40]}"
