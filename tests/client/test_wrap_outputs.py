# SPDX-License-Identifier: Apache-2.0
"""reflop.tensor._wrap_outputs: one pass that drops a stray conj or neg bit from every output's meta (GH#267) and
wraps the outputs in order, for one output and for a tree of them."""

from __future__ import annotations

import torch
from reflop import tensor


def _fake(monkeypatch):
    monkeypatch.setattr(tensor, "Storage", lambda sess, m, v: v)
    monkeypatch.setattr(tensor, "RemoteTensor", lambda m, storage: (m, storage))


def _bits(m):
    return m.is_conj(), m.is_neg()


def test_a_single_output_loses_its_conj_bit(monkeypatch):
    _fake(monkeypatch)
    m = torch.empty(2, 3, dtype=torch.complex64, device="meta").conj()
    assert m.is_conj()
    meta, value = tensor._wrap_outputs(None, m, ["v0"])
    assert _bits(meta) == (False, False) and meta.shape == m.shape and meta.stride() == m.stride()
    assert value == "v0"


def test_a_tree_of_outputs_is_wrapped_in_order_without_bits(monkeypatch):
    _fake(monkeypatch)
    base = torch.empty(4, dtype=torch.complex64, device="meta")
    plain = torch.empty(3, device="meta")
    out = tensor._wrap_outputs(None, (base.conj(), [plain, torch._neg_view(base)], 7, {"k": plain}),
                               ["v0", "v1", "v2", "v3"])
    (m0, v0), [(m1, v1), (m2, v2)], seven, d = out
    assert [v0, v1, v2, d["k"][1]] == ["v0", "v1", "v2", "v3"]
    assert seven == 7
    assert _bits(m0) == _bits(m1) == _bits(m2) == (False, False)
    assert m1 is plain  # an output without a bit is kept as is
