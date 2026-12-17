# SPDX-License-Identifier: Apache-2.0
"""Offline checks of benchmark/live/torch_calls.py, the manifest of every
call of the `reflop run` compatibility review that the live suite runs
(a16_torch_calls, GH#330): its limited calls are exactly the ones
docs/TORCH_COMPATIBILITY.md lists, every row has a program, and a limited
call that starts working fails the run."""

from __future__ import annotations

import importlib.util
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "TORCH_COMPATIBILITY.md"


def _load():
    spec = importlib.util.spec_from_file_location("torch_calls", ROOT / "benchmark" / "live" / "torch_calls.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["torch_calls"] = mod  # dataclasses look their module up
    spec.loader.exec_module(mod)
    return mod


T = _load()


def _documented() -> list[str]:
    return re.findall(r"^\| `(.+)` \|$", DOC.read_text(), re.M)


def test_the_limited_calls_are_the_documented_ones():
    doc = _documented()
    xfail = [c.call for c in T.CALLS if c.expect == "xfail"]
    assert sorted(xfail) == sorted(doc), (set(xfail) ^ set(doc))
    # The count the reference states, and its scope table.
    text = DOC.read_text()
    assert f"covers the {len(doc)} entries" in text
    table = [int(n) for n in re.findall(r"^\| [A-Z][^|]+ \| (\d+) \|$", text, re.M)]
    assert sum(table) == len(doc), table


def test_every_call_of_the_review_has_one_row():
    # The review (GH#316): 499 calls in five categories.
    calls = [c.call for c in T.CALLS]
    assert len(calls) == len(set(calls)) == 499
    assert Counter(c.category for c in T.CALLS) == {1: 40, 2: 123, 3: 132, 4: 122, 5: 82}
    assert {c.expect for c in T.CALLS} == {"pass", "xfail"}
    assert {c.allow for c in T.CALLS} <= {"", "gpu-info", "sleep", "tuning"}
    for c in T.CALLS:
        compile(c.program, c.call, "exec")
        assert c.program.strip() and c.group
    compile(T.PRELUDE, "prelude", "exec")


def test_category_1_is_all_supported():
    # Category 1 needed no tradeoff.
    assert not [c for c in T.CALLS if c.category == 1 and c.expect == "xfail"]


@pytest.mark.parametrize("outcome,error,message,want", [
    ("ok", "", "", "fail"),  # XPASS
    ("raised", "reflop", "torch.cuda.cudart is unsupported under reflop run.", "xfail"),
    ("raised", "reflop", "something else is unsupported", "fail"),  # does not name the API
    ("absent", "", "torch.cuda.cudart is not in PyTorch 2.10", "skip"),
    ("raised", "RuntimeError", "torch.cuda.cudart: CUDA driver missing", "fail"),  # a native error
    ("timeout", "", "the row ran past 60 s", "fail"),
])
def test_a_limited_call_must_fail_the_documented_way(outcome, error, message, want):
    row = T.Call("torch.cuda.cudart", 5, "g", "torch.cuda.cudart()", expect="xfail")
    assert T.classify(row, outcome, error, message)[0] == want


def test_a_supported_call_passes_or_is_skipped_only_for_its_allowance():
    row = T.Call("torch.cuda._sleep", 3, "g", "torch.cuda._sleep(1)", allow="sleep")
    assert T.classify(row, "ok", "", "")[0] == "pass"
    refused = "torch.cuda._sleep needs the Owner's sleep allowance for you: `reflopd allow alice sleep`"
    assert T.classify(row, "raised", "reflop", refused)[0] == "skip"
    assert T.classify(row, "raised", "reflop", "another error")[0] == "fail"
    plain = T.Call("torch.cuda.current_device", 1, "g", "torch.cuda.current_device()")
    assert T.classify(plain, "raised", "reflop", refused)[0] == "fail"


def test_another_exception_class_when_the_row_names_it():
    row = next(c for c in T.CALLS if c.call == "torch._C.cuda_init()")
    assert T.classify(row, "raised", "AttributeError", "module 'torch._C' has no attribute 'cuda_init'")[0] == "xfail"
    assert T.classify(row, "raised", "reflop", "torch._C.cuda_init")[0] == "fail"


def test_a_shared_error_text_still_has_to_name_the_api():
    """The #327 rows: the link alone does not do; the API must be named."""
    row = next(c for c in T.CALLS if c.call == "torch.sparse_coo_tensor")
    other = "torch.quantize_per_tensor is unsupported (https://github.com/reflopai/reflop/issues/327)"
    assert T.classify(row, "raised", "reflop", other)[0] == "fail"
    own = "torch.sparse_coo_tensor is unsupported (https://github.com/reflopai/reflop/issues/327)"
    assert T.classify(row, "raised", "reflop", own)[0] == "xfail"
