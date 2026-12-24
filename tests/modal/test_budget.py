# SPDX-License-Identifier: Apache-2.0
"""The Modal harness's budget: a run cut to fit (--fit-budget) fits."""

import importlib.util
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def budget():
    spec = importlib.util.spec_from_file_location("modal_budget", Path(__file__).with_name("budget.py"))
    m = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    yield m
    del sys.modules[spec.name]


@pytest.mark.parametrize("gpu", ["T4", "H100", "T4:2"])
def test_a_run_cut_to_the_budget_fits_it(budget, gpu):
    res = budget.Resources(gpu, 8, 32)
    for amount in (0.5, 3.0, 5.26):
        s = res.seconds_for(amount)
        assert amount - 0.02 < res.worst_case(s) <= amount
    assert res.seconds_for(0.01) == 0
