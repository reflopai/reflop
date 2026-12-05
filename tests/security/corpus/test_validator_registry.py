# SPDX-License-Identifier: Apache-2.0
"""An op's validator name must resolve, or the op runs unchecked (BUGS.md
#78); the validators exempt from the scalar-input recheck must not read a
scalar value (BUGS.md #80, ADR-095)."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import sys
import types
from pathlib import Path

import pytest
from reflop_worker import validators
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker.errors import ReflopError
from reflop_worker.ops_generated import OPS

ROOT = Path(__file__).resolve().parents[3]


def _gen():
    spec = importlib.util.spec_from_file_location("reflop_codegen_gen", ROOT / "codegen" / "gen.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _node(validator):
    op = types.SimpleNamespace(name="aten.fake.default", id=7, validator=validator, args=())
    return types.SimpleNamespace(op=op, index=3)


def test_gen_reads_the_same_validator_names():
    # gen.py reads the names from validators.py's source; a table it fails
    # to parse would let a misspelling through.
    assert _gen().validator_names() == validators.KNOWN


def test_gen_refuses_an_unknown_validator(monkeypatch):
    gen = _gen()
    monkeypatch.setattr(gen, "validator_names", lambda: validators.KNOWN - {"cdist"})
    with pytest.raises(SystemExit, match="names validator 'cdist'"):
        gen.load()


def test_worker_refuses_an_opset_with_an_unknown_validator(monkeypatch):
    monkeypatch.setitem(OPS, -1, types.SimpleNamespace(validator="cdsit"))
    with pytest.raises(ImportError, match="cdsit"):
        validators._check_opset()


@pytest.mark.parametrize("check", [validators.check_static, validators.check_runtime])
def test_unknown_validator_fails_closed(monkeypatch, check):
    monkeypatch.setattr(validators, "check_dims", lambda *a: None)
    with pytest.raises(ReflopError) as e:
        check(_node("cdsit"), [], {})
    assert e.value.code == cpb.ERROR_INTERNAL and "unknown validator 'cdsit'" in e.value.message


def _calls(fn) -> set:
    """fn and every function of validators.py it calls, transitively."""
    seen, todo = set(), [fn]
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        for n in ast.walk(ast.parse(inspect.getsource(f))):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                g = vars(validators).get(n.func.id)
                if inspect.isfunction(g) and g.__module__ == validators.__name__:
                    todo.append(g)
    return seen


def _scalar_args(name):
    for op in OPS.values():
        if op.validator == name:
            for spec in op.args:
                core = spec.type.rstrip("?")
                if core.split("[")[0] in ("Scalar", "float", "int"):
                    yield spec.name


@pytest.mark.parametrize("name", sorted(validators.SCALAR_FREE))
def test_scalar_free_validators_read_no_scalar(name):
    # These skip the E2 recheck, so V4's placeholder must be all they could
    # have read: no scalar argument is looked up by name.
    scalars = set(_scalar_args(name))
    read = set()
    for f in _calls(validators.STATIC[name]):
        read |= {n.value for n in ast.walk(ast.parse(inspect.getsource(f)))
                 if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert not scalars & read, f"{name} reads {sorted(scalars & read)}: remove it from SCALAR_FREE"
