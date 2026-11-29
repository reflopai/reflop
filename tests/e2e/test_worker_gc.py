# SPDX-License-Identifier: Apache-2.0
"""The worker keeps its start-up heap out of full GC collections (GH#83, ADR-068).

A full collection used to walk the ~340k objects PyTorch and the session
leave behind, ~100 ms about every 26 captured LSTM steps.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAIN = ROOT / "server/worker/reflop_worker/main.py"


def _main_body() -> list[ast.stmt]:
    tree = ast.parse(MAIN.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    return fn.body


def _calls(stmt: ast.stmt, name: str) -> bool:
    return any(isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None)) == name
               for n in ast.walk(stmt))


def _sends_ready(stmt: ast.stmt) -> bool:
    return any(isinstance(n, ast.keyword) and n.arg == "ready" for n in ast.walk(stmt))


def test_main_freezes_the_heap_before_reporting_ready():
    body = _main_body()
    freeze = [i for i, s in enumerate(body) if isinstance(s, ast.Expr) and _calls(s, "freeze_startup_heap")]
    ready = [i for i, s in enumerate(body) if _sends_ready(s)]
    # Exactly once, unconditionally (a top-level statement of main), and
    # before the ready message: the serve loop starts right after it.
    assert len(freeze) == 1, "main() must call freeze_startup_heap() once, outside any branch"
    assert len(ready) == 1
    assert freeze[0] < ready[0]
    # Nothing after ready freezes again: later objects (programs, tensors)
    # must stay collectable.
    assert not any(_calls(s, "freeze") for s in body[ready[0]:])


CHILD = textwrap.dedent("""
    import gc, os, sys
    sys.path[:0] = [{client!r}, {worker!r}]
    from reflop.connection import LocalConnection
    from reflop_worker.main import freeze_startup_heap

    conn = LocalConnection("cpu")          # imports torch and builds a worker Session
    before = len(gc.get_objects())
    freeze_startup_heap()
    frozen, left = gc.get_freeze_count(), len(gc.get_objects())

    class Node:
        pass
    a, b = Node(), Node()
    a.peer, b.peer = b, a                  # a cycle made after the freeze
    del a, b
    collected = gc.collect()
    print(before, frozen, left, collected, flush=True)
    os._exit(0)                            # as the worker does: frozen objects are never finalized
""")


def test_freeze_moves_the_startup_heap_out_and_keeps_later_objects_collectable():
    code = CHILD.format(client=str(ROOT / "client/python"), worker=str(ROOT / "server/worker"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    before, frozen, left, collected = map(int, out.stdout.split()[-4:])
    assert before > 100_000, before        # torch alone tracks ~186k
    assert frozen >= before * 0.95
    assert left < before * 0.05
    assert collected >= 2                  # a cycle made after the freeze is still collected
