# SPDX-License-Identifier: Apache-2.0
"""check_worker.py catches the equivalent forms of the calls it bans
(BUGS.md #79): aliases, other modules and non-call references."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("check_worker", HERE / "check_worker.py")
cw = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cw
_spec.loader.exec_module(cw)


def findings(src: str, name: str = "snippet.py") -> list[str]:
    return cw.Checker(Path("/nonexistent") / name).run(ast.parse(src))


@pytest.mark.parametrize("src", [
    "from torch import load\nload(f)",
    "import torch\ntorch.serialization.load(f)",
    "import torch as t\nt.serialization.load(f)",
    "import torch\ng = getattr\ng(torch.ops.aten, name)",
    "import builtins\nbuiltins.getattr(torch.ops.aten, name)",
    "import operator\noperator.attrgetter(name)(torch.ops.aten)",
    "from operator import attrgetter",
    "import torch\ntorch.ops.aten.__getattr__(name)",
    "import torch\ntorch._C._get_operation_overload(name, ov)",
    "import torch\ntorch._C._jit_pass_inline(g)",
    "import sys\nsys.modules[name]",
    "from sys import modules",
    "from os import system\nsystem('id')",
    "import os\nos.spawnvp(os.P_WAIT, 'id', ['id'])",
    "import os\nos.execvpe('id', [], {})",
    "import os as o\no.posix_spawnp('id', ['id'], {})",
    "import torch\ntorch.classes.load_library(p)",
    "import torch\ntorch.hub.load(r, m)",
    "import torch\nfn = torch.load",
    "open(p, mode='w')",
    "open(p, 'rb+')",
    "open(p, m)",
    "import io\nio.open(p, 'a')",
    "import os\nos.open(p, os.O_WRONLY | os.O_CREAT)",
    "import os\nos.open(p, flags)",
    "import os\nos.open(p)",
    "path.write_text('x')",
    "path.write_bytes(b'x')",
    "import socket\nsocket.create_connection(('h', 1))",
    "from socket import create_server",
    "x = eval",
    "f = [exec][0]",
])
def test_banned_forms_are_found(src):
    assert findings(src), src


@pytest.mark.parametrize("src", [
    "eval(x)",
    "import torch\ngetattr(torch.ops.aten, name)",
])
def test_old_controls_still_found(src):
    assert findings(src)


@pytest.mark.parametrize("src", [
    "open('/proc/self/statm')",
    "open(p, 'rb')",
    "import os\nos.open(p, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)",
    "import socket\ns = socket.socket(fileno=3)",
    "import socket\nsocket.recv_fds(s, 256, 1)",
    "import torch\ntorch.ops.aten.neg.default(x)",
    "import torch\nx = torch.serialization_free",
    "getattr(obj, 'name', None)",
    "input = x\ny = input + 1",
    "self.compile(prog)",
    "import os\nos.environ.get('X')",
])
def test_benign_forms_pass(src):
    assert not findings(src), findings(src)


def test_worker_is_clean():
    assert cw.check(cw.DEFAULT) == []
