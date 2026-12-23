# SPDX-License-Identifier: Apache-2.0
"""check_worker.py is an allowlist (ADR-199): a module or a member it does
not list is a finding, however the code reaches it. The cases are the forms
that got past the earlier versions, which banned calls by name (BUGS.md #79),
and other ways to the same calls."""

from __future__ import annotations

import ast
import builtins
import importlib.util
import re
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("check_worker", HERE / "check_worker.py")
cw = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cw
_spec.loader.exec_module(cw)


def defined(out: list[str]) -> list[str]:
    """Without the findings about the snippets' own undefined names (f, x),
    which would make every snippet fail whatever else it does."""
    names = [(line, re.search(r": use of (\w+), which is not in BUILTINS", line)) for line in out]
    return [line for line, m in names if not m or hasattr(builtins, m[1]) or m[1].startswith("__")]


def findings(src: str, name: str = "snippet.py") -> list[str]:
    return defined(cw.Checker(Path("/nonexistent") / name).run(ast.parse(src)))


BANNED = [
    # Imports under another name.
    "from torch import load\nload(f)",
    "import torch\ntorch.serialization.load(f)",
    "import torch as t\nt.serialization.load(f)",
    "from os import system\nsystem('id')",
    "import os\nos.spawnvp(os.P_WAIT, 'id', ['id'])",
    "import os\nos.execvpe('id', [], {})",
    "import os as o\no.posix_spawnp('id', ['id'], {})",
    "import torch\ntorch.classes.load_library(p)",
    "import torch\ntorch.hub.load(r, m)",
    "import torch\nfn = torch.load",
    "from os import *\nsystem('id')",
    "from torch import *\nload(f)",
    "def f():\n    import time as os\ndef g():\n    import os\n    os.system('id')",
    # A module given another name, or handed on.
    "import torch\nt = torch\nt.load(f)",
    "import torch\na, b = 1, torch\nb.load(f)",
    "import torch\n(t := torch).load(f)",
    "import torch\nt: object = torch\nt.load(f)",
    "import torch\nt = torch\nu = t.cuda\nu.jiterator._create_jit_fn(code)",
    "import os\nx = os\nx.system('id')",
    "import torch\nself.t = torch\nself.t.serialization.load(f)",
    "import torch\n[torch][0].load(f)",
    "import torch\nf(torch)",
    "import torch\nf(m=torch.cuda)",
    "import torch\ndef f(t=torch):\n    t.load(p)",
    "import torch\nfor t in (torch,):\n    t.load(p)",
    "import torch\ndef f():\n    return torch",
    "import torch\nx = {'t': torch}",
    "import torch\nx = torch if y else None",
    "import torch\nwith torch as t:\n    t.load(p)",
    "import torch\nmatch torch:\n    case t:\n        t.load(p)",
    "import torch\nf'{torch}'",
    # Attributes by name.
    "import torch\ngetattr(torch.ops.aten, name)",
    "import torch\ng = getattr\ng(torch.ops.aten, name)",
    "import builtins\nbuiltins.getattr(torch.ops.aten, name)",
    "import operator\noperator.attrgetter(name)(torch.ops.aten)",
    "from operator import attrgetter",
    "import torch\ntorch.ops.aten.__getattr__(name)",
    "import torch\ntorch.ops.aten[name]",
    "import torch\ntorch._C._get_operation_overload(name, ov)",
    "import torch\ntorch._ops.ops.aten._get_operation(name)",
    "import torch\ntorch._library.utils.lookup_op(name)",
    "import torch\nga = object.__getattribute__\nga(torch.ops.aten, name)",
    "import inspect, torch\ninspect.getattr_static(torch.ops.aten, name)",
    "import os\ngetattr(os, 'system')('id')",
    "import torch\ngetattr(torch, 'load')(f)",
    "import torch\nsetattr(torch, 'load', f)",
    "getattr(x, '__globals__')",
    "getattr(x, 'write_bytes')(b)",
    "getattr(*a)",
    "'{0.__class__}'.format(x)",
    "fmt.format(x)",
    "'{:x}'.format(3)",
    "fmt.format_map(x)",
    # A module bound where its name is not followed.
    "import torch\nclass A:\n    t = torch\nA.t.load(f)",
    "import torch\nclass A:\n    if x:\n        t: object = torch\nA().t.load(f)",
    "class A:\n    import torch\nA.torch.load(f)",
    "class A:\n    from torch import cuda\nA.cuda.memory._snapshot()",
    "import torch\nalias = box.t = torch\nbox.t.load(f)",
    "import torch\nbox.t = alias = torch\nbox.t.load(f)",
    "import torch\na, b = c, box.t = x, torch\nbox.t.load(f)",
    "import torch\na, b, *c = *x, torch, y\nc[0].load(f)",
    # Members whose arguments are checked, under another name.
    "import socket\nfactory = socket.socket\nfactory()",
    "from socket import socket as s\nt = s\nt()",
    "import socket\nmap(socket.socket, x)",
    "import socket\nclass S(socket.socket):\n    pass",
    "import socket\ngetattr(socket, 'socket')()",
    "import socket\nsocket.socket(fileno=None)",
    "import socket\ndef f(s: socket.socket):\n    return s",  # evaluated without the __future__ import
    "match f:\n    case object(__globals__=g):\n        g['__builtins__']['eval'](x)",
    "match f:\n    case object(gi_frame=g):\n        pass",
    "match p:\n    case object(write_bytes=w):\n        w(b)",
    "import torch\nmatch torch:\n    case object(load=load):\n        load(f)",
    # Builtins and the interpreter.
    "bp = breakpoint\nbp()",
    "f = input\nf()",
    "d = dir\nd(x)",
    "def f():\n    return input",
    "class A:\n    input = input",
    "if x:\n    input = 1\nf = input",
    "def f():\n    global input\n    input = 1\nf(input)",
    "help()",
    "exit()",
    "print(x)",
    "f = __loader__",
    "eval(x)",
    "x = eval",
    "f = [exec][0]",
    "o = open\no(p, 'w')",
    "map(compile, x)",
    "__builtins__['eval'](s)",
    "__builtins__.__import__('pickle')",
    "x = __builtins__",
    "__loader__.load_module('pickle')",
    "__spec__.loader",
    "globals()['x']",
    "import sys\nsys.modules[name]",
    "from sys import modules",
    "import sys\nsys._getframe(0).f_builtins['eval'](s)",
    "e.__traceback__.tb_frame",
    "e.tb_frame.f_globals",
    "g.gi_frame",
    "f.__globals__['os']",
    "().__class__.__mro__[1].__subclasses__()",
    "x.__reduce_ex__(2)",
    "import types\ntypes.FunctionType(types.CodeType(*a), {})()",
    # A module inside a listed one.
    "import threading\nthreading._sys.modules",
    "import collections\ncollections._sys.modules",
    "import json\njson.decoder.scanner",
    "import warnings\nwarnings.sys",
    # Code loading, JIT and pickle in modules nobody imports for it.
    "import torch\ntorch._C._jit_pass_inline(g)",
    "import torch\ntorch._C.import_ir_module_from_buffer(b)",
    "import torch\ntorch._C._cuda_jiterator_compile_and_launch_kernel(src)",
    "import torch\ntorch.cuda.jiterator._create_jit_fn(code)",
    "import torch\ntorch.utils.cpp_extension.load_inline('x', src)",
    "import torch\ntorch._dynamo.optimize()",
    "import torch\ntorch._inductor.compile(g, x)",
    "import torch\nf = torch._ops.ops.load_library\nf(p)",
    "import torch\ntorch.ops.load_library(p)",
    "import torch\ntorch.storage._load_from_bytes(b)",
    "import torch\ntorch._weights_only_unpickler.load(fh)",
    "import torch\ntorch.fx.GraphModule(m, g)",
    "import torch\ntorch._utils._import_dotted_name(name)",
    "import torch\ntorch.from_file(p, False, n)",
    "import torch\ntorch.ops.aten.from_file.default(p)",
    "import torch\ntorch.save(x, p)",
    "import _pickle",
    "import _ctypes\n_ctypes.dlopen(p)",
    "import ctypes",
    "import numpy.ctypeslib\nnumpy.ctypeslib.load_library('x', '.')",
    "import numpy as np\nnp.load(f, allow_pickle=True)",
    "import numpy as np\nnp.lib.format.read_array(f, allow_pickle=True)",
    "import pydoc\npydoc.locate(name)",
    "from cuda.bindings import driver\ndriver.cuModuleLoadData(ptx)",
    # Processes and sockets.
    "import posix\nposix.system('id')",
    "import _posixsubprocess",
    "import torch.multiprocessing as mp\nmp.Process(target=f)",
    "import torch\ntorch.multiprocessing.spawn(f)",
    "import torch.distributed as d\nd.init_process_group('gloo')",
    "import socket\nsocket.create_connection(('h', 1))",
    "from socket import create_server",
    "from socket import socket\nsocket(2, 1)",
    "import socket as s\ns.socket(2, 1)",
    "import socket\nsocket.socket()",
    # Files by name.
    "open(p, mode='w')",
    "open(p, 'rb+')",
    "open(p, m)",
    "import io\nio.open(p, 'a')",
    "import io\nio.FileIO(p, 'w')",
    "import os\nos.open(p, os.O_WRONLY | os.O_CREAT)",
    "import os\nos.open(p, os.O_RDONLY)",
    "import os\nos.fdopen(fd, 'w')",
    "import os\nos.truncate(p, 0)",
    "import posix\nposix.open(p, 65)",
    "from pathlib import Path\nPath(p).open('w')",
    "path.write_text('x')",
    "path.write_bytes(b'x')",
    "t.numpy().tofile(p)",
    "t.numpy().dump(p)",
    "prof.export_chrome_trace(p)",
    # Outside the package, or not part of it.
    "from .. import x",
    "from . import nothere",
    "from .nothere import x",
    "from ._pb import _builder",
]


@pytest.mark.parametrize("src", BANNED)
def test_banned_forms_are_found(src):
    assert findings(src), src


@pytest.mark.parametrize("src", [
    "open('/proc/self/statm')",
    "open(p, 'rb')",
    "import socket\ns = socket.socket(fileno=3)",
    "import socket\nsocket.recv_fds(s, 256, 1)",
    "import torch\ntorch.ops.aten.neg.default(x)",
    "import torch\nA = torch.ops.aten\nA.neg.default(x)",
    "import torch\ntun, t = torch.cuda.tunable, x.y\ntun.is_enabled()\nhasattr(tun, 'enable')",
    "import torch\nhasattr(torch._C, '_nccl_version')",
    "import torch\nx.to(torch.float32).view(-1)",
    "try:\n    from cuda.bindings import driver as drv\nexcept ImportError:\n    drv = None\nif drv is not None:\n    pass",
    "getattr(obj, 'name', None)",
    "def f(input):\n    return [input + i for i in range(2)]",
    "def f(x):\n    input = x\n    def g():\n        return input\n    return g",
    "class A:\n    def compile(self):\n        return 1",
    "if __name__ == '__main__':\n    pass",
    "if x:\n    a: int = 1\nclass A:\n    b: int = 1",  # names the compiler adds
    "from __future__ import annotations\nimport socket\ndef f(s: socket.socket) -> socket.socket:\n    return s",
    "import socket\nsocket.socket(fileno=3)",
    "import torch\na = b = torch\na.zeros(1)\nb.zeros(1)",
    "class A:\n    def f(self):\n        import torch\n        t = torch\n        return t.zeros(1)",
    "self.compile(prog)",
    "import json\njson.dumps(x)",
    "import os\nos.environ.get('X')",
])
def test_benign_forms_pass(src):
    assert not findings(src), findings(src)


def package(tmp_path, **files):
    d = tmp_path / "reflop_worker"
    d.mkdir()
    for name, src in files.items():
        p = d / f"{name.replace('__', '/')}.py"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src)
    return defined(cw.check([d]))


@pytest.mark.parametrize("src", [
    "from .a import torch\ntorch.load(f)",
    "from .a import torch as t\nt.load(f)",
    "from . import a\na.torch.load(f)",
    "from . import a\nb = a\nb.torch.load(f)",
    "from . import a\na.short.jiterator",
    "from . import a\nf(a)",
    "from .a import short\nf(short)",
    "from . import sandbox",
    "from .sandbox import _libc",
    "from . import c\nc.b.a.torch.load(f)",
])
def test_names_from_another_worker_file_are_followed(tmp_path, src):
    assert package(tmp_path, a="import torch\nshort = torch.cuda\n", sandbox="", x=src,
                   b="from . import a\n", c="from . import b\n")


def test_names_from_another_worker_file_may_be_used(tmp_path):
    assert package(tmp_path, a="import torch\nA = torch.ops.aten\ndef f(): pass\n",
                   x="from . import a\nfrom .a import f, torch\na.f(torch.zeros(1))\na.A.neg.default(f())\n") == []


@pytest.mark.parametrize("src", [
    "import ctypes\nctypes.CDLL('libssl.so')",
    "import ctypes\nctypes.CDLL(None).system(b'id')",
    "import ctypes\ndef _libc():\n    return ctypes.CDLL(None)\n_libc().system(b'id')",
    "import ctypes\ndef _libc():\n    return ctypes.CDLL(None)\nlibc = _libc()\nlibc.system(b'id')",
    "import ctypes\ndef _libc():\n    return ctypes.CDLL(None)\nother = _libc()",
    "import ctypes\ndef _libc():\n    return ctypes.CDLL(None)\nlibc = _libc()\ngetattr(libc, name)",
    "import ctypes\nctypes.pythonapi",
    "import ctypes\nC = ctypes.CDLL\nC('libssl.so')",
    "import ctypes\ndef _libc():\n    return ctypes.CDLL(None)\nf = _libc\nf().system(b'id')",
    "from ctypes import CDLL\nCDLL(None).system(b'id')",
    "import ctypes as c\nc.CDLL(None).system(b'id')",
    "import ctypes\nc = ctypes\nc.CDLL(None).system(b'id')",
    "import ctypes\ndef _libc():\n    return ctypes.CDLL(None)\nclass A:\n    libc = _libc()\nA.libc.system(b'id')",
    "import ctypes\ndef _libc():\n    return ctypes.CDLL(None)\nlibc = _libc()\nlibc['system'](b'id')",
    "import ctypes\nclass A:\n    def _libc():\n        return ctypes.CDLL(None)\nA._libc().system(b'id')",
    "import ctypes\ndef d(f):\n    f().system(b'id')\n@d\ndef _libc():\n    return ctypes.CDLL(None)",
])
def test_sandbox_uses_libc_for_two_calls(tmp_path, src):
    assert package(tmp_path, sandbox=src)


PB = (cw.DEFAULT[0] / "_pb/graph_pb2.py").read_text()


@pytest.mark.parametrize("extra", [
    "eval(x)", "import os", "from google.protobuf import text_format", "from . import evil", "def f(): pass",
    "_builder.sys.modules", "_globals['x']('y')", "DESCRIPTOR.x = 1", "x = globals()['os'].system('id')",
    "_descriptor_pool.Default().AddSerializedFile(x)", "_globals[x]._serialized_start = 1", "f = _builder.f",
    "globals = globals()['__builtins__']['eval']\nglobals('1 + 1')", "_sym_db = globals()", "_globals = _globals['x']",
    "_builder = _globals", "DESCRIPTOR = _sym_db", "DESCRIPTOR = _globals = globals()", "(globals := 1)",
    "[0 for globals in ()]", "_globals['globals'] = _globals['__builtins__']['eval']\nglobals('1 + 1')",
    "_globals['x'], y = 1, 2", "DESCRIPTOR = _globals['x'] = _descriptor_pool.Default().AddSerializedFile(b'')",
])
def test_protoc_output_holds_nothing_else(tmp_path, extra):
    assert package(tmp_path, _pb__graph_pb2=PB) == []
    (tmp_path / "again").mkdir()
    assert package(tmp_path / "again", _pb__graph_pb2=f"{PB}\n{extra}\n")


def test_every_file_is_checked(tmp_path):
    # A directory called _pb above the package used to switch the check off,
    # and so did one inside it.
    d = tmp_path / "_pb"
    d.mkdir()
    assert package(d, evil="eval(x)")
    assert package(tmp_path, sub___pb__evil="eval(x)")
    w = tmp_path / "w"
    w.mkdir()
    (w / "fast.so").write_bytes(b"")
    assert cw.check([w])


def test_protoc_output_is_checked_as_such_when_named_directly(tmp_path):
    pb = cw.DEFAULT[0] / "_pb"
    assert cw.check([pb]) == cw.check([pb / "graph_pb2.py"]) == []
    (tmp_path / "_pb").mkdir()
    (tmp_path / "_pb" / "graph_pb2.py").write_text(f"{PB}\neval(x)\n")
    assert cw.check([tmp_path / "_pb"]) and cw.check([tmp_path / "_pb" / "graph_pb2.py"])


def test_worker_is_clean():
    assert cw.check(cw.DEFAULT) == []


def test_allowed_members_are_not_modules():
    """A listed member that is itself a module would allow everything in it."""
    checked = 0
    for mod, names in cw.ALLOWED.items():
        if mod.startswith("cuda."):
            continue  # cuda.bindings is in the CUDA runtime only
        try:
            base = importlib.import_module(mod)
        except ImportError:
            continue
        for name in names.split():
            v = base
            for part in name.split("."):
                v = getattr(v, part, None)  # a member another PyTorch version has
            assert not isinstance(v, types.ModuleType), f"{mod}.{name}"
            checked += v is not None
    assert checked > 200


def test_a_name_nobody_defines_is_a_finding():
    assert cw.Checker(cw.ROOT / "x.py").run(ast.parse("def f(a):\n    return a + undefined_name"))
    assert not cw.Checker(cw.ROOT / "x.py").run(ast.parse("def f(a):\n    return a + g()\ndef g():\n    return 1"))


def test_a_class_reads_its_own_names_and_its_functions():
    run = cw.Checker(cw.ROOT / "x.py").run
    assert run(ast.parse("class A:\n    x = 1\n    y = x")) == []
    assert run(ast.parse("def f(a):\n    class A:\n        y = a\n    return A")) == []


def test_allowed_builtins_are_used():
    used = {n.id for p in cw.DEFAULT[0].glob("*.py") for n in ast.walk(ast.parse(p.read_text())) if isinstance(n, ast.Name)}
    assert sorted(cw.BUILTINS - used) == []


def test_allowed_members_are_used():
    """The list holds what the worker needs, so it does not grow by itself."""
    used = set()
    trees = {p.stem: ast.parse(p.read_text()) for p in cw.DEFAULT[0].glob("*.py")}
    pkg = cw.Package(trees)
    for name, tree in trees.items():
        for n in ast.walk(tree):
            if isinstance(n, (ast.Name, ast.Attribute)):
                used |= pkg.resolve(pkg.modules[name], n)
            elif isinstance(n, ast.ImportFrom) and n.level == 0:
                used |= {f"{n.module}.{a.name}" for a in n.names}
    assert sorted(cw._expand(cw.ALLOWED) - used) == []
