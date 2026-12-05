#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Static analysis for server-side Python (PLAN.md §17.4, rule R6).

Enforces invariants I1 and I2 over server/worker/reflop_worker: no code
loading, no deserialization of executable formats, no process creation,
no dynamic attribute lookup or import. Exits non-zero on any finding.
Never add exceptions here (R6); the only scoped allowance is ctypes inside
sandbox.py with literal libc symbol names (ADR-004).

    python tests/security/static/check_worker.py [paths...]
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = [ROOT / "server/worker/reflop_worker"]

BANNED_MODULES = {
    "pickle", "cPickle", "_pickle", "marshal", "dill", "cloudpickle", "shelve", "subprocess", "pty", "multiprocessing",
    "importlib", "imp", "pkgutil", "runpy", "code", "codeop", "cffi", "triton", "torch.utils.cpp_extension",
    "torch.package", "torch._dynamo", "torch._inductor", "torch.jit", "torch.export", "torch.library", "zipimport",
    "webbrowser", "http", "urllib", "requests", "ftplib", "smtplib", "telnetlib", "xmlrpc", "asyncio.subprocess",
    # attrgetter/methodcaller and builtins.getattr are getattr by another name.
    "operator", "builtins",
}
CTYPES_ALLOWED_IN = {"sandbox.py"}
BANNED_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint", "input"}
BANNED_ATTRS = {
    ("os", "system"), ("os", "popen"), ("os", "fork"), ("os", "forkpty"), ("os", "execv"), ("os", "execve"),
    ("os", "execvp"), ("os", "execvpe"), ("os", "execl"), ("os", "execle"), ("os", "execlp"), ("os", "execlpe"),
    ("os", "spawnl"), ("os", "spawnv"), ("os", "spawnve"), ("os", "posix_spawn"), ("os", "posix_spawnp"),
    ("torch", "load"), ("torch", "compile"), ("jit", "load"), ("export", "load"), ("ops", "load_library"),
    ("torch", "_C._jit_pass"), ("library", "define"), ("library", "impl"), ("Library", "__init__"),
}
DYNAMIC_ATTR_FUNCS = {"getattr", "setattr", "delattr", "hasattr", "__getattribute__", "vars", "globals", "locals"}
# Banned by qualified name, after resolving import aliases: the name and
# everything under it (torch.serialization bans torch.serialization.load).
BANNED_NAMES = {
    "os.system", "os.popen", "torch.load", "torch.compile", "torch.serialization", "torch.classes", "torch.hub",
    "torch.library", "torch.jit", "torch.export", "torch.package", "torch.ops.load_library", "sys.modules",
    "socket.create_connection", "socket.create_server", "socket.socketpair",
}
# Banned by prefix of the qualified name (os.spawnvp, torch._C._jit_pass_*).
BANNED_PREFIXES = ("os.exec", "os.spawn", "os.posix_spawn", "os.fork", "torch._C._get_operation", "torch._C._jit")
# Names that are calls in disguise when referenced without a call
# (g = getattr; g(obj, name)).
NO_ALIAS = (BANNED_CALLS | DYNAMIC_ATTR_FUNCS) - {"input", "breakpoint"}
# The only os.open flags a worker may pass: it writes only through fds
# reflopd passes it.
READ_FLAGS = {"O_RDONLY", "O_CLOEXEC", "O_NOFOLLOW", "O_DIRECTORY", "O_NONBLOCK"}


def _is_literal(n: ast.AST) -> bool:
    return isinstance(n, ast.Constant) and isinstance(n.value, str)


def _banned(qual: str) -> bool:
    return any(qual == b or qual.startswith(b + ".") for b in BANNED_NAMES) or qual.startswith(BANNED_PREFIXES)


def _arg(node: ast.Call, i: int, kw: str):
    if len(node.args) > i:
        return node.args[i]
    return next((k.value for k in node.keywords if k.arg == kw), None)


def _read_flags(n: ast.AST) -> bool:
    if isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitOr):
        return _read_flags(n.left) and _read_flags(n.right)
    return isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "os" \
        and n.attr in READ_FLAGS


class Checker(ast.NodeVisitor):
    def __init__(self, path: Path) -> None:
        self.path = path
        self.findings: list[str] = []
        self.aliases: dict[str, str] = {}
        self.calls: set[int] = set()
        self.inner: set[int] = set()

    def run(self, tree: ast.AST) -> list[str]:
        # Pre-pass: every name an import binds, wherever it is, maps to the
        # qualified name it stands for (from os import system as s: s ->
        # os.system), and every Name that is called directly.
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    if a.asname:
                        self.aliases[a.asname] = a.name
            elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                for a in n.names:
                    self.aliases[a.asname or a.name] = f"{n.module}.{a.name}"
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                self.calls.add(id(n.func))
        self.visit(tree)
        return self.findings

    def bad(self, node: ast.AST, msg: str) -> None:
        try:
            where = self.path.relative_to(ROOT)
        except ValueError:
            where = self.path
        self.findings.append(f"{where}:{getattr(node, 'lineno', 0)}: {msg}")

    def qual(self, node: ast.AST) -> str | None:
        """The dotted name of a Name/Attribute chain with import aliases
        resolved (t.serialization.load -> torch.serialization.load)."""
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return None
        parts.append(self.aliases.get(node.id, node.id))
        return ".".join(reversed(parts))

    def _names(self, node: ast.AST) -> None:
        # Checked once per chain, at its outermost node.
        if id(node) in self.inner:
            return
        v = node
        while isinstance(v, ast.Attribute):
            v = v.value
            self.inner.add(id(v))
        q = self.qual(node)
        if q and _banned(q):
            self.bad(node, f"use of {q} (I1/I2)")

    def _module(self, node, name: str) -> None:
        top = name.split(".")[0]
        if name in BANNED_MODULES or top in BANNED_MODULES or any(name.startswith(m + ".") for m in BANNED_MODULES):
            self.bad(node, f"import of banned module {name!r} (I1)")
        if top == "ctypes" and self.path.name not in CTYPES_ALLOWED_IN:
            self.bad(node, "ctypes is only allowed in sandbox.py (ADR-004)")

    def visit_Import(self, node: ast.Import) -> None:
        for a in node.names:
            self._module(node, a.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module and node.level == 0:
            self._module(node, node.module)
            for a in node.names:
                self._module(node, f"{node.module}.{a.name}")
                if _banned(f"{node.module}.{a.name}"):
                    self.bad(node, f"import of {node.module}.{a.name} (I1/I2)")

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in NO_ALIAS and isinstance(node.ctx, ast.Load) and id(node) not in self.calls:
            self.bad(node, f"reference to {node.id} outside a direct call (I1/I2)")
        self._names(node)

    def visit_Call(self, node: ast.Call) -> None:
        f = node.func
        if isinstance(f, ast.Name):
            if f.id in BANNED_CALLS:
                self.bad(node, f"call to {f.id}() (I1)")
            if f.id in DYNAMIC_ATTR_FUNCS and f.id in ("getattr", "setattr", "delattr", "hasattr"):
                if len(node.args) < 2 or not _is_literal(node.args[1]):
                    self.bad(node, f"{f.id}() with a non-literal attribute name (I2)")
            if f.id in ("vars", "globals", "locals"):
                self.bad(node, f"{f.id}() (dynamic namespace access, I2)")
        q = self.qual(f)
        if q in ("open", "io.open"):
            mode = _arg(node, 1, "mode")
            if mode is not None and not (_is_literal(mode) and not any(c in mode.value for c in "wax+")):
                self.bad(node, "open() for writing: workers write only through fds passed by reflopd")
        if q == "os.open":
            flags = _arg(node, 1, "flags")
            if flags is None or not _read_flags(flags):
                self.bad(node, f"os.open() with flags other than {sorted(READ_FLAGS)}")
        if isinstance(f, ast.Attribute):
            base = f.value
            bname = base.id if isinstance(base, ast.Name) else (base.attr if isinstance(base, ast.Attribute) else "")
            if (bname, f.attr) in BANNED_ATTRS:
                self.bad(node, f"call to {bname}.{f.attr} (I1)")
            if f.attr == "__getattribute__":
                self.bad(node, "__getattribute__ call (I2)")
            if f.attr in ("write_text", "write_bytes"):
                self.bad(node, f"{f.attr}(): workers write only through fds passed by reflopd")
            if bname == "socket" and f.attr == "socket" and not any(k.arg == "fileno" for k in node.keywords):
                self.bad(node, "creating a new socket (only inherited fds may be wrapped)")
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        # torch.ops.aten[<expr>] style dynamic lookups
        v = node.value
        if isinstance(v, ast.Attribute) and v.attr in ("aten", "ops", "prims", "reflop"):
            self.bad(node, "subscript lookup on an operator namespace (I2)")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in ("__dict__", "__class__", "__subclasses__", "__globals__", "__builtins__", "__code__",
                         "__getattr__"):
            self.bad(node, f"access to {node.attr} (reflection)")
        self._names(node)
        self.generic_visit(node)


def check(paths: list[Path]) -> list[str]:
    out: list[str] = []
    for root in paths:
        files = [root] if root.is_file() else sorted(root.rglob("*.py"))
        for p in files:
            if "_pb" in p.parts:
                continue  # protoc output: descriptors only
            out.extend(Checker(p).run(ast.parse(p.read_text(), filename=str(p))))
    return out


def main() -> int:
    paths = [Path(a).resolve() for a in sys.argv[1:]] or DEFAULT
    findings = check(paths)
    for f in findings:
        print(f)
    print(f"static check: {len(findings)} finding(s)", file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
