#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Static analysis for server-side Python (PLAN.md §17.4, rule R6).

Enforces invariants I1 and I2 over server/worker/reflop_worker: no code
loading, no deserialization of executable formats, no process creation,
no dynamic attribute lookup or import. Exits non-zero on any finding.

It is an allowlist (ADR-199). A worker file may import only the modules of
ALLOWED, and may name only the members listed there: anything else outside
the package is a finding, whether or not somebody thought of it. A module is
never a value: it can be the start of a dotted name or be given a shorter
name (tun = torch.cuda.tunable, which is followed), and nothing else, so it
cannot reach a variable, a container, an attribute or a function under a name
this file does not see. The builtins are a list too (BUILTINS). The
interpreter's own attributes (__globals__, f_builtins, ...) and methods that
write a file or unpickle are findings wherever they appear.

A new entry in ALLOWED is a reviewed decision: add a name only if it cannot
load code, start a process, open a file or a socket by name, or unpickle.
There are no exceptions beside the list (R6); the only scoped allowance is
ctypes inside sandbox.py with literal libc symbol names (ADR-004).

What it does not show: what an allowed function does with its arguments, or
where an object that a call returned came from. Seccomp and Landlock hold
there.

    python tests/security/static/check_worker.py [paths...]
"""

from __future__ import annotations

import ast
import builtins
import symtable
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = [ROOT / "server/worker/reflop_worker"]

# Module -> the members a worker file may name. A member of a listed member
# (os.environ.get, torch.Tensor.neg) is written out where the first name is a
# container of other things, and follows from the listed name otherwise.
ALLOWED = {
    "__future__": "annotations",
    "base64": "b64encode",
    "collections": "OrderedDict deque",
    "contextlib": "ExitStack contextmanager",
    "cuda.bindings": "__version__",
    "cuda.bindings.driver": """
        CU_DEV_SM_RESOURCE_GROUP_PARAMS CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
        CUdevResourceType.CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG CUdevSmResourceGroup_flags
        CUdevSmResourceGroup_flags.CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID
        CUdevice_attribute.CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT
        CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM CUresult.CUDA_SUCCESS
        CUstream_flags.CU_STREAM_NON_BLOCKING cuDevResourceGenerateDesc cuDevSmResourceSplit
        cuDevSmResourceSplitByCount cuDeviceGet cuDeviceGetAttribute cuDeviceGetDevResource cuDriverGetVersion
        cuGetErrorString cuGreenCtxCreate cuGreenCtxDestroy cuGreenCtxGetDevResource cuGreenCtxStreamCreate
        cuInit""",
    "dataclasses": "dataclass field",
    "functools": "cache lru_cache",
    "gc": "freeze",
    "google.protobuf.message": "Message",
    "google.protobuf.unknown_fields": "UnknownFieldSet",
    "hashlib": "sha256",
    "hmac": "new",
    "json": "dumps loads",
    "math": "ceil copysign floor inf isfinite isinf isnan log2 nan pow prod sqrt",
    "mmap": "PROT_READ mmap",
    "os": """
        _exit close environ.get fstat ftruncate getcwd listdir path.join path.splitext pread preadv pwrite stat
        strerror sysconf urandom write""",
    "platform": "machine",
    "queue": "Queue",
    "re": "compile search",
    "secrets": "randbelow",
    "socket": "recv_fds socket",
    "statistics": "median",
    "struct": "Struct pack unpack",
    "sys": "exit getrefcount stderr.flush stderr.write",
    "threading": "Condition Event Lock Thread",
    "time": "monotonic perf_counter perf_counter_ns sleep time",
    "torch": """
        Generator OutOfMemoryError Size Tensor __version__ _amp_foreach_non_finite_check_and_unscale_
        _amp_update_scale_ _debug_has_internal_overlap _foreach_copy_ _fused_adagrad_ _fused_adam_ _fused_adamw_
        _fused_sgd_ _ops.OpOverload addmm aminmax arange are_deterministic_algorithms_enabled
        autograd.DeviceType.CUDA backends.cpu.get_cpu_capability backends.cudnn.allow_tf32 backends.cudnn.benchmark backends.cudnn.version
        bfloat16 bincount bool broadcast_shapes cat channels_last channels_last_3d complex128 complex32
        complex64 contiguous_format count_nonzero default_generator default_generator.manual_seed device dtype
        empty empty_like empty_strided enable_grad equal finfo float16 float32 float64 float8_e4m3fn
        float8_e4m3fnuz float8_e5m2 float8_e5m2fnuz frombuffer get_num_threads get_rng_state iinfo
        inference_mode int16 int32 int64 int8 isfinite linalg.vector_norm long manual_seed matmul mm nextafter
        ones optim.SGD pow preserve_format profiler.ProfilerActivity.CUDA profiler.profile promote_types randint
        randn random.fork_rng randperm result_type scalar_tensor searchsorted set_rng_state stack strided tensor
        uint8 use_deterministic_algorithms version.cuda where zeros zeros_like""",
    "torch._C": """
        DispatchKey _cuda_annotateMemory _cuda_attach_out_of_memory_observer
        _cuda_beginAllocateCurrentThreadToPool _cuda_cudaCachingAllocator_is_enabled _cuda_endAllocateToPool
        _cuda_getArchFlags _cuda_getCompiledVersion _cuda_getCublasLtWorkspaceSize _cuda_getCublasWorkspaceSize
        _cuda_getHipblasltVersion _cuda_get_conv_benchmark_empty_cache _cuda_get_cudnn_benchmark_limit
        _cuda_memorySnapshot _cuda_releasePool _cuda_resetCublasLtWorkspaceSize _cuda_resetCublasWorkspaceSize
        _cuda_setCublasLtWorkspaceSize _cuda_setCublasWorkspaceSize _cuda_setMemoryMetadata
        _cuda_set_cudnn_benchmark_limit _cuda_tunableop_clear_all _cuda_tunableop_pop_dynamic_dims_mask
        _cuda_tunableop_push_dynamic_dims_mask _cudnn_set_conv_benchmark_empty_cache _nccl_version
        _nccl_version_suffix _select_conv_backend _storage_Use_Count""",
    "torch._prims_common": "suggest_memory_format",
    "torch.backends.cuda": """
        SDPAParams can_use_efficient_attention can_use_flash_attention is_flash_attention_available
        matmul.allow_tf32""",
    "torch.cuda": """
        CUDAGraph Event ExternalStream MemPool Stream _sleep check_error cudart current_device current_stream
        default_generators device empty_cache get_allocator_backend get_device_capability get_device_properties
        get_per_process_memory_fraction get_rng_state graph init is_available is_initialized mem_get_info
        memory_allocated memory_reserved reset_accumulated_host_memory_stats reset_accumulated_memory_stats
        reset_peak_host_memory_stats reset_peak_memory_stats set_device set_per_process_memory_fraction
        set_rng_state set_stream stream synchronize""",
    "torch.cuda.memory": "_record_memory_history caching_allocator_enable",
    "torch.cuda.tunable": """
        enable get_cublaslt_requested_algo_count get_max_tuning_duration get_max_tuning_iterations get_results
        get_rotating_buffer_size get_validators is_enabled read_file record_untuned_enable
        record_untuned_is_enabled set_cublaslt_requested_algo_count set_max_tuning_duration
        set_max_tuning_iterations set_numerical_check_tolerances set_rotating_buffer_size tuning_enable
        tuning_is_enabled wildcard_fallback_enable wildcard_fallback_is_enabled""",
    "torch.nn": """
        BatchNorm2d Conv2d ConvTranspose2d Embedding GELU GRU LSTM LayerNorm Linear MaxPool2d Module ModuleList
        Parameter ReLU Sequential Upsample""",
    "torch.nn.functional": """
        adaptive_avg_pool2d conv2d cross_entropy gelu max_pool2d mse_loss relu scaled_dot_product_attention""",
    "torch.utils._pytree": "tree_flatten",
    "typing": "Any NamedTuple",
    "warnings": "catch_warnings filterwarnings simplefilter",
    "weakref": "ref",
}
# torch.ops.aten.<op>.<overload>: the operators themselves, by literal name,
# except the one that opens a file.
OPERATORS = "torch.ops.aten"
BANNED_OPERATORS = {"from_file"}
# In these files only.
SCOPED = {"sandbox.py": {"ctypes": """
    CDLL Structure byref c_ushort c_void_p cast create_string_buffer get_errno"""}}
# Worker modules only these files may import, with the names they may use.
INTERNAL = {
    "sandbox": {"main.py": "install_seccomp landlock_status no_new_privs seccomp_mode"},
    "_probes": {"main.py": "run"},  # in test builds only (§17.5), so the package may not have it
}
OPTIONAL = {"_probes"}
# What sandbox.py may look up in libc.
LIBC = {"prctl", "syscall"}

# The builtins that worker code may use.
BUILTINS = set("""
    AssertionError AttributeError BaseException BufferError EOFError Exception FileNotFoundError ImportError
    IndexError KeyError NotImplementedError OSError OverflowError PermissionError RecursionError RuntimeError
    StopIteration TypeError UserWarning ValueError ZeroDivisionError abs all any bool bytearray bytes complex dict
    enumerate float frozenset getattr hasattr id int isinstance iter len list map max memoryview min next object open
    range reversed set slice sorted staticmethod str sum super tuple type zip""".split())
# Members with a condition on their arguments (visit_Call), so they are only
# called, or named in an annotation: never passed on or given another name.
CALLED_ONLY = {"socket.socket", "ctypes.CDLL"}

BANNED_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint", "input", "vars", "globals", "locals", "dir"}
ATTR_FUNCS = {"getattr", "setattr", "delattr", "hasattr"}
# Names that are calls in disguise when referenced without a call
# (g = getattr; g(obj, name)).
NO_ALIAS = (BANNED_CALLS | ATTR_FUNCS | {"open"}) - {"input"}  # a name for tensors; _builtins sees the builtin
# Every other __name__ is reflection.
DUNDERS = {"__all__", "__annotations__", "__enter__", "__exit__", "__init__", "__lshift__", "__name__", "__rshift__",
           "__slots__", "__version__"}
# The interpreter's frames and code objects.
FRAMES = {"f_back", "f_builtins", "f_code", "f_globals", "f_locals", "tb_frame", "gi_frame", "gi_code", "cr_frame",
          "cr_code", "ag_frame", "ag_code"}
# Methods that write a file by name, pickle, or format through attribute
# lookups ("{0.__class__}".format(x)): the worker uses f-strings.
METHODS = {"write_text", "write_bytes", "tofile", "dump", "dumps", "format", "format_map",
           "export_chrome_trace", "export_stacks"}

# What protoc writes, and nothing else (_pb/*_pb2.py).
PB_IMPORTS = {
    ("google.protobuf", "descriptor", "_descriptor"), ("google.protobuf", "descriptor_pool", "_descriptor_pool"),
    ("google.protobuf", "runtime_version", "_runtime_version"),
    ("google.protobuf", "symbol_database", "_symbol_database"), ("google.protobuf.internal", "builder", "_builder"),
}
PB_CALLS = {
    "_runtime_version.ValidateProtobufRuntimeVersion", "_symbol_database.Default", "_descriptor_pool.Default",
    "_builder.BuildMessageAndEnumDescriptors", "_builder.BuildTopDescriptorsAndMessages", "globals",
}
PB_ASSIGNS = {("_sym_db", "_symbol_database.Default()"), ("_globals", "globals()")}
PB_NAMES = {"_runtime_version.Domain.PUBLIC", "_descriptor._USE_C_DESCRIPTORS", "DESCRIPTOR", "_globals"}


def _expand(table: dict[str, str]) -> set[str]:
    return {f"{mod}.{name}" for mod, names in table.items() for name in names.split()}


def _under(q: str, names: set[str]) -> bool:
    """q is one of names, or a member of one."""
    parts = q.split(".")
    return any(".".join(parts[:n]) in names for n in range(1, len(parts) + 1))


def _prefixes(names: set[str]) -> set[str]:
    return {q[:i] for q in names for i, c in enumerate(q) if c == "."}


def _literal(n: ast.AST) -> str | None:
    return n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else None


def _arg(node: ast.Call, i: int, kw: str):
    if len(node.args) > i:
        return node.args[i]
    return next((k.value for k in node.keywords if k.arg == kw), None)


def _chain(node: ast.AST) -> list[str] | None:
    """The parts of a dotted name (torch.cuda.init), or None."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return [node.id, *reversed(parts)] if isinstance(node, ast.Name) else None


class Module:
    """What the names of one worker file stand for: aliases maps a name to
    the qualified names bound to it by an import, or by giving a module a
    second name. A worker module's own names start with "@" (@cost.analyze)."""

    def __init__(self, tree: ast.AST) -> None:
        self.aliases: dict[str, set[str]] = {}
        self.renames: list[tuple[str, ast.AST]] = []
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    self.bind(a.asname or a.name.split(".")[0], a.name if a.asname else a.name.split(".")[0])
            elif isinstance(n, ast.ImportFrom):
                base = n.module or ""
                for a in n.names:
                    q = f"{base}.{a.name}" if n.level == 0 else f"@{base}.{a.name}" if base else f"@{a.name}"
                    self.bind(a.asname or a.name, q)
            elif isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
                for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                    self.renames += _pairs(t, n.value)

    def bind(self, name: str, q: str) -> bool:
        known = self.aliases.setdefault(name, set())
        new = q not in known
        known.add(q)
        return new


def _pairs(target: ast.AST, value: ast.AST) -> list[tuple[str, ast.AST]]:
    if isinstance(target, ast.Name):
        return [(target.id, value)]
    if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)) \
            and len(target.elts) == len(value.elts) \
            and not any(isinstance(e, ast.Starred) for e in (*target.elts, *value.elts)):
        return [p for t, v in zip(target.elts, value.elts) for p in _pairs(t, v)]
    return []


def _class_scope(tree: ast.AST) -> set[int]:
    """The nodes that run in a class body, outside its functions: a name bound
    there is an attribute of the class (A.name), which nothing here follows."""
    out: set[int] = set()
    for c in ast.walk(tree):
        todo = list(c.body) if isinstance(c, ast.ClassDef) else []
        while todo:
            n = todo.pop()
            out.add(id(n))
            if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                todo += ast.iter_child_nodes(n)
    return out


class Package:
    """The worker's files, so that a name taken from another file is followed
    to what it stands for there (from .core import torch)."""

    def __init__(self, trees: dict[str, ast.AST]) -> None:
        self.modules = {name: Module(t) for name, t in trees.items()}
        changed = True
        while changed:  # a rename may name a rename
            changed = False
            for m in self.modules.values():
                for name, value in m.renames:
                    for q in self.resolve(m, value):
                        if self.is_module(q):
                            changed |= m.bind(name, q)

    def resolve(self, m: Module, node: ast.AST) -> set[str]:
        """The qualified names a dotted name can stand for; empty when it
        starts from a value of the program."""
        parts = _chain(node)
        if parts is None:
            return set()
        return {r for q in m.aliases.get(parts[0], ()) for r in self.follow(".".join([q, *parts[1:]]), 0)}

    def follow(self, q: str, depth: int) -> set[str]:
        """q with every worker module in it replaced by what its name stands
        for there."""
        if not q.startswith("@") or depth > 20:
            return {q}
        mod, *rest = q[1:].split(".")
        if mod not in self.modules or not rest or rest[0] not in self.modules[mod].aliases:
            return {q}
        return {r for t in self.modules[mod].aliases[rest[0]]
                for r in self.follow(".".join([t, *rest[1:]]), depth + 1)}

    def is_module(self, q: str) -> bool:
        if q.startswith("@"):
            return "." not in q
        return q not in MEMBERS and (q in ALL_MODULES or q in CONTAINERS)


MEMBERS = _expand(ALLOWED).union(*(_expand(t) for t in SCOPED.values()))
ALL_MODULES = set(ALLOWED).union(*SCOPED.values())
CONTAINERS = _prefixes(MEMBERS) | _prefixes({OPERATORS}) | {OPERATORS}


class Checker(ast.NodeVisitor):
    def __init__(self, path: Path, package: Package | None = None) -> None:
        self.path = path
        self.name = path.name
        self.package = package
        self.findings: list[str] = []
        scoped = SCOPED.get(self.name, {})
        self.members = _expand(ALLOWED) | _expand(scoped)
        self.modules = set(ALLOWED) | set(scoped)
        self.seen: set[int] = set()  # nodes a parent has judged
        self.annotations: set[int] = set()

    def run(self, tree: ast.AST) -> list[str]:
        if self.package is None:
            self.package = Package({self.path.stem: tree})
        self.module = self.package.modules[self.path.stem]
        if any(isinstance(n, ast.ImportFrom) and n.module == "__future__" for n in tree.body):
            for n in ast.walk(tree):  # annotations stay text
                for a in (getattr(n, "annotation", None), getattr(n, "returns", None)):
                    if a is not None:
                        self.annotations.update(id(x) for x in ast.walk(a))
        self.class_scope = _class_scope(tree)
        self._builtins(tree)
        self.visit(tree)
        return self.findings

    def bad(self, node: ast.AST, msg: str) -> None:
        try:
            where = self.path.relative_to(ROOT)
        except ValueError:
            where = self.path
        self.findings.append(f"{where}:{getattr(node, 'lineno', 0)}: {msg}")

    def _builtins(self, tree: ast.AST) -> None:
        """Names no scope of the file binds, which Python looks up in
        builtins. A module or a class that binds one may still read the
        builtin (before the binding, or without it), a function may not.
        Dunder names are visit_Name's: the compiler adds some of its own here
        (__conditional_annotations__ since Python 3.14)."""
        top = symtable.symtable(ast.unparse(tree), self.name, "exec")
        bound = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported()}
        bad, tables = set(), [top]
        while tables:
            t = tables.pop()
            tables += t.get_children()
            local = str(t.get_type()).endswith("function")
            for s in t.get_symbols():
                name = s.get_name()
                dunder = name.startswith("__") and name.endswith("__")
                if not s.is_referenced() or name in BUILTINS or dunder or local and s.is_local() or s.is_free():
                    continue
                if name not in bound and not s.is_local() or hasattr(builtins, name):
                    bad.add(name)
        for name in sorted(bad):
            at = next((n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == name), tree)
            self.bad(at, f"use of {name}, which is not in BUILTINS or defined here (I1/I2)")

    # ------------------------------------------------------------ imports

    def _in_class(self, node: ast.AST) -> None:
        if id(node) in self.class_scope:
            self.bad(node, "import in a class body: the attribute it binds cannot be followed (I1)")

    def visit_Import(self, node: ast.Import) -> None:
        self._in_class(node)
        for a in node.names:
            if a.name not in self.modules:
                self.bad(node, f"import of {a.name}, which is not in ALLOWED (I1)")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self._in_class(node)
        for a in node.names:
            if a.name == "*":
                self.bad(node, "star import: the names it binds cannot be followed (I1)")
            elif node.level == 0:
                q = f"{node.module}.{a.name}"
                if q not in self.modules and not _under(q, self.members):
                    self.bad(node, f"import of {q}, which is not in ALLOWED (I1)")
            elif node.level > 1:
                self.bad(node, "import from outside the worker package (I1)")
            elif node.module == "_pb":
                if not a.name.endswith("_pb2"):
                    self.bad(node, f"import of {a.name} from _pb, which holds protoc's output only")
            else:
                self._internal(node, *(node.module or a.name).split("."), member=a.name if node.module else None)

    def _internal(self, node: ast.AST, mod: str, *rest: str, member: str | None) -> None:
        if rest or mod not in self.package.modules and mod not in OPTIONAL:
            self.bad(node, f"import of {'.'.join([mod, *rest])}, which is not a file of the worker (I1)")
        elif mod in INTERNAL:
            allowed = INTERNAL[mod].get(self.name)
            if allowed is None or (member is not None and member not in allowed.split()):
                self.bad(node, f"{mod}.py is not for {self.name} to use{f' ({member})' if member else ''}")

    # ------------------------------------------------------------ names

    def _judge(self, node: ast.AST, renamed: bool = False, member: str | None = None, called: bool = False) -> None:
        """A dotted name, once, at its outermost node. renamed: a module may
        stand here, since its value goes to a followed name or nowhere; member:
        a literal that getattr and the like look up in it; called: it is what
        a call calls."""
        v = node
        while isinstance(v, ast.Attribute):
            self.seen.add(id(v))
            v = v.value
        self.seen.add(id(v))
        for q in sorted(self.package.resolve(self.module, node)):
            q = q if member is None else f"{q}.{member}"
            if q.startswith("@"):
                mod, *rest = q[1:].split(".")
                if not rest:
                    if not renamed:
                        self.bad(node, f"module {mod} used as a value (I2)")
                elif mod == "_pb" and len(rest) > 1 and rest[1].startswith("_"):
                    self.bad(node, f"use of {q[1:]}, an internal of protoc's output")
                elif mod == "_pb" and len(rest) == 1 and not renamed:
                    self.bad(node, f"module {rest[0]} used as a value (I2)")
                elif mod in INTERNAL and rest[0] not in INTERNAL[mod].get(self.name, "").split():
                    self.bad(node, f"use of {q[1:]}, which is not for {self.name}")
            elif _under(q, self.members):
                if q in CALLED_ONLY and not called and id(node) not in self.annotations:
                    self.bad(node, f"{q} outside a direct call: its arguments could not be checked")
            elif q.startswith(OPERATORS + ".") and q.split(".")[3] not in BANNED_OPERATORS:
                continue
            elif self.package.is_module(q):
                if not renamed:
                    self.bad(node, f"module {q} used as a value (I2)")
            else:
                self.bad(node, f"use of {q}, which is not in ALLOWED (I1/I2)")

    def _attr(self, node: ast.AST, attr: str) -> None:
        if attr.startswith("__") and attr not in DUNDERS:
            self.bad(node, f"access to {attr} (reflection)")
        elif attr in FRAMES:
            self.bad(node, f"access to {attr} (the interpreter's frames)")

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in NO_ALIAS and isinstance(node.ctx, ast.Load):
            self.bad(node, f"reference to {node.id} outside a direct call (I1/I2)")
        if node.id.startswith("__") and node.id.endswith("__") and node.id not in DUNDERS:
            self.bad(node, f"use of {node.id} (I1/I2)")
        if id(node) not in self.seen and isinstance(node.ctx, ast.Load):
            self._judge(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._attr(node, node.attr)
        if id(node) not in self.seen and _chain(node) is not None:
            self._judge(node)
        if not self.package.resolve(self.module, node):
            if node.attr in METHODS:
                self.bad(node, f".{node.attr}: writes a file by name, pickles, or formats through attribute lookups")
        self.generic_visit(node)

    def visit_MatchClass(self, node: ast.MatchClass) -> None:
        for attr in node.kwd_attrs:  # case C(attr=x) reads the attribute
            self._attr(node, attr)
            if attr in METHODS:
                self.bad(node, f"{attr} in a pattern: writes a file by name, pickles, or formats")
        self.generic_visit(node)

    def _renames(self, node) -> None:
        """A module may get a second name, if every target that takes it is a
        name that is followed: not an attribute, nor a name in a class body."""
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if node.value is not None and id(node) not in self.class_scope:
            named = [{id(v): v for _, v in _pairs(t, node.value)} for t in targets]
            for i, value in named[0].items():
                if all(i in n for n in named) and _chain(value) is not None:
                    self._judge(value, renamed=True)
        self.generic_visit(node)

    visit_Assign = visit_AnnAssign = _renames

    def visit_Compare(self, node: ast.Compare) -> None:
        # if drv is not None: an optional module, asked for by nothing else.
        if len(node.ops) == 1 and isinstance(node.ops[0], (ast.Is, ast.IsNot)) and _chain(node.left) is not None:
            self._judge(node.left, renamed=True)
        self.generic_visit(node)

    # ------------------------------------------------------------ calls

    def visit_Call(self, node: ast.Call) -> None:
        f = node.func
        if isinstance(f, ast.Name) and f.id in NO_ALIAS | BANNED_CALLS:
            self.seen.add(id(f))
            if f.id in BANNED_CALLS:
                self.bad(node, f"call to {f.id}() (I1/I2)")
            elif f.id == "open":
                mode = _arg(node, 1, "mode")
                if mode is not None and (_literal(mode) is None or set(_literal(mode)) & set("wax+")):
                    self.bad(node, "open() for writing: workers write only through fds passed by reflopd")
            else:
                name = _literal(node.args[1]) if len(node.args) > 1 else None
                if name is None:
                    self.bad(node, f"{f.id}() with a non-literal attribute name (I2)")
                else:
                    self._attr(node, name)
                    if name in METHODS:
                        self.bad(node, f"{f.id}() of {name}")
                    if _chain(node.args[0]) is not None:
                        self._judge(node.args[0], member=name)
            for child in (*node.args, *node.keywords):
                self.visit(child)
            return
        qs = self.package.resolve(self.module, f)
        if qs & CALLED_ONLY:
            self._judge(f, called=True)
        if "socket.socket" in qs and not any(k.arg == "fileno" and ast.unparse(k.value) != "None" for k in node.keywords):
            self.bad(node, "creating a new socket (only inherited fds may be wrapped)")
        if "ctypes.CDLL" in qs and not (node.args and isinstance(node.args[0], ast.Constant)
                                        and node.args[0].value is None):
            self.bad(node, "ctypes.CDLL of a library: only libc, as CDLL(None) (ADR-004)")
        self.generic_visit(node)


def _libc_uses(path: Path, tree: ast.Module, package: Package) -> list[str]:
    """In sandbox.py, libc is reached only as _libc().<name>, or through a
    local libc = _libc(), and only for the names of LIBC. _libc is a plain
    function of the file, and the only one that opens libc."""
    in_class = _class_scope(tree)
    ok = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}  # _libc itself is only called
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == "_libc" and not n.decorator_list and isinstance(n.body[-1], ast.Return):
            ok.add(id(n.body[-1].value))
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr in LIBC:
            ok.add(id(n.value))
        elif isinstance(n, ast.Assign) and [ast.unparse(t) for t in n.targets] == ["libc"] and id(n) not in in_class:
            ok.add(id(n.value))

    def opens(call: ast.Call) -> bool:
        return ast.unparse(call.func) == "_libc" or "ctypes.CDLL" in package.resolve(package.modules[path.stem], call.func)

    return [f"{path.name}:{n.lineno}: libc is used only for {', '.join(sorted(LIBC))} (ADR-004)"
            for n in ast.walk(tree)
            if id(n) not in ok and (isinstance(n, ast.Call) and opens(n)
                                    or isinstance(n, ast.Name) and n.id in ("libc", "_libc") and isinstance(n.ctx, ast.Load))]


def _protoc_output(path: Path, tree: ast.Module) -> list[str]:
    """A _pb file is what protoc writes: the imports of PB_IMPORTS and of
    other _pb files, the calls of PB_CALLS on literals, and options set on
    descriptors."""
    where = f"{path.parent.name}/{path.name}"
    out, inner = [], set()
    names = {"_sym_db"}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            for a in n.names:
                own = n.level == 1 and n.module is None and a.name.endswith("_pb2")
                if not own and (n.level or (n.module, a.name, a.asname) not in PB_IMPORTS):
                    out.append(f"{where}:{n.lineno}: import of {a.name} in protoc's output")
        elif isinstance(n, ast.Call):
            name = ast.unparse(n.func)
            if name == "_descriptor_pool.Default().AddSerializedFile":
                if len(n.args) != 1 or not isinstance(n.args[0], ast.Constant):
                    out.append(f"{where}:{n.lineno}: a descriptor that is not a literal")
            elif name not in PB_CALLS:
                out.append(f"{where}:{n.lineno}: call to {name} in protoc's output")
            inner.update(id(x) for x in ast.walk(n.func))
        elif isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
            pair = (ast.unparse(n.targets[0]), ast.unparse(n.value))
            if pair in PB_ASSIGNS or pair[0] == "DESCRIPTOR" and isinstance(n.value, ast.Call) \
                    and ast.unparse(n.value.func) == "_descriptor_pool.Default().AddSerializedFile":
                inner.add(id(n.targets[0]))
            else:
                out.append(f"{where}:{n.lineno}: assignment to {pair[0]} in protoc's output")
        elif isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load) and id(n) not in inner:
            out.append(f"{where}:{n.lineno}: {n.id} bound in protoc's output")
        elif isinstance(n, ast.Subscript) and not isinstance(n.ctx, ast.Load):
            out.append(f"{where}:{n.lineno}: assignment to {ast.unparse(n)} in protoc's output")
        elif isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store):
            base = n.value
            if not (n.attr in ("_loaded_options", "_serialized_options", "_serialized_start", "_serialized_end")
                    and (ast.unparse(base) == "DESCRIPTOR" or isinstance(base, ast.Subscript)
                         and ast.unparse(base.value) == "_globals" and _literal(base.slice) is not None)):
                out.append(f"{where}:{n.lineno}: assignment to {ast.unparse(n)} in protoc's output")
        elif isinstance(n, (ast.Name, ast.Attribute)) and isinstance(n.ctx, ast.Load) and id(n) not in inner:
            if ast.unparse(n) not in PB_NAMES | names:
                out.append(f"{where}:{n.lineno}: use of {ast.unparse(n)} in protoc's output")
            inner.update(id(x) for x in ast.walk(n))
        elif isinstance(n, ast.stmt) and not isinstance(n, (ast.Assign, ast.Expr, ast.If)):
            out.append(f"{where}:{n.lineno}: {type(n).__name__} statement in protoc's output")
    return out


def check(paths: list[Path]) -> list[str]:
    out: list[str] = []
    for root in paths:
        folder = root.parent if root.is_file() else root
        if folder.name == "_pb":
            for p in [root] if root.is_file() else sorted(root.glob("*.py")):
                out.extend(_protoc_output(p, ast.parse(p.read_text(), filename=str(p))))
            continue
        trees = {p.stem: ast.parse(p.read_text(), filename=str(p)) for p in sorted(folder.glob("*.py"))}
        package = Package(trees)
        for name, tree in trees.items():
            path = folder / f"{name}.py"
            if root.is_file() and path != root:
                continue
            out.extend(Checker(path, package).run(tree))
            if path.name in SCOPED:
                out.extend(_libc_uses(path, tree, package))
        if root.is_file():
            continue
        for p in sorted(folder.rglob("*")):
            rel = p.relative_to(folder).parts
            if p.is_dir() or "__pycache__" in rel or len(rel) == 1 and p.suffix == ".py":
                continue
            if len(rel) == 2 and rel[0] == "_pb" and p.suffix == ".py":
                out.extend(_protoc_output(p, ast.parse(p.read_text(), filename=str(p))))
            else:
                out.append(f"{'/'.join(rel)}: the worker is .py files in one directory, and _pb")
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
