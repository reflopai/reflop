# SPDX-License-Identifier: Apache-2.0
"""`reflop run` shim: CUDA autocast reaches the reflop device.

Regression: torch.autocast("cuda", float16) did nothing (outputs stayed
float32) and bfloat16 raised "Torch not compiled with CUDA enabled". The shim
patches torch globally, so it runs in a child process with no local CUDA.
The timeout catches the local-mode seeding deadlock.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SCRIPT = r"""
import json, warnings
import torch, torch.nn as nn
from reflop import shim

shim.install()
# Regression: in local mode the in-process worker's own reseed re-entered the
# shim's torch.cuda.manual_seed and deadlocked the first .cuda().
torch.manual_seed(0)
m =nn.Linear(8, 4).cuda()
x = torch.randn(2, 8).cuda()
r = {"bf16_supported": torch.cuda.is_bf16_supported()}
with torch.autocast("cuda", dtype=torch.float16):
    r["fp16"] = str(m(x).dtype)
    r["enabled"] = torch.is_autocast_enabled("cuda")
    r["enabled_legacy"] = torch.is_autocast_enabled()
    r["dtype"] = str(torch.get_autocast_dtype("cuda"))
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    y = m(x)
    r["bf16"] = str(y.dtype)
    r["loss"] = str(y.float().pow(2).mean().dtype)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
    with torch.cuda.amp.autocast():
        r["cuda_amp"] = str(m(x).dtype)
r["after"] = str(m(x).dtype)
r["enabled_after"] = torch.is_autocast_enabled("cuda")
with torch.autocast("cpu", dtype=torch.bfloat16):
    r["cpu"] = str(nn.Linear(8, 4)(torch.randn(2, 8)).dtype)
# Attention is one reflop.sdpa node (ADR-070), so it meets autocast in the
# client, not in the dispatcher's autocast kernel.
q = torch.randn(2, 3, 16, 8).cuda()
with torch.autocast("cuda", dtype=torch.bfloat16):
    r["sdpa"] = str(torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True).dtype)
# So is a recurrent layer (reflop.lstm, ADR-077).
rnn = nn.LSTM(8, 4).cuda()
with torch.autocast("cuda", dtype=torch.bfloat16):
    r["lstm"] = str(rnn(torch.randn(5, 2, 8).cuda())[0].dtype)
print(json.dumps(r))
"""


def test_cuda_autocast_runs_on_the_reflop_device():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "client/python"), str(ROOT / "server/worker")]),
               REFLOP_NO_KEYCHAIN="1", REFLOP_LOCAL="cpu", CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    r = json.loads(p.stdout.strip().splitlines()[-1])
    assert r == {
        "bf16_supported": True,  # the server CPU lists bfloat16
        "fp16": "torch.float16", "enabled": True, "enabled_legacy": True, "dtype": "torch.float16",
        "bf16": "torch.bfloat16", "loss": "torch.float32",
        "cuda_amp": "torch.float16",
        "after": "torch.float32", "enabled_after": False,
        "cpu": "torch.bfloat16",  # other device types are left alone
        "sdpa": "torch.bfloat16",
        "lstm": "torch.bfloat16",
    }


def _run_with_shim(tmp_path, extra_path, code, debug=False):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "REFLOP_DEBUG")}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "client/python/reflop/_shim"), str(extra_path)])
    env["REFLOP_SHIM"] = "1"
    if debug:
        env["REFLOP_DEBUG"] = "1"
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60,
                          cwd=tmp_path)


def test_shim_runs_the_sitecustomize_it_hides_and_is_quiet_without_reflop(tmp_path):
    """`reflop run` puts its own sitecustomize first on PYTHONPATH. It used to
    hide the distribution's (Debian's apport hook, conda, coverage) and print
    "shim not installed" in every Python the program started that lacks
    reflop (BUGS #105). Here reflop is not importable: only client/python's
    _shim directory is on the path."""
    other = tmp_path / "other"
    other.mkdir()
    (other / "sitecustomize.py").write_text("import os\nos.environ['OTHER_SITECUSTOMIZE'] = 'ran'\n")
    code = "import os, importlib.util; print(os.environ.get('OTHER_SITECUSTOMIZE'), importlib.util.find_spec('reflop'))"
    r = _run_with_shim(tmp_path, other, code)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["ran", "None"]
    assert r.stderr == ""
    # REFLOP_DEBUG still says why the shim is missing.
    r = _run_with_shim(tmp_path, other, code, debug=True)
    assert "shim not installed: No module named 'reflop'" in r.stderr


def test_a_failing_hidden_sitecustomize_is_reported_not_fatal(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "sitecustomize.py").write_text("raise RuntimeError('boom')\n")
    r = _run_with_shim(tmp_path, other, "print('main ran')")
    assert r.returncode == 0 and r.stdout.strip() == "main ran"
    assert "Error in sitecustomize" in r.stderr and "boom" in r.stderr


def _run_script(tmp_path, script, timeout=60):
    script_path = tmp_path / "probe.py"
    script_path.write_text(script)
    paths = [str(tmp_path), str(ROOT / "client/python"), str(ROOT / "server/worker")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths),
               REFLOP_NO_KEYCHAIN="1", REFLOP_LOCAL="cpu", CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([sys.executable, "-m", "reflop", "run", sys.executable, str(script_path)], env=env,
                       capture_output=True, text=True, timeout=timeout, cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    return p


def test_run_places_cuda_checkpoints_pins_loaders_and_reports_device_properties(tmp_path):
    """GH#316: torch.load(map_location="cuda"), DataLoader(pin_memory=True)
    and torch.cuda.get_device_properties() work under reflop run (ADR-156)."""
    _run_script(tmp_path, """
import collections, io

import torch
from reflop import ReflopError, session
from reflop._pb import graph_pb2 as gpb
from reflop.shim import MissingDevicePropertyError
from torch.utils.data import DataLoader

def rejects(call, *parts):
    try:
        call()
    except ReflopError as exc:
        for part in parts:
            assert part in str(exc), str(exc)
    else:
        raise AssertionError("expected ReflopError")

def saved(obj, tag=None):
    f = io.BytesIO()
    location_tag = torch.serialization.location_tag
    if tag:
        torch.serialization.location_tag = lambda storage: tag
    try:
        torch.save(obj, f)
    finally:
        torch.serialization.location_tag = location_tag
    f.seek(0)
    return f

class Wrapper(torch.Tensor):
    @staticmethod
    def __new__(cls, size):
        return torch.Tensor._make_wrapper_subclass(cls, size, dtype=torch.float32)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        raise NotImplementedError

# Spawned loader workers import this file: keep Batch importable and the
# work below the main guard.
class Batch:
    def __init__(self, items):
        self.x = torch.stack(items)
        self.pinned = False

    def pin_memory(self):
        self.x = self.x.pin_memory()
        self.pinned = True
        return self

if __name__ == "__main__":
    # CPU-only PyTorch builds lack this binding; placement must not need it.
    # Start the local worker first: it binds the name when it loads.
    torch.ones(1).cuda()
    if hasattr(torch._C, "_storage_Use_Count"):
        del torch._C._storage_Use_Count

    # Shared storage stays shared: an in-place write through one tensor shows in
    # its views, and one tensor saved twice loads as one object.
    base = torch.arange(12.0)
    weight = torch.nn.Parameter(torch.ones(2, 3))
    weight.no_decay = True
    model = torch.nn.Linear(3, 2)
    state = model.state_dict()
    checkpoint = {"state": state, "a": base, "b": base, "view": base[2:8].view(2, 3), "pair": (base[:2], 5),
                  "w": weight, "tied": weight}
    for load in (torch.load, torch.serialization.load):
        for location in ("cuda", "cuda:0", torch.device("cuda:0"), {"cpu": "cuda"}, {"cpu": "cuda:0"}):
            r = load(saved(checkpoint), map_location=location, weights_only=True)
            assert type(r["state"]) is collections.OrderedDict and hasattr(r["state"], "_metadata")
            assert r["state"]["weight"].device == torch.device("reflop:0")
            assert torch.equal(r["state"]["weight"].cpu(), state["weight"])
            assert r["a"] is r["b"] and r["w"] is r["tied"]
            assert isinstance(r["w"], torch.nn.Parameter) and r["w"].requires_grad and r["w"].no_decay
            assert r["view"].stride() == (3, 1) and r["pair"][1] == 5
            r["a"].add_(1)
            assert r["view"].cpu().tolist() == [[3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]
            assert r["pair"][0].cpu().tolist() == [1.0, 2.0]
    remote = torch.nn.Linear(3, 2).cuda()
    remote.load_state_dict(torch.load(saved(state), map_location="cuda", weights_only=True))
    assert torch.equal(remote.weight.cpu(), state["weight"])

    # A checkpoint saved on CUDA loads to reFLOP by default, as natively.
    cuda_saved = saved({"w": torch.ones(2)}, tag="cuda:0")
    assert torch.load(cuda_saved, weights_only=True)["w"].device == torch.device("reflop:0")
    cuda_saved.seek(0)
    assert torch.load(cuda_saved, map_location={"cuda:0": "cpu"}, weights_only=True)["w"].device.type == "cpu"
    cuda_saved.seek(0)
    rejects(lambda: torch.load(cuda_saved, map_location={"cuda:0": "cuda:1"}, weights_only=True), "only cuda:0")
    rejects(lambda: torch.load(saved(state), map_location="cuda:1"), "only cuda:0")
    for location in (None, "cpu", {"cpu": "cpu"}, {"cuda:0": "cuda:1"}, lambda storage, _: storage):
        assert torch.load(saved(state), map_location=location, weights_only=True)["weight"].device.type == "cpu"

    # A tensor the shim cannot reach shares storage with one it can: raise
    # rather than leave it on the CPU.
    class Box:
        pass

    shared = torch.arange(4.0)
    box = Box()
    box.t = shared[1:]
    rejects(lambda: torch.load(saved({"visible": shared, "box": box}), map_location="cuda", weights_only=False),
            'map_location="cpu"')
    box.t = shared
    rejects(lambda: torch.load(saved({"visible": shared, "box": box}), map_location="cuda", weights_only=False),
            'map_location="cpu"')
    q = torch.quantize_per_tensor(torch.ones(2), 0.5, 0, torch.qint8)
    rejects(lambda: torch.load(saved({"q": q}), map_location="cuda", weights_only=True), 'map_location="cpu"')

    # A dict without CUDA values still stages a saved CUDA location it
    # leaves unmapped.
    unmapped = torch.load(saved({"w": torch.ones(2)}, tag="cuda:0"), map_location={"cuda:1": "cpu"}, weights_only=True)
    assert unmapped["w"].device == torch.device("reflop:0")

    # Views are rebuilt on the CPU even when factories default to CUDA.
    torch.set_default_device("cuda")
    r = torch.load(saved({"a": base, "v": base[2:5]}), map_location="cuda", weights_only=True)
    torch.set_default_device(None)
    assert r["v"].device == torch.device("reflop:0") and r["v"].cpu().tolist() == [2.0, 3.0, 4.0]

    # A conjugate view keeps its value alone, but cannot stay a view of shared
    # storage on reFLOP.
    z = torch.tensor([1 + 2j, 3 - 1j])
    assert torch.load(saved({"c": z.conj()}), map_location="cuda", weights_only=True)["c"].cpu().tolist() == [1 - 2j, 3 + 1j]
    rejects(lambda: torch.load(saved({"z": z, "c": z.conj()}), map_location="cuda", weights_only=True), "conjugate")

    # torch.load hands TorchScript archives to torch.jit.load with the
    # caller's map_location. PyTorch 2.16 removed torch.jit.save and load.
    if hasattr(torch.jit, "save"):
        script = io.BytesIO()
        torch.jit.save(torch.jit.script(torch.nn.Linear(2, 1)), script)
        script.seek(0)
        assert isinstance(torch.load(script, map_location="cpu", weights_only=False), torch.jit.ScriptModule)
    else:
        assert not hasattr(torch.jit, "load")

    # An expanded tensor uploads its storage, not its logical size.
    e = torch.load(saved({"e": torch.ones(()).expand(3, 4)}), map_location="cuda", weights_only=True)["e"]
    assert e.device == torch.device("reflop:0") and e.stride() == (0, 0) and e.cpu().sum().item() == 12

    # Wrapper subclasses refuse a callable map_location; the default load
    # still works, as natively.
    w = torch.load(saved({"w": Wrapper((2,)), "t": torch.ones(1)}), weights_only=False)
    assert type(w["w"]) is Wrapper and w["t"].device.type == "cpu"

    # What cannot be placed with its sharing intact raises before any upload.
    sparse = saved({"s": torch.ones(2).to_sparse()})
    rejects(lambda: torch.load(sparse, map_location="cuda", weights_only=True), "sparse", 'map_location="cpu"')

    class Box:
        pass

    box = Box()
    box.t = torch.ones(1)
    rejects(lambda: torch.load(saved(box), map_location="cuda", weights_only=False), 'map_location="cpu"')

    # Pinned loaders yield the same batches from pageable memory; custom pin
    # hooks still run. An explicit pin outside a loader still raises.
    for workers in (0, 1):
        batch = next(iter(DataLoader([torch.ones(2)] * 4, batch_size=2, pin_memory=True, num_workers=workers)))
        assert batch.tolist() == [[1.0, 1.0], [1.0, 1.0]] and not batch.is_pinned()
        custom = next(iter(DataLoader([torch.ones(2)] * 2, batch_size=2, pin_memory=True, num_workers=workers,
                                      collate_fn=Batch)))
        assert custom.pinned and custom.x.cuda().cpu().tolist() == [[1.0, 1.0], [1.0, 1.0]]
    rejects(lambda: torch.ones(1).pin_memory(), "pin_memory")
    # Older PyTorch passes the loader's pin_memory_device to Tensor.pin_memory;
    # 2.10's is the current accelerator, reflop under the shim (GH#337).
    from reflop import _shim_load
    _shim_load._pinning.active = True
    cpu = torch.ones(1)
    assert cpu.pin_memory("cuda") is cpu and cpu.pin_memory("") is cpu and cpu.pin_memory("reflop") is cpu
    rejects(lambda: cpu.pin_memory("cuda:1"), "only cuda:0")
    _shim_load._pinning.active = False

    # Device properties come from the Owner's negotiated metadata.
    rejects(lambda: torch.cuda.get_device_properties(1), "only cuda:0")
    rejects(lambda: torch.cuda.get_device_properties(), "requires a CUDA Owner device")
    s = session.by_index(0)
    s.gdevice.CopyFrom(gpb.Device(kind=gpb.DEVICE_CUDA, index=0))
    s.caps.devices.add(device=s.gdevice, name="Owner GPU\\x1b[31m", total_memory_bytes=12 << 30,
                       compute_capability_major=12, compute_capability_minor=0, multi_processor_count=48,
                       warp_size=32, l2_cache_size=48 << 20, is_integrated=False)
    for device in (None, 0, "cuda", torch.device("cuda:0")):
        p = torch.cuda.get_device_properties(device)
        assert (p.name, p.major, p.minor, p.total_memory) == ("Owner GPU", 12, 0, 12 << 30)
        assert (p.multi_processor_count, p.warp_size, p.L2_cache_size, p.is_integrated) == (48, 32, 48 << 20, False)
    assert repr(p).startswith("_CudaDeviceProperties(name='Owner GPU', major=12, minor=0, total_memory=12288MB")
    assert not hasattr(p, "uuid") and getattr(p, "memory_bus_width", None) is None
    del s.caps.devices[-1]
    s.caps.devices.add(device=s.gdevice, name="Owner GPU", total_memory_bytes=1 << 30)
    p = torch.cuda.get_device_properties()
    assert "major" not in repr(p)
    for name in ("major", "minor", "multi_processor_count", "uuid", "pci_bus_id", "memory_bus_width"):
        try:
            getattr(p, name)
        except MissingDevicePropertyError as exc:
            assert isinstance(exc, AttributeError) and isinstance(exc, ReflopError) and name in str(exc)
        else:
            raise AssertionError(f"reported {name}")
""")


def test_run_leaves_dynamo_alone_until_the_first_compile(tmp_path):
    """Programs that never compile keep the plain shim: no Dynamo patches and
    no compile variant of the device mode (ADR-164)."""
    _run_script(tmp_path, """
import sys

import torch
from reflop import _shim_compile, shim

def add_one(x):
    return x + 1

def untouched():
    assert not _shim_compile._enabled
    assert shim._CudaToReflop.__torch_function__.__module__ == "reflop.shim"
    builder = sys.modules.get("torch._dynamo.variables.builder")
    assert builder is None or builder.VariableBuilder._wrap.__module__ == builder.__name__

assert "torch._dynamo" not in sys.modules
untouched()
assert torch.zeros(1, device="cuda").cpu().item() == 0
assert torch.compile(add_one, disable=True)(torch.ones(1, device="cuda")).cpu().item() == 2
assert torch.compile(disable=True)(add_one)(torch.ones(1)).item() == 2
untouched()
torch.compile(add_one)
assert _shim_compile._enabled
""")


def test_run_compiles_functions_on_the_cuda_device(tmp_path):
    """GH#316 W6 (ADR-164): torch.compile traces reFLOP tensors with Dynamo
    and runs the graph through reFLOP, for Inductor (the default) and the
    other backends. CPU-only graphs keep the requested backend."""
    p = _run_script(tmp_path, """
import torch
import reflop
from reflop import ReflopError
from torch._inductor.utils import run_and_get_code


def close(a, b):
    return torch.allclose(a.cpu(), b.cpu(), atol=1e-6)


# Factories alone, before anything opened the session.
@torch.compile
def make():
    return torch.ones(3, device="cuda") * 2

assert make().cpu().tolist() == [2.0, 2.0, 2.0]

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 1)).cuda()
x = torch.randn(32, 8, device="cuda")
t = torch.randn(32, 1).to("cuda")


def step(x, t):
    noise = torch.zeros(32, 1, device="cuda:0")
    return torch.nn.functional.mse_loss(model(x) + noise, t)


ref = step(x, t)
ref.backward()
ref_grad = model[0].weight.grad.clone()
for backend in ("inductor", "eager", "aot_eager"):
    torch._dynamo.reset()
    model.zero_grad()
    loss = torch.compile(step, backend=backend)(x, t)
    loss.backward()
    assert close(loss, ref) and close(model[0].weight.grad, ref_grad), backend

# Inductor generates code for a CPU-only graph and none for a reFLOP graph.
_, code = run_and_get_code(torch.compile(lambda a: a.sin() + 1), torch.ones(3))
assert code
_, code = run_and_get_code(torch.compile(lambda a: a.cos() + 1), torch.ones(3, device="cuda"))
assert not code

# Module compile, nn.Module.compile and torch.compiler.compile.
compiled = torch.compile(model)
assert close(compiled(x), model(x))
other = torch.nn.Linear(8, 1).cuda()
other.compile()
assert close(other(x), torch.nn.functional.linear(x, other.weight, other.bias))
assert close(torch.compiler.compile(step)(x, t), ref)


# A graph break runs the rest eagerly; fullgraph=True raises as natively.
def breaks(x):
    y = x * 2
    torch._dynamo.graph_break()
    return y + 1

assert close(torch.compile(breaks)(x), x * 2 + 1)
torch._dynamo.reset()  # Dynamo caches per code object, natively too
try:
    torch.compile(breaks, fullgraph=True)(x)
except torch._dynamo.exc.Unsupported:
    pass
else:
    raise AssertionError("fullgraph=True compiled a graph break")


# Data-dependent Python control flow breaks the graph at .item(), as natively.
@torch.compile
def branch(x):
    return x * 2 if x.sum().item() > 0 else x * 3

assert close(branch(torch.ones(2, device="cuda")), torch.full((2,), 2.0))
assert close(branch(-torch.ones(2, device="cuda")), torch.full((2,), -3.0))

# Recompiles for new shapes; dynamic=True.
f = torch.compile(lambda a: a.relu() + a.shape[0], dynamic=True)
for n in (2, 5):
    a = torch.randn(n, 4, device="cuda")
    assert close(f(a), a.relu() + n)

# In-place updates of inputs and module state, and a compiled optimizer step.
opt = torch.optim.SGD(model.parameters(), lr=0.1)
model.zero_grad()
step(x, t).backward()
expected = model[0].weight.detach() - 0.1 * model[0].weight.grad
torch.compile(opt.step)()
assert close(model[0].weight, expected)
buf = torch.zeros(3, device="cuda")
torch.compile(lambda b: b.add_(1))(buf)
assert buf.cpu().tolist() == [1.0, 1.0, 1.0]

# Moves, the default device and autocast inside the compiled function.
assert close(torch.compile(lambda a: a.to("cuda") + 1)(torch.zeros(2)), torch.ones(2))
assert close(torch.compile(lambda a: a.cuda() + 1)(torch.zeros(2)), torch.ones(2))
torch.set_default_device("cuda")
try:
    out = torch.compile(lambda: torch.ones(2) + 1)()
    assert out.device.type == "reflop" and out.cpu().tolist() == [2.0, 2.0]
finally:
    torch.set_default_device(None)
lin = torch.nn.Linear(8, 4).cuda()


def autocast_inside(a):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return lin(a)

assert torch.compile(autocast_inside)(x).dtype == torch.bfloat16
with torch.autocast("cuda", dtype=torch.float16):
    assert torch.compile(lambda a: lin(a))(x).dtype == torch.float16

# Dropout draws new values at every call.
drop = torch.compile(lambda a: torch.nn.functional.dropout(a, 0.5))
ones = torch.ones(1000, device="cuda")
assert not torch.equal(drop(ones).cpu(), drop(ones).cpu())

# Invalid ordinals raise the shim's error inside a compiled function too,
# also one that torch.device would wrap to 0.
for name in ("cuda:1", "cuda:256"):
    torch._dynamo.reset()
    try:
        torch.compile(lambda: torch.ones(1, device=name))()
    except ReflopError as exc:
        assert name in str(exc), str(exc)
    else:
        raise AssertionError(f"compiled {name}")

# Every reFLOP tensor is reflop:0 to Dynamo's guards: a tensor of another
# session must not reuse a graph traced in the CUDA device's session.
double = torch.compile(lambda a: a * 2)
assert close(double(torch.ones(3, device="cuda")), torch.full((3,), 2.0))
try:
    double(torch.ones(3, device=reflop.device(1, kind="cpu")))
except ReflopError as exc:
    assert "reflop:1" in str(exc), str(exc)
else:
    raise AssertionError("ran a session-0 graph on another session")

# Inductor's modes and options have no effect on a reFLOP graph.
ref = step(x, t)
for kw in ({"mode": "reduce-overhead"}, {"mode": "max-autotune"}, {"options": {"max_autotune": True}}):
    torch._dynamo.reset()
    assert close(torch.compile(step, **kw)(x, t), ref), kw
""", timeout=300)
    assert "Unexpected exception logging compilation metrics" not in p.stderr


def test_run_explains_unsupported_cuda_runtime_calls(tmp_path):
    p = _run_script(tmp_path, """
import os
from pathlib import Path

import torch
from reflop import ReflopError

def rejects(api, *args, **kwargs):
    obj = torch
    for name in api.split("."):
        obj = getattr(obj, name, None)
        if obj is None:
            return  # Optional on older PyTorch builds.
    try:
        obj(*args, **kwargs)
    except ReflopError as exc:
        assert api.split(".")[-1] in str(exc), (api, str(exc))
    else:
        raise AssertionError(f"{api} should raise a reFLOP error")

for api in (
    "cuda.memory_allocated", "cuda.memory.memory_allocated", "cuda.memory_summary",
    "cuda.host_memory_stats", "accelerator.memory_allocated",
    "cuda.current_blas_handle", "cuda.ipc_collect", "cuda.profiler.cudart", "cuda.nccl.unique_id",
    "cuda.tunable.mgpu_tune_gemm_in_file",
):
    rejects(api)

rejects("cuda.ExternalStream", 0)
rejects("cuda.get_stream_from_external", 0)
rejects("cuda.Event.from_ipc_handle", "cuda:0", b"")
rejects("cuda.CUDAPluggableAllocator", "no-library.so", "alloc", "free")
rejects("cuda.gds.GdsFile", "must-not-be-created", os.O_CREAT | os.O_RDWR)
assert not Path("must-not-be-created").exists()
rejects("cuda.jiterator._create_jit_fn", "")
rejects("cuda.FloatStorage", 1)
rejects("distributed.init_process_group", "cpu:gloo,cuda:nccl")
rejects("empty", 1, pin_memory=True)
rejects("empty", 1, pin_memory=True, device="cuda")
rejects("sparse_coo_tensor", [[0]], [1.0], (1,), device="cuda")
rejects("nested.nested_tensor", [[1.0]], device="cuda")
rejects("nested.as_nested_tensor", [torch.ones(1)], torch.float32, "cuda")
with torch.device("cuda"):
    rejects("sparse_coo_tensor", [[0]], [1.0], (1,))

assert torch.cuda.Stream is torch.cuda.streams.Stream
assert torch.cuda.Event is torch.cuda.streams.Event
if hasattr(torch.cuda, "MemPool"):
    assert torch.cuda.MemPool is torch.cuda.memory.MemPool
# The shim's torch.Stream and torch.Event still accept native objects (ADR-160).
assert isinstance(torch._C.Stream(device="cpu"), torch.Stream)
assert issubclass(torch._C.Event, torch.Event)
assert torch.cuda.is_current_stream_capturing() is False
assert torch.cuda.is_available()
assert not torch.cuda.is_initialized()
with torch.cuda.stream(None):
    torch.cuda.set_stream(None)

cpu = torch.ones(1, device="cpu")
assert torch.nn.parallel.scatter({"extra": None}, [0]) == [{"extra": None}]
assert torch.nn.parallel.gather([{"extra": None}], "cpu") == {"extra": None}
generator = torch.Generator(device="cpu")
assert generator.device == cpu.device
assert isinstance(generator, torch.Generator)
assert torch.from_dlpack(cpu).data_ptr() == cpu.data_ptr()
assert torch.sparse_coo_tensor([[0]], [1.0], (1,), device="cpu").to_dense().item() == 1
with torch.device("cpu"):
    assert torch.nested.as_nested_tensor([cpu], torch.float32, "cpu").device == cpu.device
with torch.device("meta"):
    assert torch.sparse_coo_tensor([[0]], [1.0], (1,)).device.type == "meta"
assert torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) is not None

remote = cpu.cuda()
assert remote.cpu().item() == 1
rejects("from_dlpack", remote)
rejects("nested.as_nested_tensor", [remote])
for call in (cpu.pin_memory, remote.data_ptr, remote.__dlpack__, remote.__dlpack_device__):
    try:
        call()
    except ReflopError:
        pass
    else:
        raise AssertionError(f"{call} should raise a reFLOP error")
# Green contexts are the worker's (ADR-170): a CPU Owner has none. Last: it opens the session.
assert torch.cuda.GreenContext is torch.cuda.green_contexts.GreenContext
try:
    torch.cuda.GreenContext.create(num_sms=1)
except ReflopError as exc:
    assert "needs a CUDA device" in str(exc), str(exc)
else:
    raise AssertionError("a CPU session has no green contexts")
""")
    assert "Exception ignored" not in p.stderr


def test_run_owner_allowed_and_allocator_calls(tmp_path):
    """W7a (ADR-167): whole-GPU memory, telemetry and sleep name the Owner's
    setting when it is off; the memory fraction and the caching switch are
    the session's own. The in-process session here is on the CPU."""
    _run_script(tmp_path, """
import torch
from reflop import ReflopError

def says(call, *parts):
    try:
        call()
    except ReflopError as exc:
        for part in parts:
            assert part in str(exc), str(exc)
    else:
        raise AssertionError("should raise a reFLOP error")

says(torch.cuda.mem_get_info, "torch.cuda.mem_get_info", "reflopd allow", "gpu-info")
says(torch.cuda.memory.mem_get_info, "has not allowed for you")
if hasattr(torch.accelerator, "get_memory_info"):
    says(torch.accelerator.get_memory_info, "torch.accelerator.get_memory_info", "gpu-info")
for name in ("utilization", "temperature", "power_draw", "clock_rate", "memory_usage", "device_memory_used"):
    if hasattr(torch.cuda, name):
        says(getattr(torch.cuda, name), f"torch.cuda.{name}", "gpu-info")
says(lambda: torch.cuda._sleep(10), "torch.cuda._sleep", "reflopd allow", "sleep")
for bad, err in ((1.5, RuntimeError), (1 << 70, ValueError)):
    try:
        torch.cuda._sleep(bad)
    except err:
        pass
    else:
        raise AssertionError(bad)

assert torch.cuda.get_per_process_memory_fraction() == 1.0
assert torch.cuda.memory.get_per_process_memory_fraction(0) == 1.0
assert torch._C._cuda_cudaCachingAllocator_is_enabled()
try:
    torch.cuda.set_per_process_memory_fraction(1.5)  # PyTorch's own check
except ValueError:
    pass
else:
    raise AssertionError("fraction 1.5")
says(lambda: torch.cuda.set_per_process_memory_fraction(0.5), "needs a CUDA device")
says(lambda: torch.cuda.caching_allocator_enable(False), "needs a CUDA device")
assert torch.cuda.get_per_process_memory_fraction() == 1.0
assert torch._C._cuda_cudaCachingAllocator_is_enabled()
""")


def test_run_allocator_history_and_pools(tmp_path):
    """W7c (ADR-169): the allocator history, snapshots and memory pools act
    on the session's worker, so a CPU session says it has no CUDA device;
    arguments are checked as PyTorch checks them; the calls that take
    native pointers or allocator state stay unsupported by policy, without
    naming an Owner setting."""
    _run_script(tmp_path, """
import torch
from reflop import ReflopError

def says(call, *parts, absent=()):
    try:
        call()
    except ReflopError as exc:
        for part in parts:
            assert part in str(exc), str(exc)
        for part in absent:
            assert part not in str(exc), str(exc)
    else:
        raise AssertionError("should raise a reFLOP error")

says(torch.cuda.memory._record_memory_history, "_record_memory_history", "needs a CUDA device")
says(torch.cuda.memory._snapshot, "needs a CUDA device")
says(torch.cuda.memory_snapshot, "needs a CUDA device")
says(torch.cuda.MemPool, "torch.cuda.MemPool", "needs a CUDA device")
assert torch.cuda.MemPool is torch.cuda.memory.MemPool
try:
    torch.cuda.memory._record_memory_history("bogus")
except RuntimeError as exc:
    assert "expected state" in str(exc)
else:
    raise AssertionError("bad enabled")
assert torch._C._cuda_isHistoryEnabled() is False
torch.cuda.memory._set_memory_metadata("step")
assert torch.cuda.memory._get_memory_metadata() == "step"
alloc = torch._C._cuda_getAllocator()
says(lambda: torch.cuda.MemPool(allocator=object()), "custom allocator")
torch._C._cuda_attach_out_of_memory_observer(lambda *a: None)

for name, args in (("_cuda_getCheckpointState", (0, (0, 0))), ("_cuda_setCheckpointPoolState", (0, None, [], [])),
                   ("_cuda_checkPoolLiveAllocations", (0, (0, 0), set())), ("_cuda_annotateMemory", (0, "x")),
                   ("_cuda_allocationTraceback", (0,)), ("_cuda_CUDAAllocator_AllocatorState", ())):
    fn = getattr(torch._C, name, None)
    if fn is not None:
        says(lambda: fn(*args), name, "unsupported under reflop run", absent=("reflopd allow",))
if hasattr(torch.cuda.memory, "_allocation_traceback"):
    says(lambda: torch.cuda.memory._allocation_traceback(0), "_cuda_allocationTraceback")
""")


def test_run_device_setup_and_ordinal_rejection(tmp_path):
    _run_script(tmp_path, """
import torch
import reflop
from reflop import session
from reflop._pb import graph_pb2 as gpb

assert torch.cuda.current_device() == 0
assert torch.cuda.device_count() == 1
assert not torch.cuda.is_initialized()
torch.set_default_device("cuda:0")
assert torch.get_default_device() == torch.device("reflop:0")
assert not torch.cuda.is_initialized()
torch.set_default_device(None)
for device in (0, torch.device("cuda"), "cuda:0", -1):
    torch.cuda.set_device(device)
    with torch.cuda.device(device):
        assert torch.cuda.current_device() == 0
with torch.cuda.device_of(torch.ones(1)):
    assert torch.cuda.current_device() == 0

for bad in (
    lambda: torch.empty(1, device="cuda:1"),
    lambda: torch.empty(1, device="cuda:256"),
    lambda: torch.nn.Linear(1, 1).cuda(device=1),
    lambda: torch.nn.Linear(1, 1).to(torch.device("cuda:1")),
    lambda: torch.ones(1).cuda(device=1),
    lambda: torch.ones(1).to("cuda:1"),
    lambda: torch.cuda.synchronize(device=1),
    lambda: torch.cuda.set_device(1),
    lambda: torch.cuda.get_device_name(1),
    lambda: torch.cuda.get_device_capability(1),
    lambda: torch.set_default_device("cuda:1"),
    lambda: torch.cuda.can_device_access_peer(0, 1),
    lambda: torch._C._cuda_canDeviceAccessPeer(1, 0),
):
    try:
        bad()
    except reflop.ReflopError as e:
        assert "only cuda:0" in str(e)
    else:
        raise AssertionError("accepted an invalid ordinal")
assert not torch.cuda.is_initialized()
assert torch.cuda.can_device_access_peer(0, 0) is False
assert torch._C._cuda_canDeviceAccessPeer(0, 0) is False

assert torch.cuda.init() is None
assert torch.cuda.is_initialized()
assert torch.cuda.get_device_name() == "CPU"
try:
    torch.cuda.get_device_capability()
except reflop.ReflopError as e:
    assert "requires a CUDA Owner device" in str(e)
else:
    raise AssertionError("invented CUDA compute capability for a CPU")
x = torch.ones(1).cuda()
with torch.cuda.device_of(x):
    assert torch.cuda.current_device() == 0
assert x.device == torch.device("reflop:0")
assert torch.cuda.synchronize(torch.device("cuda:0")) is None

# Use negotiated device metadata with a nonzero physical ordinal. The shim
# must select the full device key, not the first row of the same kind.
s = session.by_index(0)
s.gdevice.CopyFrom(gpb.Device(kind=gpb.DEVICE_CUDA, index=2))
s.caps.devices.add(device=gpb.Device(kind=gpb.DEVICE_CUDA, index=1), name="Other GPU")
s.caps.devices.add(device=s.gdevice, name="Owner GPU\\x1b[31m", compute_capability_major=12,
                   compute_capability_minor=0, dtypes=[gpb.DTYPE_FLOAT32])
assert torch.cuda.get_device_name(0) == "Owner GPU"
assert torch.cuda.get_device_capability("cuda") == (12, 0)
assert torch.accelerator.get_device_capability("cuda:0") == {"supported_dtypes": {torch.float32}}

reflop.close()
assert not torch.cuda.is_initialized()
""")


def test_run_threaded_factories_transfers_and_default_device(tmp_path):
    _run_script(tmp_path, """
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import torch

barrier = Barrier(4)
def call(i):
    assert torch.get_default_device().type == "cpu"
    barrier.wait()
    factory = torch.zeros(2, device=torch.device("cuda"))
    transfer = torch.full((2,), i).to("cuda:0")
    assert factory.device == transfer.device == torch.device("reflop:0")
    return (factory + transfer).cpu().tolist()

with ThreadPoolExecutor(4) as pool:
    assert list(pool.map(call, range(4))) == [[i, i] for i in range(4)]
torch.set_default_device("cuda")
assert torch.get_default_device() == torch.device("reflop:0")
assert torch.ones(2).device == torch.get_default_device()
assert torch.ones(2, device="cpu").device.type == "cpu"
with torch.device("cpu"):
    assert torch.ones(2).device.type == "cpu"
assert torch.ones(2).device.type == "reflop"
with ThreadPoolExecutor(1) as pool:
    assert pool.submit(torch.get_default_device).result().type == "cpu"
torch.set_default_device(None)
assert torch.get_default_device().type == torch.ones(1).device.type == "cpu"
""")


def test_run_rng_aliases_and_amp_state(tmp_path):
    _run_script(tmp_path, """
import torch

torch.cuda.random.manual_seed(-1)
assert not torch.cuda.is_initialized()

def draw():
    return torch.rand(16, device="cuda").cpu()
expected = draw()
assert torch.cuda.initial_seed() == 2**64 - 1
torch.cuda.random.manual_seed_all(-1)
assert torch.equal(draw(), expected)
for alias in (torch.cuda.seed, torch.cuda.seed_all, torch.cuda.random.seed, torch.cuda.random.seed_all):
    previous = torch.cuda.initial_seed()
    alias()
    effective = torch.cuda.random.initial_seed()
    assert effective != previous
    if hasattr(torch.accelerator, "random"):  # PyTorch 2.14 and newer
        assert torch.accelerator.random.initial_seed("cuda:0") == effective
    fresh = draw()
    torch.cuda.manual_seed(effective)
    assert torch.equal(draw(), fresh)
torch.manual_seed(-3)
assert torch.cuda.initial_seed() == 2**64 - 3

torch.set_autocast_dtype("cpu", torch.bfloat16)
torch.set_autocast_dtype("cuda", torch.float16)
torch.set_autocast_enabled("cuda", True)
assert torch.get_autocast_gpu_dtype() is torch.float16
assert torch.is_autocast_enabled("cuda")
assert not torch.is_autocast_enabled("cpu")
x = torch.ones(2, 2, device="cuda")
assert (x @ x).dtype is torch.float16
torch.set_autocast_gpu_dtype(torch.bfloat16)
assert torch.get_autocast_dtype("cuda") is torch.bfloat16
assert (x @ x).dtype is torch.bfloat16
torch.set_autocast_enabled(False)
assert not torch.is_autocast_enabled()
assert (x @ x).dtype is torch.float32
""")


def test_run_data_parallel_feature_probes_and_cpu_file_mapping(tmp_path):
    _run_script(tmp_path, """
from pathlib import Path
import struct

import torch
import reflop
from torch.cuda import gds, nccl

assert torch.backends.cuda.is_built() == (torch.version.cuda is not None or torch.version.hip is not None)
assert not torch.distributed.is_nccl_available()
assert not gds.is_available()
vector = torch.ones(2, device="cuda")
assert not nccl.is_available([vector])

class Add(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(2))
    def forward(self, batch, *, extra):
        assert batch["x"].device == extra[0].device == self.weight.device
        return batch["x"] * self.weight + extra[0]

inner = Add()
model = torch.nn.DataParallel(inner, device_ids=[0], output_device="cuda:0")
assert model.module is inner
assert list(model.state_dict()) == ["module.weight"]
x = torch.tensor([[2., 3.]], requires_grad=True)
y = model({"x": x}, extra=[torch.ones(1, 2)])
assert y.device == torch.device("reflop:0")
assert y.cpu().tolist() == [[3., 4.]]
y.sum().backward()
assert x.grad.tolist() == [[1., 1.]]
assert inner.weight.grad.cpu().tolist() == [2., 3.]
try:
    torch.nn.DataParallel(Add(), device_ids=[0, 1])
except reflop.ReflopError as e:
    assert "single device" in str(e)
else:
    raise AssertionError("accepted multiple devices")

path = Path("mapping.bin")
path.write_bytes(struct.pack("=ii", 2, 3))
tensor = torch.from_file(str(path), shared=True, size=2, dtype=torch.int32, device="cpu")
tensor.add_(1)
assert struct.unpack("=ii", path.read_bytes()) == (3, 4)
assert torch.from_file(str(path), size=2, dtype=torch.int32).tolist() == [3, 4]
try:
    torch.from_file(str(path), device="cuda")
except reflop.ReflopError as e:
    assert "local CPU tensor" in str(e)
else:
    raise AssertionError("accepted remote file mapping")
""")


def test_run_without_optional_accelerator_apis(tmp_path):
    # The shim chains the Guest's sitecustomize before installing. Model
    # a PyTorch build which provides the accelerator module but lacks these
    # newer APIs, without removing them from the pytest process.
    (tmp_path / "sitecustomize.py").write_text(
        "import torch\n"
        "for name in ('get_device_capability', 'random'):\n"
        "    if hasattr(torch.accelerator, name):\n"
        "        delattr(torch.accelerator, name)\n"
    )
    _run_script(tmp_path, """
import torch
assert not hasattr(torch.accelerator, "get_device_capability")
assert not hasattr(torch.accelerator, "random")
assert torch.cuda.current_device() == 0
torch.set_default_device("cuda")
assert torch.ones(1).device.type == "reflop"
torch.set_default_device(None)
model = torch.nn.DataParallel(torch.nn.Linear(1, 1))
assert model(torch.ones(1, 1)).device.type == "reflop"
""")


_NO_CUDA_LIBRARIES = (
    # A CPU build of PyTorch, as on a macOS Guest: no NVTX library and no
    # CUDA runtime module. Modelled without removing them from pytest.
    "import torch, torch.cuda.nvtx as nvtx\n"
    "class _NVTXStub:\n"
    "    rangePushA = rangePop = markA = staticmethod(lambda *a: (_ for _ in ()).throw(RuntimeError('stub')))\n"
    "nvtx._NVTXStub = _NVTXStub\n"
    "nvtx._nvtx = _NVTXStub()\n"
    "torch.cuda._cudart = None\n"
)

_BINDINGS = """
import os
import torch
import reflop

C = torch._C
compiled = torch.cuda._is_compiled()
assert (C._cuda_getDevice(), C._cuda_getDeviceCount()) == (0, 1)
assert C._cuda_exchangeDevice(0) == 0 and C._cuda_maybeExchangeDevice(0) == 0
assert C._cuda_exchangeDevice(-1) == -1 and C._cuda_maybeExchangeDevice(-1) == -1
assert C._cuda_isInBadFork() is False
assert C._cuda_hasPrimaryContext(0) is False and not torch.cuda.is_initialized()
# Nothing to clear on the worker (ADR-161), and like native it opens nothing.
assert C._cuda_clearCublasWorkspaces() is None and not torch.cuda.is_initialized()
C._cuda_setDevice(0)
C._cuda_synchronize()
for bad in (lambda: C._cuda_setDevice(1), lambda: C._cuda_exchangeDevice(1), lambda: C._cuda_hasPrimaryContext(1)):
    try:
        bad()
    except reflop.ReflopError as e:
        assert "only cuda:0" in str(e)
    else:
        raise AssertionError("accepted an invalid ordinal")
torch.cuda._lazy_init()
assert torch.cuda.is_initialized() and C._cuda_hasPrimaryContext(0) is True
assert torch.cuda._is_compiled() is compiled  # the build, not the new bindings

# NVTX without a profiler attached, the only case a Guest can have.
assert torch.cuda.nvtx.range_push("step") == -2 and torch.cuda.nvtx.range_pop() == -2
handle = torch.cuda.nvtx.range_start("load")
assert handle == 0 and torch.cuda.nvtx.range_end(handle) is None
assert torch.cuda.nvtx.mark("here") is None
with torch.cuda.nvtx.range("epoch {}", 1):
    pass

torch.cuda.check_error(0)
torch.cuda.profiler.check_error(0)
for check in (torch.cuda.check_error, torch.cuda.profiler.check_error):
    try:
        check(2)
    except torch.cuda.CudaError as e:
        assert isinstance(e, RuntimeError) and str(e).endswith("(2)"), str(e)
    else:
        raise AssertionError("check_error accepted a failure code")

# A child forked with the session open must not use the parent's connection.
x = torch.ones(2, device="cuda")
pid = os.fork()
if pid == 0:
    ok = C._cuda_isInBadFork() and not torch.cuda.is_initialized() and not C._cuda_hasPrimaryContext(0)
    for call in (lambda: torch.ones(1, device="cuda"), torch.cuda.init, torch.cuda._lazy_init,
                 torch.cuda.synchronize, C._cuda_synchronize):
        try:
            call()
            ok = False
        except RuntimeError as e:
            ok = ok and "forked subprocess" in str(e)
    os._exit(0 if ok else 3)
assert os.waitpid(pid, 0)[1] == 0
assert x.sum().item() == 2
"""


def test_run_private_bindings_nvtx_and_cuda_errors(tmp_path):
    """GH#316: the private CUDA bindings, initialization and fork state, NVTX
    and the CUDA status helpers behave as on one CUDA device (ADR-157)."""
    p = _run_script(tmp_path, _BINDINGS)
    assert "Exception ignored" not in p.stderr


def test_run_nvtx_and_cuda_errors_without_cuda_libraries(tmp_path):
    (tmp_path / "sitecustomize.py").write_text(_NO_CUDA_LIBRARIES)
    _run_script(tmp_path, """
import torch
assert torch.cuda.nvtx.range_push("step") == -2 and torch.cuda.nvtx.range_pop() == -2
assert torch.cuda.nvtx.range_start("a") == 0 and torch.cuda.nvtx.mark("b") is None
try:
    torch.cuda.nvtx.range_push(1)
except TypeError:
    pass
else:
    raise AssertionError("NVTX accepted a non-str message")
torch.cuda.check_error(0)
try:
    torch.cuda.check_error(700)
except torch.cuda.CudaError as e:
    assert str(e).endswith("(700)") and "CUDA runtime error" in str(e)
else:
    raise AssertionError("check_error accepted a failure code")
assert str(torch.cuda.CudaError(0)) == "no error (0)"
""")


def test_run_legacy_cuda_tensor_types(tmp_path):
    _run_script(tmp_path, """
import warnings
import torch
import reflop

T = torch.cuda.FloatTensor
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    a = T(2, 3)
assert any("no longer recommended" in str(w.message) for w in seen)
assert a.shape == (2, 3) and a.dtype == torch.float32 and a.device.type == "reflop"
assert T().shape == (0,) and T(torch.Size([4])).shape == (4,)
assert T([1, 2]).tolist() == [1.0, 2.0] and T((3,)).shape == (1,)
assert torch.cuda.LongTensor([1, 2]).dtype == torch.int64
assert torch.cuda.HalfTensor(2, device="cuda:0").dtype == torch.float16
assert torch.cuda.ByteTensor(1, device=0).dtype == torch.uint8
x = torch.ones(3, device="cuda", requires_grad=True)
alias = T(x)
assert alias is not x and alias.requires_grad
assert isinstance(x, T) and isinstance(a, torch.cuda.FloatTensor)
assert not isinstance(x, torch.cuda.HalfTensor) and not isinstance(torch.ones(1), T)
assert T.dtype == torch.float32 and T.is_cuda and repr(T) == "<class 'torch.cuda.FloatTensor'>"

for bad, err in ((lambda: T(2, device="cpu"), RuntimeError), (lambda: T(2, device="cuda:1"), reflop.ReflopError),
                 (lambda: T(2.5), TypeError), (lambda: T(torch.ones(1, device="cuda", dtype=torch.long)), TypeError),
                 (lambda: T([1], [2]), TypeError)):
    try:
        bad()
    except err:
        pass
    else:
        raise AssertionError("accepted a bad legacy constructor call")

h = torch.ones(2).type(torch.cuda.HalfTensor)
assert h.device.type == "reflop" and h.dtype == torch.float16
assert x.type("torch.cuda.DoubleTensor").dtype == torch.float64
assert x.type(T) is x and x.type("torch.cuda.FloatTensor") is x
assert x.type(torch.FloatTensor).device.type == "cpu"
assert torch.ones(1).type() == "torch.FloatTensor"

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    torch.set_default_tensor_type(torch.cuda.DoubleTensor)
    z = torch.zeros(2)
    assert (z.device.type, z.dtype) == ("reflop", torch.float64)
    torch.set_default_tensor_type("torch.cuda.FloatTensor")
    assert torch.zeros(1).dtype == torch.float32 and torch.zeros(1).device.type == "reflop"
    p = torch.nn.Parameter(torch.Tensor(2, 3))  # old model code: the default type's device
    assert (p.device.type, p.dtype, p.shape) == ("reflop", torch.float32, (2, 3))
    assert torch.Tensor([1, 2]).device.type == "reflop" and torch.Tensor().shape == (0,)
    torch.set_default_tensor_type(torch.FloatTensor)
    z = torch.zeros(2)
    assert (z.device.type, z.dtype) == ("cpu", torch.float32)
    assert torch.Tensor(2).device.type == "cpu"

    # A default device the program chose stays when the default type changes.
    torch.set_default_tensor_type(torch.cuda.FloatTensor)
    torch.set_default_device("cuda")
    torch.set_default_tensor_type(torch.FloatTensor)
    assert torch.zeros(1).device.type == "reflop" and torch.Tensor(1).device.type == "cpu"
    torch.set_default_device("cpu")
    torch.set_default_tensor_type(torch.cuda.FloatTensor)
    assert torch.zeros(1).device.type == "cpu" and torch.Tensor(1).device.type == "reflop"
    torch.set_default_tensor_type(torch.FloatTensor)
    torch.set_default_device(None)

    class Sub(torch.Tensor):
        pass

    assert type(Sub(2)) is Sub
    try:
        torch.set_default_tensor_type(torch.cuda.LongTensor)
    except TypeError:
        pass
    else:
        raise AssertionError("accepted an integer default tensor type")
""")


def test_run_single_device_parallel_data_movement(tmp_path):
    """torch.cuda.comm and torch.nn.parallel on one device keep PyTorch's
    results there: broadcast returns the input, scatter returns views,
    gather copies, replicate shares parameter data."""
    _run_script(tmp_path, """
import warnings
import torch
import reflop
from torch.cuda import comm as cuda_comm
from torch.nn.parallel import comm

assert cuda_comm.broadcast is comm.broadcast
t = torch.arange(6.0, device="cuda").reshape(3, 2)
assert comm.broadcast(t, [0])[0] is t and comm.broadcast(t, ["cuda:0"])[0] is t
cpu = torch.arange(4.0)
b = comm.broadcast(cpu, [0])[0]
assert b.device.type == "reflop" and b.cpu().tolist() == cpu.tolist()
c = torch.arange(3, device="cuda")
out = comm.broadcast_coalesced([t, c], [0])
assert out[0][0] is t and out[0][1] is c

chunks = comm.scatter(t, [0])
assert isinstance(chunks, tuple) and chunks[0].shape == (3, 2)
chunks[0].add_(1)  # a view: writes reach t
assert t[0, 0].item() == 1
assert comm.scatter(t, [0], chunk_sizes=[3])[0].shape == (3, 2)
assert comm.scatter(torch.ones(2, 2), [0])[0].device.type == "reflop"

g = comm.gather([t], 0, 0)
assert g is not t and torch.equal(g.cpu(), t.cpu())
assert comm.gather([t, t], 1, 0).shape == (3, 4)
assert comm.gather([t], 0, "cpu").device.type == "cpu"
with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
    assert comm.gather([t], 0, -1).device.type == "cpu"

o = torch.empty(3, 2, device="cuda")
assert comm.broadcast(t, out=[o])[0] is o and torch.equal(o.cpu(), t.cpu())
o2 = torch.empty(3, 2, device="cuda")
assert comm.scatter(t, out=[o2])[0] is o2 and torch.equal(o2.cpu(), t.cpu())
o3 = torch.empty(3, 2)
assert comm.gather([t], out=o3) is o3 and torch.equal(o3, t.cpu())
assert comm.reduce_add([t]) is t
assert torch.equal(comm.reduce_add_coalesced([[t, c]])[0].cpu(), t.cpu())

for bad in (lambda: comm.broadcast(t, [1]), lambda: comm.scatter(t, [0, 1]), lambda: comm.gather([t], 0, 1),
            lambda: comm.broadcast_coalesced([t], [0, 1])):
    try:
        bad()
    except reflop.ReflopError as e:
        assert "only cuda:0" in str(e)
    else:
        raise AssertionError("accepted a second device")

m = torch.nn.Linear(2, 2).cuda()
replica = torch.nn.parallel.replicate(m, [0])[0]
assert replica is not m and replica.weight.grad_fn is not None
x = torch.randn(4, 2, device="cuda", requires_grad=True)
scattered = torch.nn.parallel.scatter(x, [0])
assert scattered[0].grad_fn is not None
assert torch.nn.parallel.scatter(torch.randn(4, 2), [0])[0].device.type == "reflop"
y = torch.nn.parallel.gather([replica(scattered[0])], 0)
y.sum().backward()
assert m.weight.grad is not None and x.grad.shape == (4, 2)
""")


def test_run_sync_debug_mode(tmp_path):
    """torch.cuda.set_sync_debug_mode reports the ops that wait for the
    server, where native PyTorch reports a GPU synchronization (ADR-157)."""
    _run_script(tmp_path, """
import warnings
import torch
import reflop

x = torch.arange(6.0, device="cuda")
assert torch.cuda.get_sync_debug_mode() == 0
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    torch.cuda.set_sync_debug_mode("error")
assert any("prototype feature" in str(w.message) for w in seen)
assert torch.cuda.get_sync_debug_mode() == 2
mask = x > 2
syncs = {
    "item": lambda: x[0].item(), "bool": lambda: bool(x[1] > 0), "float": lambda: float(x[0]),
    "cpu": lambda: x.cpu(), "tolist": lambda: x.tolist(), "repr": lambda: repr(x),
    "copy to cpu": lambda: torch.empty(6).copy_(x), "nonzero": lambda: x.nonzero(),
    "mask": lambda: x[mask], "masked_select": lambda: torch.masked_select(x, mask),
    "unique": lambda: torch.unique(x), "allclose": lambda: torch.allclose(x, x),
}
for name, call in syncs.items():
    try:
        call()
    except RuntimeError as e:
        assert str(e) == "called a synchronizing CUDA operation", (name, str(e))
    else:
        raise AssertionError(f"{name} did not report a synchronization")
quiet = {
    "sum": lambda: x.sum(), "any": lambda: x.any(), "equal": lambda: torch.equal(x, x),
    "synchronize": torch.cuda.synchronize, "non_blocking": lambda: x.to("cpu", non_blocking=True),
    "int index": lambda: x[torch.tensor([0, 1], device="cuda")], "upload": lambda: torch.ones(2).cuda(),
}
for name, call in quiet.items():
    call()

torch.cuda.set_sync_debug_mode(1)
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    assert x[2].item() == 2
assert [str(w.message) for w in seen] == ["called a synchronizing CUDA operation"]
torch.cuda.set_sync_debug_mode("default")
with warnings.catch_warnings():
    warnings.simplefilter("error")
    assert x[3].item() == 3
for bad, msg in (("loud", "`default`, `warn`, `error`"), (3, "0,1,2")):
    try:
        torch.cuda.set_sync_debug_mode(bad)
    except RuntimeError as e:
        assert msg in str(e)
    else:
        raise AssertionError("accepted an invalid debug mode")
assert torch._C._cuda_get_sync_debug_mode() == 0
""")


def test_run_build_probes_answer_for_the_owner(tmp_path):
    """The CUDA build probes report the worker's build: its cuDNN, NCCL and
    CUDA targets. A CPU device has none; an Owner that does not report it
    (older reflopd) leaves PyTorch's own answer."""
    _run_script(tmp_path, """
import torch
import reflop
from reflop import session
from reflop._pb import capabilities_pb2 as kpb
from reflop._pb import graph_pb2 as gpb

# The local worker is a CPU: no CUDA build.
assert torch.backends.cudnn.is_available() is False and torch.backends.cudnn.version() is None
assert torch.backends.cuda.is_flash_attention_available() is False
assert torch.cuda.get_arch_list() == [] and torch.cuda.get_gencode_flags() == ""
assert torch._C._cuda_getArchFlags() is None and torch._C._cuda_getCompiledVersion() == 0
assert torch._C._cuda_getHipblasltVersion() is None
assert torch.backends.cudnn.is_acceptable(torch.ones(1, device="cuda")) is False
try:
    torch.cuda.nccl.version()
except reflop.ReflopError as e:
    assert "no NCCL" in str(e)
else:
    raise AssertionError("invented an NCCL version")

s = session.by_index(0)
s.gdevice.CopyFrom(gpb.Device(kind=gpb.DEVICE_CUDA, index=0))
info = s.caps.devices.add(device=s.gdevice, name="Owner GPU", compute_capability_major=12)
info.cuda_build.CopyFrom(kpb.CudaBuild(compiled_cuda_version=13020, arch_flags="sm_80 sm_120",
                                       cudnn_version=92600, flash_attention=True,
                                       nccl_version=(2 << 32) | (30 << 16) | 7))
assert torch.backends.cudnn.is_available() is True and torch.backends.cudnn.version() == 92600
assert torch.backends.cuda.is_flash_attention_available() is True
assert torch.cuda.get_arch_list() == ["sm_80", "sm_120"]
assert torch.cuda.get_gencode_flags() == ("-gencode compute=compute_80,code=sm_80 "
                                          "-gencode compute=compute_120,code=sm_120")
assert torch._C._cuda_getArchFlags() == "sm_80 sm_120" and torch._C._cuda_getCompiledVersion() == 13020
assert torch.cuda.nccl.version() == (2, 30, 7)
assert torch._C._cuda_getHipblasltVersion() is None
x = torch.ones(1, device="cuda")
assert torch.backends.cudnn.is_acceptable(x) and not torch.backends.cudnn.is_acceptable(x.long())
torch.backends.cudnn.enabled = False
assert not torch.backends.cudnn.is_acceptable(x)
torch.backends.cudnn.enabled = True
info.cuda_build.nccl_version_suffix = "rc1"
assert torch.cuda.nccl.version() == (2, 30, 7, "rc1")
info.cuda_build.arch_flags = "gfx90a:sramecc+:xnack- gfx942"
assert torch.cuda.get_arch_list() == ["gfx90a:sramecc+:xnack-", "gfx942"]
info.cuda_build.arch_flags = "sm_80; rm -rf"
try:
    torch.cuda.get_arch_list()
except reflop.ReflopError:
    pass
else:
    raise AssertionError("accepted an invalid architecture list")

info.ClearField("cuda_build")  # an older Owner: PyTorch's own answers
for probe in (torch.backends.cudnn.is_available, torch.backends.cuda.is_flash_attention_available,
              torch.cuda.get_arch_list):
    assert probe() == probe.__wrapped__()
""")


def test_run_rng_state_resets_and_cache(tmp_path):
    """GH#316: torch.cuda's RNG state, allocator resets, empty_cache and
    get_allocator_backend work on the logical device's session worker
    (ADR-158). The allocator statistics still raise."""
    _run_script(tmp_path, """
import warnings
import torch
import reflop
from reflop import session

# Before a session: nothing to reset or empty, and no session opens.
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
assert not torch.cuda.is_initialized()

torch.cuda.manual_seed(5)
x = torch.rand(32, device="cuda")
s = torch.cuda.get_rng_state()
assert s.dtype == torch.uint8 and s.device.type == "cpu" and torch.cuda.initial_seed() == 5
a = torch.rand(4, device="cuda").cpu()
torch.cuda.set_rng_state(s)
assert torch.equal(torch.rand(4, device="cuda").cpu(), a)
states = torch.cuda.get_rng_state_all()
assert len(states) == 1 and torch.equal(states[0], torch.cuda.random.get_rng_state("cuda:0"))
b = torch.rand(4, device="cuda").cpu()
torch.cuda.random.set_rng_state_all(states)
assert torch.equal(torch.rand(4, device="cuda").cpu(), b)
if hasattr(torch.accelerator, "random"):  # PyTorch 2.14 and newer
    assert torch.equal(torch.accelerator.random.get_rng_state("cuda"), torch.cuda.get_rng_state())
    assert len(torch.accelerator.random.get_rng_state_all()) == 1
for bad, err in ((lambda: torch.cuda.get_rng_state(1), reflop.ReflopError),
                 (lambda: torch.cuda.set_rng_state(s, "cuda:1"), reflop.ReflopError),
                 (lambda: torch.cuda.set_rng_state(torch.ones(4)), TypeError),
                 (lambda: torch.cuda._get_rng_state_offset(), RuntimeError)):  # a CPU generator has none
    try:
        bad()
    except err:
        pass
    else:
        raise AssertionError("accepted a bad RNG call")

torch.cuda.reset_peak_memory_stats()
torch.cuda.memory.reset_accumulated_memory_stats("cuda:0")
torch.cuda.reset_peak_host_memory_stats()
torch.cuda.reset_accumulated_host_memory_stats()
with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
    torch.cuda.reset_max_memory_allocated()
    torch.cuda.reset_max_memory_cached()
torch.cuda.empty_cache()
torch.cuda.memory.empty_cache()
torch._C._cuda_emptyCache()
try:
    torch.cuda.reset_peak_memory_stats(1)
except reflop.ReflopError:
    pass
else:
    raise AssertionError("accepted cuda:1")
for api in (torch.cuda.memory_allocated, torch.cuda.memory_stats, torch.cuda.memory_summary,
            torch.cuda.get_allocator_backend):  # statistics raise; a CPU device has no backend
    try:
        api()
    except reflop.ReflopError:
        pass
    else:
        raise AssertionError(f"{api.__name__} should raise")
assert x.sum().item() > 0

# An Owner without SessionRuntime (older reflopd).
sess = session.by_index(0)
caps = [c for c in sess.caps.capabilities if c != "session_runtime"]
del sess.caps.capabilities[:]
sess.caps.capabilities.extend(caps)
torch.cuda.reset_peak_memory_stats()
torch.cuda.empty_cache()
try:
    torch.cuda.get_rng_state()
except reflop.ReflopError as e:
    assert "reflopd 0.8.6" in str(e)
else:
    raise AssertionError("an older Owner gave an RNG state")
""")


def test_run_streams_and_events(tmp_path):
    """GH#316: torch.cuda streams and events work on the logical device
    (ADR-160). Every stream's work runs in submission order on the worker, so
    a program that orders its streams gets native results; timing events are
    recorded by the worker."""
    _run_script(tmp_path, """
import gc, threading
import torch
import reflop
from reflop import _session_state, session

def raises(call, err, *parts):
    try:
        call()
    except err as e:
        assert all(p in str(e) for p in parts), str(e)
    else:
        raise AssertionError(f"{call} should raise {err.__name__}")

# Streams need no session.
s = torch.cuda.Stream()
high = torch.cuda.Stream(priority=-10)
assert not torch.cuda.is_initialized()
assert isinstance(s, torch.cuda.Stream) and isinstance(s, torch.Stream)
assert torch.cuda.Stream is torch.cuda.streams.Stream and torch.cuda.Event is torch.cuda.streams.Event
assert s.device == torch.device("cuda", 0) and s.priority == 0 and high.priority == -3
assert torch.cuda.Stream(priority=7).priority == 0
assert torch.cuda.Stream.priority_range() == (0, -3)
assert s != high and s == torch.cuda.Stream(stream_id=s.stream_id, device_index=0, device_type=1)
assert hash(s) == hash(torch.cuda.Stream(stream_id=s.stream_id, device_index=0, device_type=1))
assert torch.cuda.current_stream() == torch.cuda.default_stream() and torch.cuda.default_stream().stream_id == 0
raises(lambda: torch.cuda.Stream("cuda:1"), reflop.ReflopError, "cuda:0")
raises(lambda: torch.cuda.current_stream(1), reflop.ReflopError, "cuda:0")
raises(lambda: s.cuda_stream, reflop.ReflopError, "cuda_stream")

# The current stream is per thread, set by stream(), set_stream and the
# accelerator API, and restored on exit.
seen = []
with torch.cuda.stream(s):
    assert torch.cuda.current_stream() == s and torch.accelerator.current_stream() == s
    t = threading.Thread(target=lambda: seen.append(torch.cuda.current_stream().stream_id))
    t.start(); t.join()
    with high:
        assert torch.cuda.current_stream() == high
    assert torch.cuda.current_stream() == s
assert seen == [0] and torch.cuda.current_stream().stream_id == 0
torch.accelerator.set_stream(high)
assert torch.cuda.current_stream() == high
torch.cuda.set_stream(torch.cuda.default_stream())

# A side-stream producer and a default-stream consumer, ordered the native way.
x = torch.randn(64, 64, device="cuda")
side = torch.cuda.Stream()
side.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(side):
    y = x @ x
    done = side.record_event()
torch.cuda.current_stream().wait_event(done)
y.record_stream(torch.cuda.current_stream())
z = y + 1
assert torch.allclose(z.cpu(), x.cpu() @ x.cpu() + 1, atol=1e-4)
raises(lambda: y.record_stream(3), TypeError)

# Events: query sends queued work, so polling ends; synchronize waits.
e = torch.cuda.Event()
assert e.query() and e.device is None and repr(e) == "<torch.cuda.Event uninitialized>"
e.synchronize()
w = x * 3
e.record()
assert e.device == torch.device("cuda", 0)
while not e.query():
    pass
e.synchronize()
assert torch.equal(w.cpu(), x.cpu() * 3)
assert s.query()
s.synchronize()
raises(e.ipc_handle, reflop.ReflopError, "ipc_handle")
raises(lambda: torch.cuda.Event(enable_timing=True, interprocess=True).record(), RuntimeError)

# Timing events: the worker's clock, between the work recorded between them.
start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
raises(lambda: start.elapsed_time(end), ValueError, "recorded")
start.record()
for _ in range(10):
    x = x @ x / 64
end.record()
end.synchronize()
assert start.elapsed_time(end) > 0
raises(lambda: e.elapsed_time(end), ValueError, "enable_timing")
raises(lambda: start.elapsed_time(e), ValueError, "enable_timing")

# The generic classes give the same objects for the reFLOP device.
assert type(torch.Stream(device="cuda")) is torch.cuda.Stream
assert type(torch.Event(device="cuda", enable_timing=True)) is torch.cuda.Event
assert type(torch.Stream(device="cpu")) is torch._C.Stream
assert isinstance(torch._C.Event(device="cpu"), torch.Event)
raises(lambda: torch.Stream(device="cuda:1"), reflop.ReflopError, "cuda:0")
raises(lambda: torch.Event(device="cuda:1"), reflop.ReflopError, "cuda:0")
for bad in (lambda: torch.Stream(device=1), lambda: torch.Event(device=1), lambda: torch.cuda.Stream(1),
            lambda: torch.accelerator.current_stream(1)):
    raises(bad, reflop.ReflopError, "cuda:0")
assert type(torch.Stream(device=0)) is torch.cuda.Stream
assert type(torch.Stream(stream_id=0, device_index=0, device_type=0)) is torch._C.Stream  # PyTorch's id form
assert torch.accelerator.current_stream(0) == torch.cuda.default_stream()

# An event's point is fixed by the flush that sends its work: later work
# does not move it.
sess = session.by_index(0)
q = x * 5
marked = torch.cuda.Event()
marked.record()
assert marked._mark.queued
sess.flush()
pinned = marked._mark.futs
assert not marked._mark.queued
later = q + 1
sess.flush()
marked.synchronize()
assert marked.query() and marked._mark.futs is pinned
marked.synchronize()

# Dropped timing events are freed with the next event request.
table = sess.timing_events
before = table.sent_frees
tmp = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
for ev in tmp:
    ev.record()
del tmp, ev
gc.collect()
start.record()
assert table.sent_frees == before + 3 and not table.freed

# A flush that raises an earlier error before a timing record keeps the
# dropped events' ids for the next request.
dropped = torch.cuda.Event(enable_timing=True)
dropped.record()
del dropped
gc.collect()
assert len(table.freed) == 1
sess.async_error = RuntimeError("an earlier request failed")
raises(start.record, RuntimeError, "earlier request")
assert len(table.freed) == 1
start.record()
assert not table.freed

# A guarded replay whose guards have not answered does not hold up an
# event recorded before it, and query() never waits for one.
import concurrent.futures, types
done_mark = torch.cuda.Event()
done_mark.record()
done_mark.synchronize()
assert done_mark.query()
q2 = x * 2  # ops wait for guards in flight: queue this one before the stand-in below
queued_mark = torch.cuda.Event()
queued_mark.record()
pending = concurrent.futures.Future()
sess.guarded.append(types.SimpleNamespace(fut=types.SimpleNamespace(reflop_guards=pending)))
assert done_mark.query()
done_mark.synchronize()
assert not queued_mark.query()  # sending its work would wait for the guard
sess.guarded.clear()
queued_mark.synchronize()
assert queued_mark.query()

# A replay before a mark that passed its guards no longer ties the mark to
# replays sent after it.
passed = concurrent.futures.Future()
passed.set_result(None)
passed.reflop_guards = passed
sess.guarded.append(types.SimpleNamespace(fut=passed))
older = torch.cuda.Event()
older.record()
assert older._mark.guards
later_guard = concurrent.futures.Future()
later_guard.reflop_guards = concurrent.futures.Future()
sess.guarded.append(types.SimpleNamespace(fut=later_guard))
assert older.query() and not older._mark.guards
older.synchronize()
sess.guarded.clear()

# A session holds a bounded number of timing events.
_session_state.EVENTS_MAX = table.next - 1 - table.sent_frees
raises(lambda: torch.cuda.Event(enable_timing=True).record(), reflop.ReflopError, "at most")

# An Owner without timing events (reflopd before 0.8.8): the error names
# the version; other streams and events keep working.
caps = [c for c in sess.caps.capabilities if c != "session_events"]
del sess.caps.capabilities[:]
sess.caps.capabilities.extend(caps)
raises(lambda: torch.cuda.Event(enable_timing=True).record(), reflop.ReflopError, "reflopd 0.8.8")
plain = torch.cuda.Event()
plain.record()
plain.synchronize()
""")


def test_run_adam_step_asks_the_logical_stream_whether_it_captures(tmp_path):
    """torch 2.15's optimizers call torch.accelerator.current_stream()
    .is_capturing() in every step(). On the logical stream it reached native
    CUDA, so Adam.step() failed under reflop run (ADR-162)."""
    _run_script(tmp_path, """
import torch

m = torch.nn.Linear(4, 2).cuda()
before = m.weight.cpu().clone()
opt = torch.optim.Adam(m.parameters(), lr=0.1)
m(torch.ones(3, 4, device="cuda")).sum().backward()
opt.step()
assert not torch.equal(m.weight.cpu(), before)
assert torch.accelerator.current_stream().is_capturing() is False
assert torch.cuda.Stream().is_capturing() is False
""")


def test_run_cuda_graph_capture_and_replay(tmp_path):
    """GH#316: torch.cuda.CUDAGraph and torch.cuda.graph (ADR-162). A
    capture records and runs nothing; each replay is one execute that reads
    the tensors the graph reads as they are then and writes every tensor the
    capture wrote."""
    _run_script(tmp_path, """
import gc, threading, warnings
import torch
import reflop

def raises(call, err, part=""):
    try:
        call()
    except err as e:
        assert part in str(e), str(e)
    else:
        raise AssertionError(f"{call} should raise {err.__name__}")

torch.manual_seed(0)
x = torch.randn(4, 3, device="cuda")
w = torch.randn(3, 2, device="cuda")
w0 = w.cpu()
g = torch.cuda.CUDAGraph()
assert isinstance(g, torch.cuda.CUDAGraph) and torch.cuda.graphs.CUDAGraph is torch.cuda.CUDAGraph
assert not torch.cuda.is_current_stream_capturing()
with torch.cuda.graph(g):
    assert torch.cuda.is_current_stream_capturing() and torch._C._cuda_isCurrentStreamCapturing()
    assert torch.cuda.current_stream().is_capturing()
    assert not torch.cuda.default_stream().is_capturing()
    y = x @ w + 1
    w.add_(1)
assert not torch.cuda.is_current_stream_capturing()
# Capturing ran nothing: w kept its value and the static output is zeros.
assert torch.equal(w.cpu(), w0) and torch.equal(y.cpu(), torch.zeros(4, 2))
g.replay()
assert torch.allclose(y.cpu(), x.cpu() @ w0 + 1) and torch.allclose(w.cpu(), w0 + 1)
x.copy_(torch.ones(4, 3))  # from the CPU: x gets a new server handle
g.replay()
assert torch.allclose(y.cpu(), torch.ones(4, 3) @ (w0 + 1) + 1) and torch.allclose(w.cpu(), w0 + 2)
t = threading.Thread(target=g.replay)
t.start(); t.join()
assert torch.allclose(w.cpu(), w0 + 3)

# A lazily zero tensor made before the capture is read, not re-zeroed, by replays.
sx = torch.zeros(3, device="cuda")
acc = torch.zeros(3, device="cuda")
g1 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g1):
    out = sx * 2
    acc.copy_(out + 1)
assert acc.cpu().tolist() == [0, 0, 0]
sx.copy_(torch.tensor([1.0, 2.0, 3.0]))
g1.replay()
assert out.cpu().tolist() == [2, 4, 6] and acc.cpu().tolist() == [3, 5, 7]

# A CPU tensor uploaded inside the capture is a constant; a tensor dropped
# inside it stays alive for the graph.
t = torch.full((3,), 2.0, device="cuda")
g2 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g2):
    tmp = t * 2
    out2 = tmp + torch.tensor([1.0, 2.0, 3.0], device="cuda")
    del tmp
del t
g2.replay()
assert out2.cpu().tolist() == [5, 6, 7]

# Random ops draw new values at every replay.
z = torch.ones(1000, device="cuda")
g3 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g3):
    r = torch.nn.functional.dropout(z, 0.5)
g3.replay(); r1 = r.cpu().clone(); g3.replay()
assert not torch.equal(r1, r.cpu())

# Host reads and waits raise, as natively; the capture then fails and
# leaves every tensor as it was.
p = torch.ones(2, device="cuda")
g4 = torch.cuda.CUDAGraph()
try:
    with torch.cuda.graph(g4):
        p.add_(10)
        p.sum().item()
except reflop.ReflopError as e:
    assert "operation not permitted when stream is capturing" in str(e)
else:
    raise AssertionError("a read inside a capture was accepted")
assert p.cpu().tolist() == [1, 1] and not torch.cuda.is_current_stream_capturing()
raises(g4.replay, RuntimeError, "without a preceding successful capture")
g5 = torch.cuda.CUDAGraph()
g5.capture_begin()
raises(torch.cuda.synchronize, reflop.ReflopError, "cannot wait")
raises(g5.capture_end, reflop.ReflopError, "the capture failed")
try:
    with torch.cuda.graph(g5):
        p.add_(1)
        raise KeyError("inside")
except KeyError:
    pass
assert p.cpu().tolist() == [1, 1]

# One capture at a time; it ends on the stream it began on.
g6, g7 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
g6.capture_begin()
raises(g7.capture_begin, RuntimeError, "Another CUDA graph capture")
with torch.cuda.stream(torch.cuda.Stream()):
    raises(g6.capture_end, RuntimeError, "same stream")
q = p + 1
g6.capture_end()
raises(g6.capture_begin, RuntimeError, "already owns")
g6.replay()
assert q.cpu().tolist() == [2, 2]
g6.reset()
with torch.cuda.graph(g6):
    q2 = p + 2
g6.replay()
assert q2.cpu().tolist() == [3, 3]
raises(lambda: g6.capture_begin(capture_error_mode="nope"), RuntimeError, "Unknown capture error mode")

# A reflop.capture step cannot replay inside a capture.
step = reflop.capture(lambda a: a * 2)
for _ in range(3):
    step(p)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    try:
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            step(p)
    except reflop.ReflopError as e:
        assert "reflop.capture" in str(e)
    else:
        raise AssertionError("a reflop.capture replay ran inside a CUDA graph capture")
assert step(p).cpu().tolist() == [2, 2]

# An empty capture warns, as natively; replaying it does nothing.
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    g8 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g8):
        pass
    g8.replay()
assert any("The CUDA Graph is empty" in str(c.message) for c in caught)

# A graph replayed inside another capture would run at once: refused.
try:
    with torch.cuda.graph(torch.cuda.CUDAGraph()):
        g6.replay()
except reflop.ReflopError as e:
    assert "inside a CUDA graph capture" in str(e)
else:
    raise AssertionError("a graph replay ran inside a capture")
assert q2.cpu().tolist() == [3, 3]

# An empty-capture warning turned into an error leaves a finished graph.
g10 = torch.cuda.CUDAGraph()
with warnings.catch_warnings():
    warnings.simplefilter("error", UserWarning)
    g10.capture_begin()
    raises(g10.capture_end_pre, UserWarning, "empty")
g10.instantiate(); g10.replay()

# A flush that began before the capture (here, the session's own method,
# which an earlier frame still runs) does not run the captured work.
from reflop import session as rsession
sess = rsession.by_index(0)
g11 = torch.cuda.CUDAGraph()
g11.capture_begin()
p.add_(5)
raises(lambda: rsession.Session.flush(sess), reflop.ReflopError, "cannot wait")
g11._abort()
assert p.cpu().tolist() == [1, 1]

# A cleanup failure while a capture unwinds keeps the error raised inside it
# and leaves the graph reusable.
g12 = torch.cuda.CUDAGraph()
send = rsession.Session._send_frees
calls = []
def broken(self, keep=None):
    calls.append(keep)
    raise ConnectionError("cleanup")
try:
    with torch.cuda.graph(g12):
        rsession.Session._send_frees = broken
        raise KeyError("inside")
except KeyError:
    pass
finally:
    rsession.Session._send_frees = send
assert calls and g12._state == "empty" and not torch.cuda.is_current_stream_capturing()
with torch.cuda.graph(g12):
    r12 = p + 7
g12.replay()
assert r12.cpu().tolist() == [8, 8]

# A lazily zero tensor made before the capture and read inside it stays a
# readable zero tensor afterwards.
lz = torch.empty(3, device="cuda")  # valueless until used: reads as zeros
g13 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g13):
    lo = lz + 1
assert lz.cpu().tolist() == [0, 0, 0]
g13.replay()
assert lo.cpu().tolist() == [1, 1, 1]

# A first replay that fails on the worker stores its outputs again next time.
src = torch.arange(4.0, device="cuda")
idx = torch.zeros(1, dtype=torch.long, device="cuda")
g14 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g14):
    picked = src[idx]
idx.fill_(10)
g14.replay()
try:
    picked.cpu()
except reflop.ReflopError as e:
    assert "index" in str(e).lower(), str(e)
else:
    raise AssertionError("an out-of-bounds index was accepted")
try:
    torch.cuda.synchronize()  # the failed execute is also reported once at the next wait, if not yet
except reflop.ReflopError:
    pass
idx.fill_(2)
g14.replay()
assert picked.cpu().tolist() == [2.0]

# An event recorded inside a capture is not tied to the requests sent before it.
ev = torch.cuda.Event()
g15 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g15):
    w15 = p * 4
    ev.record()
assert ev._mark.queued  # not tied to the requests sent before the capture
g15.replay()
ev.synchronize()  # waits for the work queued since, which now includes the replay
assert ev.query() and w15.cpu().tolist() == [4, 4]

# A global-mode capture ends on the thread that began it.
g16 = torch.cuda.CUDAGraph()
g16.capture_begin()
errors = []
def end_elsewhere():
    try:
        g16.capture_end()
    except RuntimeError as e:
        errors.append(str(e))
t = threading.Thread(target=end_elsewhere)
t.start(); t.join()
assert errors and "thread that began it" in errors[0]
g16.capture_end()

# The built graph must fit the Owner's max_nodes.
limit = sess.limits.max_nodes
sess.limits.max_nodes = 3
g17 = torch.cuda.CUDAGraph()
g17.capture_begin()
chain = p
for _ in range(5):
    chain = chain + 1
raises(g17.capture_end, reflop.ReflopError, "more than 3 operations")
sess.limits.max_nodes = limit
assert g17._state == "empty" and p.cpu().tolist() == [1, 1]

# A graph dropped while it captures ends its capture.
def abandon():
    torch.cuda.CUDAGraph().capture_begin()
abandon()
gc.collect()
assert not torch.cuda.is_current_stream_capturing() and p.cpu().tolist() == [1, 1]

# keep_graph=True: instantiate() registers it, or the first replay does.
g9 = torch.cuda.CUDAGraph(keep_graph=True)
with torch.cuda.graph(g9):
    k = p * 3
assert not g9._has_graph_exec
g9.replay()
assert g9._has_graph_exec and k.cpu().tolist() == [3, 3]

# torch.accelerator.Graph (PyTorch 2.12 and newer) with a stream context.
if hasattr(torch.accelerator, "Graph"):
    v = torch.zeros(2, device="cuda")
    ag = torch.accelerator.Graph()
    with torch.cuda.Stream(), ag:
        v += 1
    ag.replay(); ag.replay()
    assert v.cpu().tolist() == [2, 2]
raises(g.raw_cuda_graph, reflop.ReflopError, "raw_cuda_graph")
raises(g.raw_cuda_graph_exec, reflop.ReflopError, "raw_cuda_graph_exec")
raises(lambda: g.register_generator_state(torch.Generator()), RuntimeError, "'cuda' device type")
g.register_generator_state(torch.Generator(device="cuda"))  # replays advance it on the worker (ADR-171)
""")


def test_run_cuda_graph_training_matches_native(tmp_path):
    """A whole training step captured once (capturable Adam) and replayed,
    and make_graphed_callables, give the numbers native CPU PyTorch gives."""
    _run_script(tmp_path, """
import copy
import torch
import torch.nn as nn

def make():
    torch.manual_seed(1)
    return nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))

torch.manual_seed(0)
data = [(torch.randn(5, 8), torch.randn(5, 4)) for _ in range(6)]
ref = make()
opt = torch.optim.Adam(ref.parameters(), lr=0.1)
for xb, yb in data:
    opt.zero_grad(set_to_none=True)
    ref_loss = nn.functional.mse_loss(ref(xb), yb)  # before this step's update, as the static loss
    ref_loss.backward()
    opt.step()

model = make().cuda()
opt = torch.optim.Adam(model.parameters(), lr=0.1, capturable=True)
sx, sy = data[0][0].cuda(), data[0][1].cuda()
for xb, yb in data[:3]:
    sx.copy_(xb); sy.copy_(yb)
    opt.zero_grad(set_to_none=True)
    nn.functional.mse_loss(model(sx), sy).backward()
    opt.step()
g = torch.cuda.CUDAGraph()
opt.zero_grad(set_to_none=True)
with torch.cuda.graph(g):
    loss = nn.functional.mse_loss(model(sx), sy)
    loss.backward()
    opt.step()
for xb, yb in data[3:]:
    sx.copy_(xb); sy.copy_(yb)
    g.replay()
for a, b in zip(model.parameters(), ref.parameters()):
    assert torch.allclose(a.cpu(), b, atol=1e-5), (a.cpu() - b).abs().max()
# The static loss is the last replay's, computed before that replay's update.
assert torch.allclose(loss.cpu(), ref_loss.detach(), atol=1e-5), (loss.cpu(), ref_loss)

# make_graphed_callables: forward and backward graphs, the inputs copied in.
torch.manual_seed(2)
m1 = nn.Linear(8, 8)
m2 = copy.deepcopy(m1)
graphed = torch.cuda.make_graphed_callables(m1.cuda(), (torch.randn(3, 8, device="cuda", requires_grad=True),))
for _ in range(2):
    # As natively, .grad may alias the backward graph's static output:
    # reset it every step (set_to_none), as PyTorch's docs do.
    m1.zero_grad(set_to_none=True)
    m2.zero_grad(set_to_none=True)
    x = torch.randn(3, 8, requires_grad=True)
    xc = x.detach().cuda().requires_grad_()
    out = graphed(xc)
    out.sum().backward()
    native = m2(x)
    native.sum().backward()
    assert torch.allclose(out.cpu(), native, atol=1e-5)
    assert torch.allclose(xc.grad.cpu(), x.grad, atol=1e-5)
    assert torch.allclose(m1.weight.grad.cpu(), m2.weight.grad, atol=1e-5)
fn = torch.cuda.make_graphed_callables(lambda a: a.sin(), (torch.randn(4, device="cuda", requires_grad=True),))
a = torch.randn(4, device="cuda", requires_grad=True)
fn(a).sum().backward()
assert torch.allclose(a.grad.cpu(), a.detach().cpu().cos(), atol=1e-6)
""")


def test_run_cuda_graph_hooks_pools_debug_and_annotations(tmp_path):
    """Graph lifecycle hooks fire in native order; pools are tokens; debug
    data describes the Guest's own reFLOP graph; annotations behave as
    natively without cuda-bindings (ADR-162)."""
    _run_script(tmp_path, """
import gc, gzip, json
import torch

events = []
# Global hooks and annotations are absent from older PyTorch (the client supports 2.10 and newer).
GLOBAL = hasattr(torch.cuda.graphs, "register_graph_capture_start_hook")
handles = [] if not GLOBAL else [
    torch.cuda.graphs.register_graph_capture_start_hook(lambda g: events.append("global capture start")),
    torch.cuda.graphs.register_graph_capture_end_hook(lambda g: events.append("global capture end")),
    torch.cuda.graphs.register_graph_instantiate_hook(lambda g: events.append("global instantiate")),
    torch.cuda.graphs.register_graph_replay_start_hook(lambda g: events.append("global replay start")),
    torch.cuda.graphs.register_graph_replay_end_hook(lambda g: events.append("global replay end")),
    torch.cuda.graphs.register_graph_destroy_hook(lambda ids: events.append(("global destroy", ids))),
]
g = torch.cuda.CUDAGraph(keep_graph=True)
g.register_capture_start_hook(lambda gr: events.append("capture start"))
g.register_capture_end_hook(lambda gr: (events.append("capture end"), gr.debug_dump("hook.dot")))
g.register_post_instantiate_hook(lambda gr: events.append("instantiate"))
g.register_replay_start_hook(lambda gr: events.append("replay start"))
g.register_replay_end_hook(lambda gr: events.append("replay end"))
g.register_destroy_callback(lambda: events.append("destroy"), synchronize_before_release=True)
kept = object()
g.retain_object(kept)
pool = torch.cuda.graph_pool_handle()
a = torch.ones(4, device="cuda")
with torch.cuda.graph(g, pool=pool):
    b = (a * 3).relu()
g.instantiate()
g.replay()
assert b.cpu().tolist() == [3, 3, 3, 3]
assert g.pool() == pool and g.pools() == [pool] and torch.cuda.graph_pool_handle() != pool
g.debug_dump("g.dot")
dot = open("g.dot").read()
assert dot.startswith("digraph") and "aten.mul.Tensor" in dot and "aten.relu.default" in dot
assert "aten.mul.Tensor" in open("hook.dot").read()
data = g.get_graph_data()
names = [n["kernel_name"] for n in data["nodes"]]
assert names == ["aten.mul.Tensor", "aten.relu.default"], names
assert data["edges"] == [{"from": 0, "to": 1, "from_port": 0, "to_port": 0, "type": 0}]
assert data["nodes"][1]["dependencies"] == [0] and data["nodes"][0]["dependents"] == [1]
assert data["nodes"][0]["grid_dim"] is None and data["exec_graph_id"] == data["nodes"][0]["graph_id"]
g.reset()
expect = ["global capture start", "capture start", "global capture end", "capture end",
          "global instantiate", "instantiate", "global replay start", "replay start",
          "global replay end", "replay end", ("global destroy", set()), "destroy"]
if not GLOBAL:
    expect = [e for e in expect if not (isinstance(e, tuple) or e.startswith("global"))]
assert events == expect, events
for h in handles:
    h.remove()

# Without keep_graph the graph's debug data is gone after the capture.
g2 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g2):
    c = a + 1
try:
    g2.debug_dump("x.dot")
except RuntimeError as e:
    assert "keep_graph=True" in str(e)
else:
    raise AssertionError("debug_dump without keep_graph")
g2.enable_debug_mode()
g2.reset()
with torch.cuda.graph(g2):
    c = a + 1
g2.replay()
assert "aten.add.Tensor" in (g2.debug_dump("y.dot") or open("y.dot").read())

# Annotations: unavailable, as natively without cuda-bindings.
if hasattr(torch.cuda, "graph_annotations"):
    from torch.cuda import graph_annotations as ga
    assert ga.is_available() is False
    g3 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g3, enable_annotations=True):
        with ga.mark_kernels("phase"):
            d = a * 5
    g3.replay()
    assert d.cpu().tolist() == [5, 5, 5, 5]
    assert dict(ga.get_kernel_annotations()) == {}
    ga.clear_kernel_annotations()
    if hasattr(ga, "get_kernel_py_stacks"):  # PyTorch 2.15 and newer
        assert dict(ga.get_kernel_py_stacks()) == {}
        ga.dump_kernel_py_stacks("stacks.json.gz")
        assert json.load(gzip.open("stacks.json.gz", "rt")) == {}
    try:
        torch.cuda.graph(torch.cuda.CUDAGraph(), enable_annotations=True,
                         annotation_config={"key_by": "source"}).__enter__()
    except RuntimeError as e:
        assert "sourceGraphNodeId" in str(e)
    else:
        raise AssertionError("key_by='source' was accepted without CUPTI")
assert not torch.cuda.is_current_stream_capturing()
""")


def test_the_shim_installs_without_torch_jit_load():
    # PyTorch 2.16 removed torch.jit.load and save; the shim wrapped load
    # when it installed, so `reflop run` failed to start (GH#343).
    script = """
import torch
for name in ("load", "save"):
    if hasattr(torch.jit, name):
        delattr(torch.jit, name)
from reflop import _shim_load
load = torch.load
_shim_load.install(lambda d: 0, lambda: "cpu", lambda d: False)
assert not hasattr(torch.jit, "load") and torch.load is not load
print("ok")
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "client/python"), str(ROOT / "server/worker")]),
               REFLOP_NO_KEYCHAIN="1", CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and p.stdout.strip() == "ok", p.stderr


def test_run_cuda_generators_are_the_sessions(tmp_path):
    """W8a (ADR-171): torch.Generator(device="cuda") under reflop run is a
    generator of the session's worker. On this CPU worker it draws what a
    CPU generator seeded alike draws; it reports the CUDA device; graphs
    and capture replays advance it."""
    _run_script(tmp_path, """
import torch

g = torch.Generator(device="cuda").manual_seed(42)
assert isinstance(g, torch.Generator) and g.device == torch.device("cuda", 0), g.device
ref = torch.Generator().manual_seed(42)
assert torch.equal(torch.randn(6, device="cuda", generator=g).cpu(), torch.randn(6, generator=ref))
x = torch.empty(5, device="cuda").uniform_(generator=g)
assert torch.equal(x.cpu(), torch.empty(5).uniform_(generator=ref))
assert torch.equal(g.get_state(), ref.get_state())
try:
    torch.Generator(device="cuda:1")
except Exception as e:
    assert "cuda:0" in str(e), str(e)
else:
    raise AssertionError("cuda:1")
try:
    torch.randn(2, device="cuda", generator=torch.Generator())
except RuntimeError as e:
    assert "Expected a 'cuda' device type for generator" in str(e)
else:
    raise AssertionError("a CPU generator")
graph = torch.cuda.CUDAGraph()
graph.register_generator_state(g)
static = torch.zeros(3, device="cuda")
with torch.cuda.graph(graph):
    static.copy_(torch.rand(3, device="cuda", generator=g))
seen = set()
for _ in range(3):
    graph.replay()
    seen.add(tuple(static.cpu().tolist()))
assert len(seen) == 3, seen

# A CPU op refuses it, as natively (its stand-in's CPU state is not the
# worker's); a CPU generator still works there (W8a review).
for call in (lambda: torch.rand(3, generator=g), lambda: torch.empty(3).uniform_(generator=g),
             lambda: torch.randperm(4, generator=g)):
    try:
        call()
    except RuntimeError as e:
        assert "Expected a 'cpu' device type for generator but found 'cuda'" in str(e), str(e)
    else:
        raise AssertionError("a CPU op drew from a session generator")
torch.rand(2, generator=torch.Generator().manual_seed(1))
torch.set_default_device("cuda")
try:
    torch.rand(2, generator=g)  # the default device is the logical one
    try:
        torch.empty(3, device="cpu").uniform_(generator=g)  # but this tensor is on the CPU
    except RuntimeError as e:
        assert "Expected a 'cpu' device type" in str(e), str(e)
    else:
        raise AssertionError("a CPU tensor's op under a CUDA default device")
finally:
    torch.set_default_device(None)

# A capture keeps the generators its ops name alive, registered or not; a
# generator of the reflop device registers too.
import gc
import reflop
graph2 = torch.cuda.CUDAGraph()
h = torch.Generator(device="cuda").manual_seed(1)
static2 = torch.zeros(3, device="cuda")
with torch.cuda.graph(graph2):
    static2.copy_(torch.rand(3, device="cuda", generator=h))
del h
gc.collect()
(torch.ones(1, device="cuda") + 1).cpu()  # the frees go out
graph2.replay()
graph2.replay()
graph3 = torch.cuda.CUDAGraph()
graph3.register_generator_state(torch.Generator(device=torch.zeros(1, device="cuda").device))
print("ok")
""")


def test_run_sdpa_eligibility_answers_for_the_worker(tmp_path):
    """W8b (ADR-172): can_use_*_attention on CUDA tensors under reflop run
    answers for the worker's reflop.sdpa. A CPU worker runs no fused
    kernel; CPU tensors keep PyTorch's own answer."""
    _run_script(tmp_path, """
import torch
from torch.backends.cuda import SDPAParams, can_use_cudnn_attention, can_use_efficient_attention, can_use_flash_attention

q = torch.zeros(1, 2, 8, 64, dtype=torch.float16, device="cuda")
p = SDPAParams(q, q, q, None, 0.0, False, False)
assert type(q).__name__ == "RemoteTensor"
assert not can_use_flash_attention(p) and not can_use_efficient_attention(p) and not can_use_cudnn_attention(p)
cpu = torch.zeros(1, 2, 8, 64)
assert can_use_flash_attention(SDPAParams(cpu, cpu, cpu, None, 0.0, False, False)) is False
print("ok")
""")


def test_run_cuda_profiling_works_without_owner_kernels_on_a_cpu_worker(tmp_path):
    """W8c (ADR-173): torch.profiler with CUDA activity, the legacy
    profiler with use_device="cuda" and torch.cuda.profiler run under
    reflop run. A CPU worker records no kernels, so only CPU events come
    back, and the tables and traces still build."""
    _run_script(tmp_path, """
import json, torch
from torch.profiler import ProfilerActivity, profile

a = torch.randn(32, 32, device="cuda")
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
    (a @ a).sum().item()
assert p.key_averages().table(row_limit=3)
assert not [e for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]
p.export_chrome_trace("t.json")
json.load(open("t.json"))
with profile(activities=[ProfilerActivity.CUDA]) as p2:
    (a @ a).sum().item()
assert not [e for e in p2.events() if e.device_type == torch.autograd.DeviceType.CPU]  # CPU was not asked for
with torch.autograd.profiler.profile(use_device="cuda") as lp:
    (a @ a).sum().item()
assert lp.key_averages() is not None
torch.cuda.profiler.start()
torch.cuda.profiler.stop()
with torch.cuda.profiler.profile():
    pass
print("ok")
""")


def test_run_profiler_merges_and_places_the_workers_kernels(tmp_path):
    """W8c (ADR-173), the Guest's side with kernels injected (a CPU worker
    records none): they join each cycle's events (acc_events across
    cycles), key_averages shows their CUDA time, Chrome traces (also .gz,
    also the legacy profiler's) place them within the cycle after a
    leading record_function, and a CUDA-only profile keeps no Guest CPU
    events in either."""
    _run_script(tmp_path, """
import gzip, json, os, time, torch
from reflop import _shim_profiler as P
from torch.profiler import ProfilerActivity, profile, record_function, schedule, tensorboard_trace_handler

real_stop = P._Remote.stop
def stop(self):
    was = self.on
    real_stop(self)
    if was:
        self.kernels = [("kernelA", 10_000, 5_000, 0), ("kernelB", 20_000, 2_000, 1)]
P._Remote.stop = stop
CUDA = torch.autograd.DeviceType.CUDA
a = torch.randn(16, 16, device="cuda")

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
    with record_function("data"):
        time.sleep(0.05)
    (a @ a).sum().item()
k = [e for e in p.events() if e.device_type == CUDA]
assert [e.name for e in k] == ["kernelA", "kernelB"], k
assert "Self CUDA" in p.key_averages().table(row_limit=5)
p.export_chrome_trace("t.json")
tr = json.load(open("t.json"))["traceEvents"]
gpu = [e for e in tr if e.get("pid") == "reFLOP GPU 0"]
cpu = [e for e in tr if e.get("cat") == "cpu_op"]
start = min(e["ts"] for e in cpu)
assert len(gpu) == 2 and all(start - 60_000 < e["ts"] < start + 60_000 for e in gpu), (gpu, start)
data = [e for e in tr if e.get("name") == "data"][0]
assert gpu[0]["ts"] < data["ts"] + data["dur"] + 60_000

seen = []
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], schedule=schedule(wait=0, warmup=0, active=1, repeat=2),
             acc_events=True, on_trace_ready=lambda pr: seen.append(sum(1 for e in pr.events() if e.device_type == CUDA))) as p2:
    for _ in range(2):
        (a @ a).sum().item()
        p2.step()
assert seen == [2, 4], seen

os.makedirs("tb", exist_ok=True)
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], schedule=schedule(wait=0, warmup=0, active=1, repeat=1),
             on_trace_ready=tensorboard_trace_handler("tb", use_gzip=True)) as p3:
    (a @ a).sum().item()
    p3.step()
gz = [f for f in os.listdir("tb") if f.endswith(".gz")]
assert gz and sum(1 for e in json.load(gzip.open(os.path.join("tb", gz[0]), "rt"))["traceEvents"]
                  if e.get("pid") == "reFLOP GPU 0") == 2

with profile(activities=[ProfilerActivity.CUDA]) as p4:
    (a @ a).sum().item()
assert all(e.device_type == CUDA for e in p4.events())
p4.export_chrome_trace("c.json")
assert not [e for e in json.load(open("c.json"))["traceEvents"] if e.get("cat") == "cpu_op"]

with torch.autograd.profiler.profile(use_device="cuda") as lp:
    (a @ a).sum().item()
lp.export_chrome_trace("l.json")
assert sum(1 for e in json.load(open("l.json"))["traceEvents"] if e.get("pid") == "reFLOP GPU 0") == 2
print("ok")
""")


def test_run_profiler_failures_leave_no_profiler_on(tmp_path):
    """A failed start or stop of the worker's profiler turns the Guest's
    off too and keeps the block's own error; a default profile() records
    only the Guest's CPU when the Owner cannot record its kernels."""
    _run_script(tmp_path, """
import sys
import torch
from reflop import ReflopError, _session_state, _shim_profiler as P
from reflop._pb import compute_pb2 as cpb
from torch.profiler import ProfilerActivity, profile

a = torch.randn(4, 4, device="cuda")
(a + 1).sum().item()
real = _session_state._request
def fail(op):
    def request(sess, o, *args, **kwargs):
        if o == op:
            raise ReflopError("injected")
        return real(sess, o, *args, **kwargs)
    return request
enabled = torch._C._autograd._profiler_enabled
S = cpb.SessionRuntime
_session_state._request = fail(S.OP_PROFILE_START)
try:
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]):
        pass
except ReflopError:
    pass
else:
    raise AssertionError("a failed start raises")
assert not enabled()
_session_state._request = fail(S.OP_PROFILE_STOP)
try:
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]):
        raise ValueError("the block's own")
except ValueError:
    pass
assert not enabled()
_session_state._request = fail(S.OP_PROFILE_STOP)
try:
    with torch.autograd.profiler.profile(use_device="cuda"):
        raise ValueError("the block's own")
except ValueError:
    pass
assert not enabled()
_session_state._request = real

# Where warnings are errors, the block's own error is still the one raised.
import warnings as W
_session_state._request = fail(S.OP_PROFILE_STOP)
with W.catch_warnings():
    W.simplefilter("error", RuntimeWarning)
    for make in (lambda: profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]),
                 lambda: torch.autograd.profiler.profile(use_device="cuda")):
        try:
            with make():
                raise ValueError("the block's own")
        except ValueError:
            pass
        assert not enabled()
    class Broken:
        def write(self, s):
            raise OSError("stderr is closed")
    err, sys.stderr = sys.stderr, Broken()  # and stderr cannot be written either
    try:
        try:
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]):
                raise ValueError("the block's own")
        except ValueError:
            pass
    finally:
        sys.stderr = err
_session_state._request = real

# Toggling CUDA collection inside a cycle is refused: the worker records it all.
if hasattr(torch.profiler.profiler._KinetoProfile, "toggle_collection_dynamic"):
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as tp:
        try:
            tp.toggle_collection_dynamic(False, [ProfilerActivity.CUDA])
        except ReflopError as e:
            assert "toggle_collection_dynamic" in str(e)
        else:
            raise AssertionError("a CUDA toggle")
        seen = []  # what the native toggle receives: the Guest's own activities, as natively
        inner = tp.profiler.toggle_collection_dynamic
        tp.profiler.toggle_collection_dynamic = lambda e, acts: (seen.append(list(acts)), inner(e, acts))[1]
        tp.toggle_collection_dynamic(False, (x for x in [ProfilerActivity.CPU]))  # an iterator, used once
        tp.toggle_collection_dynamic(True, [ProfilerActivity.CPU])
        assert seen == [[ProfilerActivity.CPU], [ProfilerActivity.CPU]], seen
    assert not enabled()
if hasattr(torch.autograd.profiler.profile, "toggle_collection_dynamic"):
    with torch.autograd.profiler.profile(use_device="cuda", use_kineto=True) as lt:
        try:
            lt.toggle_collection_dynamic(False, [ProfilerActivity.CUDA])
        except ReflopError:
            pass
        else:
            raise AssertionError("a CUDA toggle on the legacy profiler")
    assert not enabled()

# The legacy profiler with CUDA only (use_cpu=False) records, keeping no CPU events.
with torch.autograd.profiler.profile(use_device="cuda", use_cpu=False, use_kineto=True) as lc:
    (a + 1).sum().item()
assert not [e for e in lc.function_events if e.device_type == torch.autograd.DeviceType.CPU]

# An error of earlier work that raises at the stop still stops the worker's
# profiler (found in W8c's review: the STOP was never sent).
sess = __import__("reflop").session.of_device(a.device)
sent = []  # the SessionRuntime ops that reach the connection
def wire(name):
    real_call = getattr(sess.conn, name)
    def call(env, *args, **kwargs):
        if env.WhichOneof("body") == "session_runtime":
            sent.append(env.session_runtime.op)
        return real_call(env, *args, **kwargs)
    setattr(sess.conn, name, call)
wire("request"); wire("call")
try:
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]):
        (a + 1).sum()
        sess.unread_error = ReflopError("injected async")
except ReflopError as e:
    assert "injected async" in str(e)
else:
    raise AssertionError("the earlier error raises")
assert sent.count(S.OP_PROFILE_STOP) == 1 and not enabled(), sent
del sess.conn.request, sess.conn.call

# The dict form of an activity ({CUDA: [...]}, PyTorch 2.12 and newer).
if hasattr(torch.profiler.profiler, "_parse_activities"):
    for acts in ([{ProfilerActivity.CUDA: ["kernel"]}], [ProfilerActivity.CPU, {ProfilerActivity.CUDA: ["kernel"]}]):
        with profile(activities=acts) as pd:
            (a @ a).sum().item()
        assert pd._reflop_cuda == "explicit" and pd.events() is not None, acts
        assert not enabled()
P.CAPABILITY = "no-such-capability"  # an older Owner
with profile() as p:
    (a + 1).sum().item()
assert p.events() is not None and not enabled()
try:
    with profile(activities=[ProfilerActivity.CUDA]):
        pass
except ReflopError as e:
    assert "or newer" in str(e)
else:
    raise AssertionError("named CUDA activity needs the Owner")
assert not enabled()
print("ok")
""")


def test_run_profiler_places_kernels_per_cycle_and_honors_an_empty_cuda_list(tmp_path):
    """W8c review: with acc_events a later cycle's kernels are placed at its
    own trace start, not against an earlier cycle's op; a CUDA-only trace
    drops the Guest's CPU entries also with no kernels; {CUDA: []} records
    no CUDA activity."""
    _run_script(tmp_path, """
import json, time, torch
from reflop import _shim_profiler as P
from torch.profiler import ProfilerActivity, profile, schedule

real_stop = P._Remote.stop
inject = [True]
def stop(self):
    was = self.on
    real_stop(self)
    if was and inject[0]:
        self.kernels = [("kernelA", 0, 1_000, 0)]
P._Remote.stop = stop
a = torch.randn(16, 16, device="cuda")

placed = []
def ready(pr):
    pr.events()
    pr.export_chrome_trace("c.json")
    tr = json.load(open("c.json"))["traceEvents"]
    start = [e["ts"] for e in tr if e.get("cat") == "Trace"][0]
    placed.append([e["ts"] - start for e in tr if e.get("pid") == "reFLOP GPU 0"][0])
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], acc_events=True,
             schedule=schedule(wait=0, warmup=0, active=1, repeat=2), on_trace_ready=ready) as p:
    for i in range(2):
        if i:
            time.sleep(0.3)
        (a @ a).sum().item()
        p.step()
assert len(placed) == 2 and all(abs(x) < 100_000 for x in placed), placed  # within 0.1 s of each trace's start

inject[0] = False
with profile(activities=[ProfilerActivity.CUDA]) as q:
    (a @ a).sum().item()
q.export_chrome_trace("n.json")
assert not [e for e in json.load(open("n.json"))["traceEvents"] if e.get("cat") == "cpu_op"]

if hasattr(torch.profiler.profiler, "_parse_activities"):
    sent = []
    real_init = P._Remote.__init__
    def init(self, *args, **kwargs):
        sent.append(1)
        real_init(self, *args, **kwargs)
    P._Remote.__init__ = init
    with profile(activities=[ProfilerActivity.CPU, {ProfilerActivity.CUDA: []}]) as e:
        (a @ a).sum().item()
    config = getattr(torch.profiler.profiler, "ProfilerActivityConfig", None)
    if config is not None:
        try:
            empty = config(activity_types=[])
        except TypeError:
            empty = None
        if empty is not None:
            with profile(activities=[ProfilerActivity.CPU, {ProfilerActivity.CUDA: empty}]):
                (a @ a).sum().item()
    assert not sent, "an empty CUDA type list started the worker's profiler"
    P._Remote.__init__ = real_init
print("ok")
""")
def test_run_private_bindings_of_limited_calls_raise_reflop_errors(tmp_path):
    """GH#330's benchmark found the private bindings behind limited calls
    running on the Guest's own CUDA runtime (values of this machine, CUDA
    errors, a crash in raw_alloc) and the sanitizer checking nothing. They
    raise ReflopError, as the public calls do."""
    _run_script(tmp_path, """
import torch
from reflop import ReflopError

C = torch._C
calls = {
    "_cuda_memoryStats": lambda: C._cuda_memoryStats(0),
    "_cuda_hostMemoryStats": lambda: C._cuda_hostMemoryStats(),
    "_cuda_getCurrentRawStream": lambda: C._cuda_getCurrentRawStream(0),
    "_cuda_getStreamFromExternal": lambda: C._cuda_getStreamFromExternal(1, 0),
    "_cuda_getCurrentBlasHandle": lambda: C._cuda_getCurrentBlasHandle(),
    "_cuda_getCurrentSolverHandle": lambda: C._cuda_getCurrentSolverHandle(),
    "_cuda_ipc_collect": lambda: C._cuda_ipc_collect(),
    "_cuda_changeCurrentAllocator": lambda: C._cuda_changeCurrentAllocator(None),
    "_cuda_cudaCachingAllocator_raw_alloc": lambda: C._cuda_cudaCachingAllocator_raw_alloc(16, 0),
    "_cuda_cudaCachingAllocator_raw_delete": lambda: C._cuda_cudaCachingAllocator_raw_delete(0),
    "_cuda_cudaHostAllocator": lambda: C._cuda_cudaHostAllocator(),
    "_cuda_customAllocator": lambda: C._cuda_customAllocator(0, 0),
    "_cuda_init": lambda: C._cuda_init(),
    "_cuda_jiterator_compile_and_launch_kernel": lambda: C._cuda_jiterator_compile_and_launch_kernel(),
}
for name, call in calls.items():
    if not hasattr(C, name):
        continue  # absent from this PyTorch
    try:
        call()
    except ReflopError as e:
        assert f"torch._C.{name}" in str(e), str(e)
    else:
        raise AssertionError(name)
torch.cuda.init()  # the public call still opens the session
# Native PyTorch defines it in the CUDA init the shim replaces (found by GH#330).
assert torch.cuda._get_device_properties is torch.cuda.get_device_properties
import torch.cuda._sanitizer
try:
    torch.cuda._sanitizer.enable_cuda_sanitizer()
except ReflopError as e:
    assert "enable_cuda_sanitizer" in str(e)
else:
    raise AssertionError("enable_cuda_sanitizer")
try:
    torch.quantize_per_tensor(torch.ones(2, device="cuda"), 0.1, 0, torch.qint8)
except ReflopError as e:
    assert "issues/327" in str(e), str(e)
else:
    raise AssertionError("quantize_per_tensor")
torch.quantize_per_tensor(torch.ones(2), 0.1, 0, torch.qint8)  # a CPU tensor still quantizes
for call in (lambda: torch.quantize_per_channel(torch.ones(2, 2, device="cuda"), torch.ones(2), torch.zeros(2, dtype=torch.long),
                                                0, torch.qint8),
             lambda: torch.quantize_per_tensor_dynamic(torch.ones(2, device="cuda"), torch.qint8, False),
             lambda: torch.cuda._sanitizer.cuda_sanitizer.enable()):
    try:
        call()
    except ReflopError:
        pass
    else:
        raise AssertionError("a guarded call ran")

if hasattr(torch.jit, "script"):  # PyTorch 2.16 removed TorchScript
    def quantized(x: torch.Tensor) -> torch.Tensor:  # TorchScript still knows the call (review of #354)
        return torch.quantize_per_tensor(x, 0.1, 0, torch.qint8).int_repr()
    assert torch.jit.script(quantized)(torch.ones(2)).tolist() == [10, 10]
    torch.jit.script(torch.ao.nn.quantized.Quantize(0.1, 0, torch.qint8))
for default in ("cpu", "cuda"):  # a default device changes factories only (review of #354)
    torch.set_default_device(default)
    try:
        torch.quantize_per_tensor(torch.ones(2, device="cpu"), 0.1, 0, torch.qint8)
        torch.quantize_per_channel(torch.ones(2, 2, device="cpu"), torch.ones(2, device="cpu"),
                                   torch.zeros(2, dtype=torch.long, device="cpu"), 0, torch.qint8)
        torch.quantize_per_tensor_dynamic(torch.ones(2, device="cpu"), torch.qint8, False)
    finally:
        torch.set_default_device(None)
for call in (lambda: torch.quantize_per_tensor(input=torch.ones(2, device="cuda"), scale=0.1, zero_point=0,
                                               dtype=torch.qint8),
             lambda: torch.quantize_per_tensor([torch.ones(2, device="cuda")], torch.tensor([0.1]),
                                               torch.tensor([0]), torch.qint8)):
    try:
        call()
    except ReflopError as e:
        assert "issues/327" in str(e), str(e)
    else:
        raise AssertionError("quantize of a reflop tensor")
print("ok")
""")


def test_run_ignores_torch_cuda_sanitizer(tmp_path):
    """TORCH_CUDA_SANITIZER enables the sanitizer when torch is imported,
    before the shim: under reflop run it would check nothing and fail on the
    first op. It is turned off with a warning (review of #354)."""
    script_path = tmp_path / "probe.py"
    script_path.write_text("""
import torch
import torch.cuda._sanitizer as csan
assert not csan.cuda_sanitizer.enabled
assert (torch.ones(2, device="cuda") + 1).cpu().tolist() == [2.0, 2.0]
print("ok")
""")
    paths = [str(tmp_path), str(ROOT / "client/python"), str(ROOT / "server/worker")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), REFLOP_NO_KEYCHAIN="1", REFLOP_LOCAL="cpu",
               CUDA_VISIBLE_DEVICES="", TORCH_CUDA_SANITIZER="1")
    p = subprocess.run([sys.executable, "-m", "reflop", "run", sys.executable, str(script_path)], env=env,
                       capture_output=True, text=True, timeout=120, cwd=tmp_path)
    assert p.returncode == 0 and "ok" in p.stdout, p.stdout + p.stderr
    assert "TORCH_CUDA_SANITIZER is ignored" in p.stderr


def test_the_private_bindings_of_limited_calls_are_replaced(monkeypatch):
    """In process, so it checks something on CPU builds too, which have no
    torch._C._cuda_* bindings for the reflop run test to find."""
    import pytest
    import torch
    from reflop import ReflopError
    from reflop import _shim_unsupported as U

    names = ("_cuda_memoryStats _cuda_hostMemoryStats _cuda_getCurrentRawStream _cuda_getStreamFromExternal "
             "_cuda_getCurrentBlasHandle _cuda_getCurrentSolverHandle _cuda_ipc_collect _cuda_changeCurrentAllocator "
             "_cuda_cudaCachingAllocator_raw_alloc _cuda_cudaCachingAllocator_raw_delete _cuda_cudaHostAllocator "
             "_cuda_customAllocator _cuda_init _cuda_jiterator_compile_and_launch_kernel").split()
    for n in names:
        monkeypatch.setattr(torch._C, n, lambda *a, **k: "native", raising=False)
    U._install_private_bindings()
    for n in names:
        with pytest.raises(ReflopError, match=f"torch._C.{n}"):
            getattr(torch._C, n)()
