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


def _run_script(tmp_path, script):
    script_path = tmp_path / "probe.py"
    script_path.write_text(script)
    paths = [str(tmp_path), str(ROOT / "client/python"), str(ROOT / "server/worker")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths),
               REFLOP_NO_KEYCHAIN="1", REFLOP_LOCAL="cpu", CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([sys.executable, "-m", "reflop", "run", sys.executable, str(script_path)], env=env,
                       capture_output=True, text=True, timeout=60, cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    return p


def test_run_reports_unsupported_cuda_setup(tmp_path):
    _run_script(tmp_path, """
import io

import torch
from reflop import ReflopError
from torch.utils.data import DataLoader

def rejects(call, *parts):
    try:
        call()
    except ReflopError as exc:
        for part in parts:
            assert part in str(exc), str(exc)
    else:
        raise AssertionError("expected ReflopError")

checkpoint = io.BytesIO()
torch.save({"weight": torch.tensor([1, 2])}, checkpoint)
for load in (torch.load, torch.serialization.load):
    for device in ("cuda", "cuda:0", torch.device("cuda:0")):
        checkpoint.seek(0)
        rejects(lambda: load(checkpoint, device, weights_only=True), "torch.load", 'map_location="cpu"')
        assert checkpoint.tell() == 0
    rejects(lambda: load(checkpoint, map_location="cuda:1"), "only cuda:0")
    checkpoint.seek(0)
    rejects(lambda: load(checkpoint, map_location={"cpu": "cuda:0"}, weights_only=True),
            "torch.load", 'map_location="cpu"')
    checkpoint.seek(0)
    rejects(lambda: load(checkpoint, map_location={"cpu": "cuda:1"}, weights_only=True), "only cuda:0")
    for location in (None, "cpu", {"cpu": "cpu"}, {"cuda:0": "cuda:1"}, lambda storage, _: storage):
        checkpoint.seek(0)
        weights = load(checkpoint, map_location=location, weights_only=True)
        assert weights["weight"].device.type == "cpu"
        assert weights["weight"].tolist() == [1, 2]

for workers in (0, 1):
    loader = DataLoader([torch.ones(1)], pin_memory=True, num_workers=workers)
    rejects(lambda: next(iter(loader)), "DataLoader", "pin_memory=False")
assert next(iter(DataLoader([torch.ones(1)], pin_memory=False))).tolist() == [[1.0]]

for device in (None, 0, "cuda:0"):
    rejects(lambda: torch.cuda.get_device_properties(device), "get_device_properties",
            "get_device_name", "get_device_capability")
rejects(lambda: torch.cuda.get_device_properties(1), "only cuda:0")
get_private = getattr(torch.cuda, "_get_device_properties", None)
if get_private is not None:
    rejects(lambda: get_private(0), "get_device_properties", "get_device_name")

assert not torch.cuda.is_initialized()
""")


def test_run_rejects_compile_before_dynamo(tmp_path):
    p = _run_script(tmp_path, """
import sys

import torch
from reflop import ReflopError

def add_one(x):
    return x + 1

compile_calls = [lambda: torch.compile(add_one), lambda: torch.compile(backend="eager"),
                 lambda: torch.nn.Linear(1, 1).compile()]
if hasattr(torch.compiler, "compile"):
    compile_calls.append(lambda: torch.compiler.compile(add_one))
for call in compile_calls:
    try:
        call()
    except ReflopError as exc:
        assert "torch.compile" in str(exc) and "reflop.capture" in str(exc)
    else:
        raise AssertionError("expected a reFLOP compilation error")

assert "torch._dynamo" not in sys.modules
assert not torch.cuda.is_initialized()
assert torch.compile(add_one, disable=True)(torch.ones(1, device="cuda")).cpu().item() == 2
assert torch.compile(disable=True)(add_one)(torch.ones(1)).item() == 2
""")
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
    "cuda.memory_allocated", "cuda.memory.memory_allocated", "cuda.empty_cache", "cuda.mem_get_info",
    "cuda.memory._snapshot", "cuda.MemPool", "cuda.memory.MemPool", "cuda.temperature", "cuda.Stream",
    "cuda.streams.Stream",
    "cuda.Event", "cuda.streams.Event", "cuda.default_stream", "cuda.CUDAGraph", "cuda.graphs.CUDAGraph",
    "cuda.graphs.graph_pool_handle", "cuda.get_rng_state", "cuda.random.get_rng_state_all",
    "accelerator.random.get_rng_state", "accelerator.memory_allocated", "accelerator.current_stream",
    "cuda.current_blas_handle", "cuda.ipc_collect", "cuda.profiler.start", "cuda.nccl.unique_id",
    "cuda.tunable.read_file", "cuda.graph_annotations.get_kernel_annotations",
):
    rejects(api)

rejects("cuda.ExternalStream", 0)
rejects("cuda.Event.from_ipc_handle", "cuda:0", b"")
rejects("cuda.CUDAPluggableAllocator", "no-library.so", "alloc", "free")
rejects("cuda.gds.GdsFile", "must-not-be-created", os.O_CREAT | os.O_RDWR)
assert not Path("must-not-be-created").exists()
rejects("cuda.jiterator._create_jit_fn", "")
rejects("cuda.GreenContext.create", num_sms=1)
rejects("cuda.FloatStorage", 1)
rejects("set_default_tensor_type", torch.cuda.FloatTensor)
rejects("set_default_tensor_type", "torch.cuda.FloatTensor")
rejects("distributed.init_process_group", "cpu:gloo,cuda:nccl")
rejects("profiler.profile", activities=[torch.profiler.ProfilerActivity.CUDA])
rejects("autograd.profiler.profile", use_device="cuda")
rejects("Generator", device="cuda")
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
assert torch.Stream is torch._C.Stream
assert torch.Event is torch._C.Event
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
for call in (cpu.pin_memory, remote.data_ptr, remote.__dlpack__, remote.__dlpack_device__,
             lambda: remote.record_stream(None)):
    try:
        call()
    except ReflopError:
        pass
    else:
        raise AssertionError(f"{call} should raise a reFLOP error")
""")
    assert "Exception ignored" not in p.stderr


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
        "del torch.accelerator.get_device_capability\n"
        "del torch.accelerator.random\n"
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
