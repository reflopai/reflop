# SPDX-License-Identifier: Apache-2.0
"""The torch.cuda shim and an in-process CUDA session in one process: the worker runs PyTorch's own functions (GH#422)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
CUDA = pytest.mark.skipif(not torch.cuda.is_available() or os.environ.get("REFLOP_TEST_DEVICE", "cuda") != "cuda",
                          reason="needs CUDA")


def _run(code: str, tmp_path, **env) -> str:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "client/python"), str(ROOT / "server/worker")]),
               REFLOP_NO_KEYCHAIN="1", REFLOP_CLIENT_HOME=str(tmp_path), **env)
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60, cwd=tmp_path)
    assert p.returncode == 0, p.stderr[-3000:]
    return p.stdout


def test_native_gives_back_what_install_replaced(tmp_path):
    _run("""
import torch, reflop
from reflop import shim

spaces = [torch, torch._C, torch.cuda, torch.cuda.memory, torch.cuda.random, torch.cuda.streams,
          torch.cuda.graphs, torch.accelerator]

def values():
    return {(m.__name__, n): v for m in spaces for n, v in vars(m).items() if not n.startswith("__")}

def check(want):
    have = values()
    # A CPU-only build has no torch._C._cuda_*: there they go away again.
    assert have.keys() == want.keys(), have.keys() ^ want.keys()
    assert not [k for k in want if have[k] is not want[k]]

own = values()
new = torch.cuda.streams.ExternalStream.__new__
own["torch", "Generator"] = torch._C.Generator  # reFLOP's own even without the shim
with shim.native():  # before install(): nothing to give back
    pass
shim.install()
shimmed = values()
for k in [("torch.cuda", "synchronize"), ("torch._C", "_cuda_emptyCache"), ("torch", "Generator")]:
    assert shimmed[k] is not own.get(k), k
for _ in range(2):
    with shim.native():
        check(own)
        assert torch.cuda.streams.ExternalStream.__new__ is new
        with shim.native():
            pass
        check(own)  # the outer one still runs
        # PyTorch's CUDA init may set some of them itself: that stays.
        torch.cuda.get_device_properties = own["torch.cuda", "get_device_properties"] = lambda device=None: None
    check(shimmed)
    assert torch.cuda.streams.ExternalStream.__new__ is not new
""", tmp_path, CUDA_VISIBLE_DEVICES="")


CALLS = """
import os, torch, reflop
from reflop import shim

if os.environ["ORDER"] == "shim first":
    shim.install()
dev = reflop.device(local="cuda")
shim.install()
c = torch.cuda
x = torch.arange(64.0, device="cuda").view(8, 8)
assert x.device == dev
want = (x.cpu() @ x.cpu()).sum().item()
c.empty_cache()
c.reset_peak_memory_stats()
x + 1
c.synchronize()
c.manual_seed(3)
state = c.get_rng_state()
a = torch.rand(4, device="cuda").tolist()
c.set_rng_state(state)
assert torch.rand(4, device="cuda").tolist() == a
g = torch.Generator(device="cuda").manual_seed(5)
assert torch.rand(4, device="cuda", generator=g).numel() == 4
start, end = c.Event(enable_timing=True), c.Event(enable_timing=True)
start.record()
y = x @ x
end.record()
end.synchronize()
assert start.elapsed_time(end) > 0
s = c.Stream()
with c.stream(s):
    z = x @ x
s.synchronize()
assert y.sum().item() == z.sum().item() == want
step = reflop.capture(lambda t: (t @ t).sum())
assert [step(x).item() for _ in range(5)] == [want] * 5
"""


@CUDA
@pytest.mark.parametrize("order", ["shim first", "session first"])
def test_calls_that_the_worker_answers_with_torch_cuda(tmp_path, order):
    _run(CALLS, tmp_path, ORDER=order)


@CUDA
def test_a_checkpoint_is_written_with_the_shim(tmp_path):
    _run("""
import time, torch, reflop
from reflop import shim

shim.install()
dev = reflop.device(local="cuda", checkpoint=True, checkpoint_interval=1)
x = torch.ones(1024, device="cuda")
ck = reflop.session.by_index(0).checkpoints
end = time.monotonic() + 20
while not ck.saved and time.monotonic() < end:
    x += 1
    reflop.step_boundary()
    time.sleep(0.05)
assert ck.saved
before = x.cpu()
reflop.save("snap", {"x": x})
x.zero_()
assert torch.equal(reflop.load("snap")["x"].cpu(), before)
""", tmp_path, REFLOP_LOCAL_CHECKPOINT_S="1")


@CUDA
def test_profiling_cuda_is_refused(tmp_path):
    _run("""
import torch, reflop
from reflop import shim
from torch.profiler import ProfilerActivity, profile

shim.install()
reflop.device(local="cuda")
x = torch.ones(8, 8, device="cuda")
try:
    with profile(activities=[ProfilerActivity.CUDA]):
        (x @ x).sum().item()
except reflop.ReflopError as e:
    assert "in-process CUDA session" in str(e)
else:
    raise AssertionError("two profilers in one process")
with profile() as p:  # CUDA not asked for by name: the CPU only
    (x @ x).sum().item()
assert p.key_averages()
""", tmp_path)
