# SPDX-License-Identifier: Apache-2.0
"""Every PyTorch call of the `reflop run` compatibility review (GH#316), with
a small program for each and the outcome expected today (GH#330).

A `pass` row's program must run under `reflop run` and check its own result
against native PyTorch (a CPU computation, or the documented single-device
answer). An `xfail` row is a call still limited (docs/TORCH_COMPATIBILITY.md
lists the same calls; tests/benchmark checks it): its program must fail the
documented way, a reFLOP error naming the API unless the row says otherwise.
A limited call that starts working fails the run (XPASS), so the change that
supports it moves its row to `pass`. Rows with `allow` need an Owner
allowance (`reflopd allow`); without it they must be refused the documented
way and count as skipped.

live/suites/a16_torch_calls.py runs the rows through `reflop run`, and
live/helpers/torch_calls.py is the program it runs. This module imports
nothing outside the standard library, so both can load it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Call:
    call: str  # as the review and docs/TORCH_COMPATIBILITY.md write it
    category: int  # the review's category, 1-5
    group: str  # the review's group heading
    program: str
    expect: str = "pass"  # or "xfail"
    error: str | tuple = ""  # xfail: text the error must contain (default: the API's name); a tuple: also the name
    raises: str = "reflop"  # xfail: "reflop" (ReflopError, UnsupportedOperatorError) or an exception class name
    allow: str = ""  # an Owner allowance the call needs

    def api(self) -> str:
        """The dotted name of the API in `call`."""
        return re.split(r"[\s(\[,]", self.call, maxsplit=1)[0]


# Run before each program, in its own namespace.
PRELUDE = r'''
import io, os, tempfile, threading, warnings
import torch
import torch.nn.functional as F
import reflop
from reflop.errors import ReflopError
from reflop.trace import UnsupportedOperatorError

warnings.simplefilter("ignore")


def same(got, want, tol=1e-5):
    """got (a reFLOP or CPU tensor) equals the CPU reference want."""
    g = got.cpu() if isinstance(got, torch.Tensor) else got
    if isinstance(want, torch.Tensor):
        assert isinstance(g, torch.Tensor), type(g)
        assert g.dtype == want.dtype and g.shape == want.shape, (g.dtype, g.shape, want.dtype, want.shape)
        assert torch.allclose(g, want, atol=tol, rtol=tol, equal_nan=True), (g, want)
    else:
        assert g == want, (g, want)


def remote(t):
    """t is on the logical CUDA device (under reflop run it reports
    reflop:0); its work is sent and read back, so an error in it raises in
    this row."""
    assert isinstance(t, torch.Tensor) and t.device.type == "reflop" and t.device.index == 0, t.device
    t.cpu()
    return t


def replays(g, a, b):
    """g, captured by captured(), replays with a new input."""
    a.fill_(3.0)
    g.replay()
    same(b, torch.full((4,), 7.0))


def refuses(fn, text=""):
    """fn raises a reFLOP error that contains text."""
    try:
        fn()
    except (ReflopError, UnsupportedOperatorError) as e:
        assert text in str(e), str(e)
        return str(e)
    raise AssertionError("no reFLOP error")


def tmp(name):
    d = tempfile.mkdtemp(prefix="reflop-a16-")
    return os.path.join(d, name)


def x():
    return torch.arange(6.0, device="cuda").reshape(2, 3)


def captured(make=torch.cuda.CUDAGraph, **kw):
    """A captured graph of y = a * 2 + 1, its input and output."""
    g = make(**kw)
    a = torch.ones(4, device="cuda")
    with torch.cuda.graph(g):
        b = a * 2 + 1
    return g, a, b


def sdpa_params(dtype=torch.float16):
    from torch.backends.cuda import SDPAParams

    q = torch.zeros(1, 2, 8, 64, dtype=dtype, device="cuda")
    return SDPAParams(q, q, q, None, 0.0, False, False)
'''

CALLS: list[Call] = []


def _group(category: int, group: str, rows: list[tuple]) -> None:
    for row in rows:
        call, program, *rest = row
        kw = rest[0] if rest else {}
        CALLS.append(Call(call, category, group, program.strip("\n"), **kw))


def _limited(category: int, group: str, rows: list[tuple]) -> None:
    for row in rows:
        call, program, *rest = row
        kw = rest[0] if rest else {}
        CALLS.append(Call(call, category, group, program.strip("\n"), expect="xfail", **kw))


def _call(name: str, args: str = "") -> str:
    return f"{name}({args})"


def _graph_rows(prefix: str) -> list[tuple]:
    G = f"{prefix}.CUDAGraph"
    return [
        (f"{G}.capture_end_post", "g = " + G + "(); a = torch.ones(2, device='cuda')\n"
         "s = torch.cuda.Stream()\nwith torch.cuda.stream(s):\n    g.capture_begin(); b = a + 1; g.capture_end_pre()\n"
         "    g.instantiate(); g.capture_end_post()\na.fill_(5.0); g.replay(); same(b, torch.full((2,), 6.0))"),
        (f"{G}.capture_end_pre", "g = " + G + "(); a = torch.ones(2, device='cuda')\n"
         "s = torch.cuda.Stream()\nwith torch.cuda.stream(s):\n    g.capture_begin(); b = a + 1; g.capture_end_pre()\n"
         "    g.instantiate(); g.capture_end_post()\na.fill_(5.0); g.replay(); same(b, torch.full((2,), 6.0))"),
        (f"{G}.instantiate", "g, a, b = captured(" + G + ")\ng.instantiate(); replays(g, a, b)"),
        (f"{G}.pool", "p = torch.cuda.graph_pool_handle(); g = " + G + "()\na = torch.ones(2, device='cuda')\n"
         "with torch.cuda.graph(g, pool=p):\n    b = a + 1\nassert g.pool() == p"),
        (f"{G}.pools", "p = torch.cuda.graph_pool_handle(); g = " + G + "()\na = torch.ones(2, device='cuda')\n"
         "with torch.cuda.graph(g, pool=p):\n    b = a + 1\nassert g.pools() == [p]"),
        (f"{G}.register_capture_end_hook", "seen = []; g = " + G + "()\n"
         "g.register_capture_end_hook(lambda gr: seen.append(1))\na = torch.ones(2, device='cuda')\n"
         "with torch.cuda.graph(g):\n    b = a + 1\nassert seen == [1]"),
        (f"{G}.register_capture_start_hook", "seen = []; g = " + G + "()\n"
         "g.register_capture_start_hook(lambda gr: seen.append(1))\na = torch.ones(2, device='cuda')\n"
         "with torch.cuda.graph(g):\n    b = a + 1\nassert seen == [1]"),
        (f"{G}.register_destroy_callback", "seen = []; g = " + G + "()\n"
         "g.register_destroy_callback(lambda: seen.append(1))\na = torch.ones(2, device='cuda')\n"
         "with torch.cuda.graph(g):\n    b = a + 1\ng.reset(); assert seen == [1]"),
        (f"{G}.register_generator_state", "g = " + G + "(); gen = torch.Generator(device='cuda')\n"
         "g.register_generator_state(gen)\na = torch.ones(2, device='cuda')\nwith torch.cuda.graph(g):\n    b = a + 1\n"
         "a.fill_(5.0); g.replay(); same(b, torch.full((2,), 6.0))"),
        (f"{G}.register_post_instantiate_hook", "seen = []; g = " + G + "()\n"
         "g.register_post_instantiate_hook(lambda gr: seen.append(1))\na = torch.ones(2, device='cuda')\n"
         "with torch.cuda.graph(g):\n    b = a + 1\na.fill_(5.0); g.replay(); assert seen == [1]; same(b, torch.full((2,), 6.0))"),
        (f"{G}.register_replay_end_hook", "seen = []; g, a, b = captured(" + G + ")\n"
         "g.register_replay_end_hook(lambda gr: seen.append(1)); replays(g, a, b); assert seen == [1]"),
        (f"{G}.register_replay_start_hook", "seen = []; g, a, b = captured(" + G + ")\n"
         "g.register_replay_start_hook(lambda gr: seen.append(1)); replays(g, a, b); assert seen == [1]"),
        (f"{G}.reset", "g, a, b = captured(" + G + ")\ng.reset()\nwith torch.cuda.graph(g):\n    c = a * 5\n"
         "g.replay(); same(c, torch.full((4,), 5.0))"),
        (f"{G}.retain_object", "g, a, b = captured(" + G + ")\ng.retain_object(object()); replays(g, a, b)"),
    ]


# ----------------------------------------------------------------------------- 1. without an inherent tradeoff

_group(1, "Current device and device guards", [
    ("torch.cuda.current_device", "assert torch.cuda.current_device() == 0"),
    ("torch.cuda.set_device(0)", "torch.cuda.set_device(0); assert torch.cuda.current_device() == 0"),
    ("torch.cuda.device(0), on entry", "with torch.cuda.device(0):\n    same(remote(torch.zeros(1, device='cuda')), torch.zeros(1))"),
    ("torch.cuda.device_of(remote_tensor), on entry",
     "with torch.cuda.device_of(x()):\n    assert torch.cuda.current_device() == 0"),
])
_group(1, "Device name", [
    ("torch.cuda.get_device_name", "n = torch.cuda.get_device_name(); assert isinstance(n, str) and n\n"
     "assert n == torch.cuda.get_device_properties(0).name"),
])
_group(1, "CUDA compute capability", [
    ("torch.cuda.get_device_capability", "c = torch.cuda.get_device_capability()\n"
     "p = torch.cuda.get_device_properties(0); assert c == (p.major, p.minor) and c[0] >= 3"),
])
_group(1, "Generic accelerator capabilities", [
    ("torch.accelerator.get_device_capability", "c = torch.accelerator.get_device_capability()\n"
     "assert isinstance(c, dict) and c, c"),
])
_group(1, "Default device", [
    ("torch.set_default_device('cuda')", "torch.set_default_device('cuda')\ntry:\n    remote(torch.zeros(2))\n"
     "finally:\n    torch.set_default_device(None)"),
    ("torch.get_default_device() after setting a CUDA default", "torch.set_default_device('cuda')\ntry:\n"
     "    d = torch.get_default_device()\n    assert d == torch.zeros(1).device, d\nfinally:\n"
     "    torch.set_default_device(None)"),
])
_group(1, "Deterministic seed aliases", [
    (f"torch.cuda.random.{f}", f"torch.cuda.random.{f}(7); a = torch.rand(4, device='cuda').cpu()\n"
     f"torch.cuda.random.{f}(7); same(torch.rand(4, device='cuda'), a)") for f in ("manual_seed", "manual_seed_all")
])
_group(1, "Fresh seeds and initial seed", [
    *[(f, f"torch.cuda.manual_seed(5); assert {f}() == 5") for f in
      ("torch.cuda.initial_seed", "torch.cuda.random.initial_seed", "torch.accelerator.random.initial_seed")],
    *[(f, f"{f}(); s = torch.cuda.initial_seed(); a = torch.rand(4, device='cuda').cpu()\n"
       "torch.cuda.manual_seed(s); same(torch.rand(4, device='cuda'), a)") for f in
      ("torch.cuda.random.seed", "torch.cuda.random.seed_all", "torch.cuda.seed", "torch.cuda.seed_all")],
])
_group(1, "Transfers and factories in Python threads", [
    ("torch.Tensor.to [thread]", "out = []\nt = threading.Thread(target=lambda: out.append(torch.arange(3.0).to('cuda')))\n"
     "t.start(); t.join(); same(remote(out[0]), torch.arange(3.0))"),
    ("torch.zeros [thread]", "out = []\nt = threading.Thread(target=lambda: out.append(torch.zeros(3, device='cuda')))\n"
     "t.start(); t.join(); same(remote(out[0]), torch.zeros(3))"),
])
_group(1, "Autocast setters and legacy getter", [
    ("torch.set_autocast_dtype", "torch.set_autocast_dtype('cuda', torch.bfloat16)\ntry:\n"
     "    assert torch.get_autocast_dtype('cuda') == torch.bfloat16\n"
     "    with torch.autocast('cuda'):\n        assert (x() @ x().T).dtype == torch.bfloat16\n"
     "finally:\n    torch.set_autocast_dtype('cuda', torch.float16)"),
    ("torch.set_autocast_enabled", "torch.set_autocast_enabled('cuda', True)\ntry:\n"
     "    assert torch.is_autocast_enabled('cuda') and (x() @ x().T).dtype == torch.float16\nfinally:\n"
     "    torch.set_autocast_enabled('cuda', False)\nassert (x() @ x().T).dtype == torch.float32"),
    ("torch.get_autocast_gpu_dtype", "assert torch.get_autocast_gpu_dtype() == torch.get_autocast_dtype('cuda')"),
    ("torch.set_autocast_gpu_dtype", "torch.set_autocast_gpu_dtype(torch.bfloat16)\ntry:\n"
     "    assert torch.get_autocast_dtype('cuda') == torch.bfloat16\nfinally:\n"
     "    torch.set_autocast_gpu_dtype(torch.float16)"),
])
_group(1, "Invalid ordinals", [
    ("torch.empty [device=cuda:1]", "refuses(lambda: torch.empty(2, device='cuda:1'), 'only cuda:0')"),
    ("torch.nn.Module.cuda [device=1]", "refuses(lambda: torch.nn.Linear(2, 2).cuda(1), 'only cuda:0')"),
    ("torch.nn.Module.to [device=cuda:1]", "refuses(lambda: torch.nn.Linear(2, 2).to('cuda:1'), 'only cuda:0')"),
    ("torch.Tensor.cuda [device=1]", "refuses(lambda: torch.ones(2).cuda(1), 'only cuda:0')"),
    ("torch.Tensor.to [device=cuda:1]", "refuses(lambda: torch.ones(2).to('cuda:1'), 'only cuda:0')"),
    ("torch.cuda.synchronize [device=1]", "refuses(lambda: torch.cuda.synchronize(1), 'only cuda:0')"),
])
_group(1, "Public logical initialization", [
    ("torch.cuda.is_initialized", "torch.cuda.init(); assert torch.cuda.is_initialized() is True"),
    ("torch.cuda.init()", "torch.cuda.init(); same(remote(torch.ones(1, device='cuda')), torch.ones(1))"),
])
_group(1, "Feature detection with a truthful answer", [
    ("torch.distributed.is_nccl_available", "assert torch.distributed.is_nccl_available() is False"),
    ("torch.backends.cuda.is_built", "assert torch.backends.cuda.is_built() is True"),
    ("torch.cuda.nccl.is_available", "assert torch.cuda.nccl.is_available([x()]) is False"),
    ("torch.cuda.gds.is_available", "assert torch.cuda.gds.is_available() is False"),
])
_group(1, "Single-device DataParallel", [
    ("torch.nn.DataParallel", "torch.manual_seed(0); m = torch.nn.Linear(3, 2)\nref = m(torch.ones(4, 3))\n"
     "dp = torch.nn.DataParallel(m.cuda())\nsame(remote(dp(torch.ones(4, 3, device='cuda'))), ref.detach(), 1e-4)"),
])
_group(1, "Peer access in a one-device shim", [
    ("torch.cuda.can_device_access_peer", "assert torch.cuda.can_device_access_peer(0, 0) is False"),
    ("torch._C._cuda_canDeviceAccessPeer", "assert torch._C._cuda_canDeviceAccessPeer(0, 0) is False"),
])
_group(1, "Guest memory-mapped file", [
    ("torch.from_file", "p = tmp('f.bin'); open(p, 'wb').write(bytes(torch.arange(4.0).view(torch.uint8).tolist()))\n"
     "same(torch.from_file(p, size=4, dtype=torch.float32), torch.arange(4.0))"),
])

# ----------------------------------------------------------------------------- 2. correctness tradeoffs

_group(2, "CUDA checkpoint placement", [
    ("torch.load(..., map_location='cuda')", "b = io.BytesIO(); w = torch.arange(6.0)\n"
     "torch.save({'w': w, 'v': w[2:]}, b); b.seek(0)\nd = torch.load(b, map_location='cuda')\n"
     "same(remote(d['w']), w); same(d['v'], w[2:])\n"
     "d['w'][3] = 100.0; assert d['v'][1].item() == 100.0  # the view still shares the storage"),
])
_group(2, "Default torch.compile on remote tensors", [
    ("torch.compile(fn)(remote_tensor)", "f = torch.compile(lambda a: a.sin() * 2 + 1)\n"
     "same(remote(f(x())), torch.arange(6.0).reshape(2, 3).sin() * 2 + 1)"),
    ("torch.compile [CUDA factory inside]", "f = torch.compile(lambda a: a + torch.ones(3, device='cuda'))\n"
     "same(remote(f(x())), torch.arange(6.0).reshape(2, 3) + 1)"),
])
_group(2, "DataLoader pinning hint", [
    ("torch.utils.data.DataLoader(..., pin_memory=True), first batch",
     "from torch.utils.data import DataLoader, TensorDataset\n"
     "dl = DataLoader(TensorDataset(torch.arange(4.0)), batch_size=2, pin_memory=True)\n"
     "same(next(iter(dl))[0], torch.tensor([0.0, 1.0]))"),
])
_group(2, "CUDA property object", [
    ("torch.cuda.get_device_properties", "p = torch.cuda.get_device_properties(0)\n"
     "assert p.name and p.total_memory > 0 and p.multi_processor_count > 0"),
    ("torch.cuda._get_device_properties", "p = torch.cuda._get_device_properties(0)\n"
     "assert p.total_memory == torch.cuda.get_device_properties(0).total_memory"),
])
_group(2, "Explicit CUDA Generator", [
    ("torch.Generator(device='cuda')", "g = torch.Generator(device='cuda').manual_seed(3)\n"
     "a = torch.randn(8, device='cuda', generator=g).cpu(); g.manual_seed(3)\n"
     "same(torch.randn(8, device='cuda', generator=g), a)"),
])
_group(2, "Runtime and build identity probes", [
    ("torch.backends.cudnn.is_available", "assert torch.backends.cudnn.is_available() is True"),
    ("torch.backends.cuda.is_flash_attention_available",
     "assert isinstance(torch.backends.cuda.is_flash_attention_available(), bool)"),
    ("torch.backends.cudnn.version", "v = torch.backends.cudnn.version(); assert isinstance(v, int) and v > 0"),
    ("torch.cuda.get_arch_list", "a = torch.cuda.get_arch_list(); assert a and all(s.startswith(('sm_', 'compute_')) "
     "for s in a), a"),
    ("torch.cuda.nccl.version", "v = torch.cuda.nccl.version(); assert v is None or isinstance(v, (int, tuple))"),
    ("torch.cuda.get_gencode_flags", "assert isinstance(torch.cuda.get_gencode_flags(), str)"),
    ("torch._C._cuda_getArchFlags", "f = torch._C._cuda_getArchFlags(); assert f is None or isinstance(f, str)"),
    ("torch._C._cuda_getCompiledVersion", "assert torch._C._cuda_getCompiledVersion() > 0"),
    ("torch._C._cuda_getHipblasltVersion", "v = torch._C._cuda_getHipblasltVersion(); assert v is None or v >= 0, v"),
])
_group(2, "Per-tensor backend eligibility", [
    # The worker runs at most one fused kernel for these params (flash where
    # the GPU has it, else efficient), never cuDNN; float32 never runs flash.
    *[(f"torch.backends.cuda.can_use_{k}_attention", "C = torch.backends.cuda\n"
       f"r = C.can_use_{k}_attention(sdpa_params()); assert isinstance(r, bool)\n"
       "flash, eff = C.can_use_flash_attention(sdpa_params()), C.can_use_efficient_attention(sdpa_params())\n"
       "assert not (flash and eff), (flash, eff)  # one kernel runs (none if the Owner turned them off)\n"
       "assert C.can_use_flash_attention(sdpa_params(torch.float32)) is False") for k in ("flash", "efficient")],
    ("torch.backends.cuda.can_use_cudnn_attention", "assert torch.backends.cuda.can_use_cudnn_attention(sdpa_params()) "
     "is False  # the worker never runs cuDNN attention"),
] + [
    ("torch.backends.cudnn.is_acceptable", "assert torch.backends.cudnn.is_acceptable(x()) is True"),
])
_group(2, "CUDA Graph capture, replay, pools and hooks", [
    *[(f"{p}.CUDAGraph", f"g = {p}.CUDAGraph(); assert isinstance(g, torch.cuda.CUDAGraph)")
      for p in ("torch.cuda", "torch.cuda.graphs")],
    *[(f"{p}.CUDAGraph.{m}", f"g = {p}.CUDAGraph(); a = torch.ones(3, device='cuda')\n"
       "s = torch.cuda.Stream()\nwith torch.cuda.stream(s):\n    g.capture_begin(); b = a * 2; g.capture_end()\n"
       "a.copy_(torch.full((3,), 4.0, device='cuda')); g.replay(); same(b, torch.full((3,), 8.0))")
      for p in ("torch.cuda", "torch.cuda.graphs") for m in ("capture_begin", "capture_end", "replay")],
    *[(f, f"g = torch.cuda.CUDAGraph(); a = torch.ones(3, device='cuda')\nwith {f}(g):\n    b = a + 1\n"
       "a.fill_(5); g.replay(); same(b, torch.full((3,), 6.0))") for f in ("torch.cuda.graph", "torch.cuda.graphs.graph")],
    *[(f, f"assert {f}() is False\ng = torch.cuda.CUDAGraph(); seen = []\nwith torch.cuda.graph(g):\n"
       f"    seen.append({f}())\nassert seen == [True]")
      for f in ("torch.cuda.graphs.is_current_stream_capturing", "torch.cuda.is_current_stream_capturing",
                "torch._C._cuda_isCurrentStreamCapturing")],
    *[(f, "torch.manual_seed(0); m = torch.nn.Linear(3, 3)\nref = m(torch.ones(2, 3)).detach()\nm = m.cuda()\n"
       f"gm = {f}(m, (torch.randn(2, 3, device='cuda'),))\nsame(gm(torch.ones(2, 3, device='cuda')), ref, 1e-4)")
      for f in ("torch.cuda.graphs.make_graphed_callables", "torch.cuda.make_graphed_callables")],
    *[(f, f"p = {f}(); g = torch.cuda.CUDAGraph(); a = torch.ones(2, device='cuda')\n"
       "with torch.cuda.graph(g, pool=p):\n    b = a + 1\na.fill_(5.0); g.replay(); same(b, torch.full((2,), 6.0))")
      for f in ("torch.cuda.graph_pool_handle", "torch.cuda.graphs.graph_pool_handle")],
    ("torch.accelerator.Graph", "g = torch.accelerator.Graph(); a = torch.ones(2, device='cuda')\n"
     "s = torch.cuda.Stream()\nwith torch.cuda.stream(s):\n    g.capture_begin(); b = a * 3; g.capture_end()\n"
     "g.replay(); same(b, torch.full((2,), 3.0))"),
    *_graph_rows("torch.cuda"),
    *_graph_rows("torch.cuda.graphs"),
    *[(f"torch.cuda.graphs.register_graph_{k}_hook", f"seen = []\nh = torch.cuda.graphs.register_graph_{k}_hook("
       "lambda *a: seen.append(1))\ntry:\n    g, a, b = captured(); g.replay(); g.reset()\nfinally:\n    h.remove()\n"
       "assert seen, 'hook not called'")
      for k in ("capture_end", "capture_start", "destroy", "instantiate", "replay_end", "replay_start")],
])
_group(2, "NVTX annotations", [
    ("torch.cuda.nvtx.range_pop", "torch.cuda.nvtx.range_push('a'); torch.cuda.nvtx.range_pop()"),
    ("torch.cuda.nvtx.range_push", "torch.cuda.nvtx.range_push('a'); torch.cuda.nvtx.range_pop()"),
    ("torch.cuda.nvtx.mark", "torch.cuda.nvtx.mark('m')"),
    ("torch.cuda.nvtx.range", "with torch.cuda.nvtx.range('r'):\n    same(remote(x() + 1), torch.arange(6.0).reshape(2, 3) + 1)"),
    ("torch.cuda.nvtx.range_end", "torch.cuda.nvtx.range_end(torch.cuda.nvtx.range_start('a'))"),
    ("torch.cuda.nvtx.range_start", "torch.cuda.nvtx.range_end(torch.cuda.nvtx.range_start('a'))"),
])
_group(2, "CUDA profiling and kernel annotations", [
    ("torch.profiler.profile(..., activities=[CPU, CUDA])",
     "from torch.profiler import ProfilerActivity, profile\na = torch.randn(256, 256, device='cuda')\n"
     "with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:\n    (a @ a).sum().item()\n"
     "k = [e for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]\n"
     "assert k, 'no kernels of the Owner'"),
    ("torch.autograd.profiler.profile(use_device='cuda')", "a = torch.randn(256, 256, device='cuda')\n"
     "with torch.autograd.profiler.profile(use_device='cuda') as p:\n    (a @ a).sum().item()\n"
     "assert [e for e in p.function_events if e.device_type == torch.autograd.DeviceType.CUDA]"),
    ("torch.cuda.profiler.profile", "with torch.cuda.profiler.profile():\n    same(remote(x() + 1), torch.arange(6.0).reshape(2, 3) + 1)"),
    ("torch.cuda.profiler.start", "torch.cuda.profiler.start(); torch.cuda.profiler.stop()"),
    ("torch.cuda.profiler.stop", "torch.cuda.profiler.start(); torch.cuda.profiler.stop()"),
    ("torch.cuda.graph_annotations.get_kernel_py_stacks",
     "assert dict(torch.cuda.graph_annotations.get_kernel_py_stacks()) == {}"),
    ("torch.cuda.graph_annotations.mark_kernels", "g = torch.cuda.CUDAGraph(); a = torch.ones(2, device='cuda')\n"
     "with torch.cuda.graph(g, enable_annotations=True):\n    with torch.cuda.graph_annotations.mark_kernels('p'):\n"
     "        b = a * 5\ng.replay(); same(b, torch.full((2,), 5.0))"),
])
_LEGACY = {"Float": "float32", "BFloat16": "bfloat16", "Bool": "bool", "Byte": "uint8", "Char": "int8",
           "Double": "float64", "Half": "float16", "Int": "int32", "Long": "int64", "Short": "int16"}
_group(2, "Legacy CUDA tensor constructors and defaults", [
    ("torch.cuda.FloatTensor", "t = torch.cuda.FloatTensor([1, 2]); same(remote(t), torch.tensor([1.0, 2.0]))\n"
     "assert isinstance(t, torch.cuda.FloatTensor)"),
    ("torch.set_default_tensor_type(torch.cuda.FloatTensor)", "torch.set_default_tensor_type(torch.cuda.FloatTensor)\n"
     "try:\n    remote(torch.zeros(2))\nfinally:\n    torch.set_default_tensor_type(torch.FloatTensor)\n"
     "assert torch.zeros(1).device.type == 'cpu'"),
    *[(f"torch.cuda.{k}Tensor", f"t = torch.cuda.{k}Tensor(2)\nassert remote(t).dtype == torch.{v} and t.shape == (2,)")
      for k, v in _LEGACY.items() if k != "Float"],
])
_limited(2, "Sparse, nested and quantized layouts", [
    ("torch.sparse_coo_tensor", "torch.sparse_coo_tensor([[0, 1]], [1.0, 2.0], (3,), device='cuda')", {"error": ("issues/327",)}),
    ("torch.nested.as_nested_tensor", "torch.nested.as_nested_tensor([torch.ones(2, device='cuda'), "
     "torch.ones(3, device='cuda')])", {"error": ("issues/327",)}),
    ("torch.nested.nested_tensor", "torch.nested.nested_tensor([torch.ones(2), torch.ones(3)], device='cuda')",
     {"error": ("issues/327",)}),
    ("torch.quantize_per_tensor", "torch.quantize_per_tensor(torch.ones(2, device='cuda'), 0.1, 0, torch.qint8)",
     {"error": ("issues/327",)}),
    ("torch.sparse_csr_tensor", "torch.sparse_csr_tensor([0, 1], [0], [1.0], (1, 1), device='cuda')",
     {"error": ("issues/327",)}),
])
_group(2, "Conjugate views", [
    ("torch.as_strided [conjugate view]", "c = torch.tensor([1 + 1j, 2 - 1j, 3j])\nv = c.to('cuda').conj()\n"
     "same(v.as_strided((2,), (1,), 1), c.conj().as_strided((2,), (1,), 1))"),
    ("torch.is_conj [conjugate view]", "v = torch.tensor([1 + 1j]).to('cuda').conj()\n"
     "assert torch.is_conj(v) and v.is_conj() and not torch.is_conj(v.resolve_conj())"),
])
_group(2, "CUDA synchronization debugging", [
    ("torch.cuda.get_sync_debug_mode", "assert torch.cuda.get_sync_debug_mode() == 0"),
    ("torch.cuda.set_sync_debug_mode", "torch.cuda.set_sync_debug_mode('warn')\ntry:\n"
     "    with warnings.catch_warnings(record=True) as w:\n        warnings.simplefilter('always'); x().sum().item()\n"
     "    assert w, 'no sync warning'\nfinally:\n    torch.cuda.set_sync_debug_mode(0)"),
    ("torch._C._cuda_get_sync_debug_mode", "assert torch._C._cuda_get_sync_debug_mode() == 0"),
    ("torch._C._cuda_set_sync_debug_mode", "torch._C._cuda_set_sync_debug_mode(1)\ntry:\n"
     "    assert torch.cuda.get_sync_debug_mode() == 1\nfinally:\n    torch._C._cuda_set_sync_debug_mode(0)"),
])
_group(2, "Private initialization and device bindings with a logical analogue", [
    ("torch._C._cuda_exchangeDevice", "assert torch._C._cuda_exchangeDevice(0) == 0"),
    ("torch._C._cuda_getDevice", "assert torch._C._cuda_getDevice() == 0"),
    ("torch._C._cuda_getDeviceCount", "assert torch._C._cuda_getDeviceCount() == 1"),
    ("torch._C._cuda_hasPrimaryContext", "remote(x()); assert torch._C._cuda_hasPrimaryContext(0) in (True, False)"),
    ("torch._C._cuda_isInBadFork", "assert torch._C._cuda_isInBadFork() is False"),
    ("torch._C._cuda_maybeExchangeDevice", "assert torch._C._cuda_maybeExchangeDevice(0) == 0"),
    ("torch._C._cuda_setDevice", "torch._C._cuda_setDevice(0); assert torch.cuda.current_device() == 0"),
    ("torch._C._cuda_synchronize", "y = x() * 2; torch._C._cuda_synchronize(); same(y, torch.arange(6.0).reshape(2, 3) * 2)"),
    ("torch.cuda._lazy_init", "torch.cuda._lazy_init(); same(remote(x()), torch.arange(6.0).reshape(2, 3))"),
])
_group(2, "CUDA status-to-error helpers", [
    ("torch.cuda.check_error", "torch.cuda.check_error(0)\ntry:\n    torch.cuda.check_error(2)\n"
     "except torch.cuda.CudaError as e:\n    assert '2' in str(e)\nelse:\n    raise AssertionError('no CudaError')"),
    ("torch.cuda.CudaError", "assert issubclass(torch.cuda.CudaError, RuntimeError) and str(torch.cuda.CudaError(2))"),
    ("torch.cuda.profiler.check_error", "torch.cuda.profiler.check_error(0)"),
])
_group(2, "Graph annotation metadata", [
    ("torch.cuda.graph_annotations.clear_kernel_annotations", "torch.cuda.graph_annotations.clear_kernel_annotations()"),
    ("torch.cuda.graph_annotations.dump_kernel_py_stacks", "import gzip, json\np = tmp('s.json.gz')\n"
     "torch.cuda.graph_annotations.dump_kernel_py_stacks(p); assert json.load(gzip.open(p, 'rt')) == {}"),
    ("torch.cuda.graph_annotations.get_kernel_annotations",
     "assert dict(torch.cuda.graph_annotations.get_kernel_annotations()) == {}"),
    ("torch.cuda.graph_annotations.is_available", "assert torch.cuda.graph_annotations.is_available() is False"),
])

# ----------------------------------------------------------------------------- 3. security tradeoffs

_GPU_INFO = {"allow": "gpu-info"}
_group(3, "Device-wide memory queries", [
    *[(f, f"free, total = {f}(); assert 0 <= free <= total, (free, total)\n"
       "assert total == torch.cuda.get_device_properties(0).total_memory", _GPU_INFO)
      for f in ("torch.cuda.mem_get_info", "torch.cuda.memory.mem_get_info", "torch.accelerator.get_memory_info",
                "torch.accelerator.memory.get_memory_info")],
    ("torch.cuda.device_memory_used", "u = torch.cuda.device_memory_used(); assert isinstance(u, int) and u > 0",
     _GPU_INFO),
])
_group(3, "Physical GPU telemetry", [
    (f"torch.cuda.{f}", f"v = torch.cuda.{f}(); assert isinstance(v, int) and v >= 0, v", _GPU_INFO)
    for f in ("memory_usage", "utilization", "temperature", "clock_rate", "power_draw")
])
_group(3, "Per-process memory fractions", [
    *[(f"{p}.set_per_process_memory_fraction", f"{p}.set_per_process_memory_fraction(0.5)\ntry:\n"
       "    assert torch.cuda.get_per_process_memory_fraction() == 0.5\nfinally:\n"
       f"    {p}.set_per_process_memory_fraction(1.0)") for p in ("torch.cuda.memory", "torch.cuda")],
    *[(f"{p}.get_per_process_memory_fraction", f"assert {p}.get_per_process_memory_fraction() == 1.0")
      for p in ("torch.cuda", "torch.cuda.memory")],
    ("torch._C._cuda_getMemoryFraction", "assert torch._C._cuda_getMemoryFraction(0) == 1.0"),
    ("torch._C._cuda_setMemoryFraction", "torch._C._cuda_setMemoryFraction(0.5, 0)\ntry:\n"
     "    assert torch.cuda.get_per_process_memory_fraction() == 0.5\nfinally:\n"
     "    torch._C._cuda_setMemoryFraction(1.0, 0)"),
])
_HISTORY_ON = "torch.cuda.memory._record_memory_history()\ntry:\n    y = x() * 2\n"
_HISTORY_OFF = "\nfinally:\n    torch.cuda.memory._record_memory_history(None)"
_group(3, "Allocator snapshots, histories, callbacks and state", [
    *[(f, f"remote(x()); s = {f}(); assert isinstance(s, list) and s, s")
      for f in ("torch.cuda.memory.memory_snapshot", "torch.cuda.memory_snapshot")],
    ("torch.cuda.memory._dump_snapshot", _HISTORY_ON + "    p = tmp('s.pickle'); torch.cuda.memory._dump_snapshot(p)\n"
     "    assert os.path.getsize(p) > 0" + _HISTORY_OFF),
    ("torch.cuda.memory._record_memory_history", _HISTORY_ON + "    s = torch.cuda.memory._snapshot()\n"
     "    assert any(t for t in s['device_traces']), 'no history'" + _HISTORY_OFF),
    ("torch.cuda.memory._snapshot", "remote(x()); s = torch.cuda.memory._snapshot()\n"
     "assert 'segments' in s and 'device_traces' in s"),
    ("torch._C._cuda_attach_out_of_memory_observer", "torch._C._cuda_attach_out_of_memory_observer(lambda *a: None)"),
    ("torch._C._cuda_getAllocator", "assert torch._C._cuda_getAllocator() is not None"),
    ("torch._C._cuda_getMemoryMetadata", "torch._C._cuda_setMemoryMetadata('a16')\ntry:\n"
     "    assert torch._C._cuda_getMemoryMetadata() == 'a16'\nfinally:\n    torch._C._cuda_setMemoryMetadata('')"),
    ("torch._C._cuda_isHistoryEnabled", "assert torch._C._cuda_isHistoryEnabled() is False\n"
     + _HISTORY_ON + "    assert torch._C._cuda_isHistoryEnabled() is True" + _HISTORY_OFF),
    ("torch._C._cuda_memoryMetadataSupported", "assert isinstance(torch._C._cuda_memoryMetadataSupported(), bool)"),
    ("torch._C._cuda_memorySnapshot", "remote(x()); s = torch._C._cuda_memorySnapshot(None)\n"
     "assert 'segments' in s"),
    ("torch._C._cuda_record_memory_history", "torch._C._cuda_record_memory_history('all', 'all', 'all', 1000, False, "
     "False, False, [], False, True)\ntry:\n    y = x() * 2\n    assert torch._C._cuda_isHistoryEnabled()\nfinally:\n"
     "    torch._C._cuda_record_memory_history(None, None, 'all', 0, False, False, False, [], False, True)"),
    ("torch._C._cuda_record_memory_history_legacy", "torch._C._cuda_record_memory_history_legacy(True, True, 1000, "
     "True, False, False, False, False, [], False, True)\ntry:\n    y = x() * 2\n"
     "    assert torch._C._cuda_isHistoryEnabled()\nfinally:\n"
     "    torch._C._cuda_record_memory_history_legacy(False, False, 0, False, False, False, False, False, [], False, True)"),
    ("torch._C._cuda_setMemoryMetadata", "torch._C._cuda_setMemoryMetadata('a16')\ntry:\n"
     "    assert torch._C._cuda_getMemoryMetadata() == 'a16'\nfinally:\n    torch._C._cuda_setMemoryMetadata('')"),
])
_limited(3, "Allocator snapshots, histories, callbacks and state", [
    ("torch._C._cuda_allocationTraceback", "torch._C._cuda_allocationTraceback(0, 0)"),
    ("torch._C._cuda_annotateMemory", "torch._C._cuda_annotateMemory(0, 'x')"),
    ("torch._C._cuda_CUDAAllocator_AllocatorState", "torch._C._cuda_CUDAAllocator_AllocatorState()"),
    ("torch._C._cuda_getCheckpointState", "torch._C._cuda_getCheckpointState(0, (0, 0))"),
    ("torch._C._cuda_setCheckpointPoolState", "torch._C._cuda_setCheckpointPoolState(0, None, [], [])"),
])
_group(3, "Custom memory pool control using the default allocator", [
    *[(f"{p}.MemPool", f"pool = {p}.MemPool()\nwith torch.cuda.use_mem_pool(pool):\n    t = torch.zeros(1024, device='cuda')\n"
       "same(t, torch.zeros(1024)); assert pool.id") for p in ("torch.cuda.memory", "torch.cuda")],
    *[(f"{p}.use_mem_pool", f"pool = torch.cuda.MemPool()\nwith {p}.use_mem_pool(pool):\n"
       "    t = torch.zeros(1024, device='cuda')\nassert pool.use_count() >= 1") for p in ("torch.cuda.memory", "torch.cuda")],
    *[(f"{p}.MemPool.snapshot", f"pool = {p}.MemPool()\nwith torch.cuda.use_mem_pool(pool):\n"
       "    t = torch.zeros(1024, device='cuda')\ns = pool.snapshot(); assert isinstance(s, list) and s")
      for p in ("torch.cuda.memory", "torch.cuda")],
    *[(f"{p}.MemPool.use_count", f"pool = {p}.MemPool(); assert pool.use_count() >= 1")
      for p in ("torch.cuda.memory", "torch.cuda")],
    ("torch._C._cuda_beginAllocateCurrentStreamToPool", "pool = torch.cuda.MemPool(); g = torch.cuda.CUDAGraph()\n"
     "a = torch.ones(4, device='cuda'); s = torch.cuda.Stream()\nwith torch.cuda.stream(s):\n"
     "    g.capture_begin()\n    torch._C._cuda_beginAllocateCurrentStreamToPool(0, pool.id)\n    b = a + 1\n"
     "    torch._C._cuda_endAllocateToPool(0, pool.id)\n    g.capture_end()\n"
     "g.replay(); same(b, torch.full((4,), 2.0))\n"
     "try:\n    torch._C._cuda_beginAllocateCurrentStreamToPool(0, pool.id)\nexcept RuntimeError as e:\n"
     "    assert 'capture' in str(e)  # as natively, only while capturing\nelse:\n"
     "    raise AssertionError('outside a capture')"),
])
_limited(3, "Custom memory pool control using the default allocator", [
    ("torch._C._cuda_checkPoolLiveAllocations", "torch._C._cuda_checkPoolLiveAllocations(0, (0, 0), set())"),
])
_group(3, "Allocator caching controls", [
    *[(f"{p}.caching_allocator_enable", f"{p}.caching_allocator_enable(False)\ntry:\n"
       "    assert torch._C._cuda_cudaCachingAllocator_is_enabled() is False; remote(x())\nfinally:\n"
       f"    {p}.caching_allocator_enable(True)") for p in ("torch.cuda", "torch.cuda.memory")],
    ("torch._C._cuda_cudaCachingAllocator_enable", "torch._C._cuda_cudaCachingAllocator_enable(False)\ntry:\n"
     "    assert torch._C._cuda_cudaCachingAllocator_is_enabled() is False\nfinally:\n"
     "    torch._C._cuda_cudaCachingAllocator_enable(True)"),
    ("torch._C._cuda_cudaCachingAllocator_is_enabled", "assert torch._C._cuda_cudaCachingAllocator_is_enabled() is True"),
    *[(f"{p}.caching_allocator_disabled", f"with {p}.caching_allocator_disabled():\n"
       "    assert torch._C._cuda_cudaCachingAllocator_is_enabled() is False; remote(x())\n"
       "assert torch._C._cuda_cudaCachingAllocator_is_enabled() is True") for p in ("torch.cuda", "torch.cuda.memory")],
])
_group(3, "Graph debug data and dumps", [
    *[(f"{p}.CUDAGraph.{m}", f"g, a, b = captured({p}.CUDAGraph, keep_graph=True)\n" + body)
      for p in ("torch.cuda", "torch.cuda.graphs") for m, body in (
          ("debug_dump", "p = tmp('g.dot'); g.debug_dump(p); assert open(p).read().startswith('digraph')"),
          ("enable_debug_mode", "g.enable_debug_mode(); replays(g, a, b)"),
          ("get_graph_data", "g.instantiate(); d = g.get_graph_data(); assert [n['kernel_name'] for n in d['nodes']]"))],
])
_group(3, "Worker tuning and numerical controls", [
    ("torch.cuda.tunable.enable", "torch.cuda.tunable.enable(True)\ntry:\n    assert torch.cuda.tunable.is_enabled()\n"
     "finally:\n    torch.cuda.tunable.enable(False)", {"allow": "tuning"}),
    ("torch.cuda.tunable.get_results", "assert isinstance(torch.cuda.tunable.get_results(), tuple)"),
    ("torch.cuda.tunable.is_enabled", "assert torch.cuda.tunable.is_enabled() is False"),
    ("torch.cuda.tunable.tuning_enable", "torch.cuda.tunable.tuning_enable(False)\ntry:\n"
     "    assert torch.cuda.tunable.tuning_is_enabled() is False\nfinally:\n    torch.cuda.tunable.tuning_enable(True)"),
    ("torch.cuda.tunable.tuning_is_enabled", "assert torch.cuda.tunable.tuning_is_enabled() is True"),
    ("torch._C._cuda_get_conv_benchmark_empty_cache", "assert isinstance(torch._C._cuda_get_conv_benchmark_empty_cache(), bool)"),
    ("torch._C._cuda_get_cudnn_benchmark_limit", "assert torch._C._cuda_get_cudnn_benchmark_limit() >= 0"),
    ("torch._C._cuda_getCublasLtWorkspaceSize", "assert torch._C._cuda_getCublasLtWorkspaceSize() > 0"),
    ("torch._C._cuda_getCublasWorkspaceSize", "assert torch._C._cuda_getCublasWorkspaceSize() > 0"),
    ("torch._C._cuda_resetCublasLtWorkspaceSize", "torch._C._cuda_resetCublasLtWorkspaceSize()"),
    ("torch._C._cuda_resetCublasWorkspaceSize", "torch._C._cuda_resetCublasWorkspaceSize()"),
    ("torch._C._cuda_set_cudnn_benchmark_limit", "old = torch._C._cuda_get_cudnn_benchmark_limit()\n"
     "torch._C._cuda_set_cudnn_benchmark_limit(3)\ntry:\n    assert torch._C._cuda_get_cudnn_benchmark_limit() == 3\n"
     "finally:\n    torch._C._cuda_set_cudnn_benchmark_limit(old)"),
    ("torch._C._cuda_setCublasLtWorkspaceSize", "old = torch._C._cuda_getCublasLtWorkspaceSize()\n"
     "torch._C._cuda_setCublasLtWorkspaceSize(1 << 20)\ntry:\n    assert torch._C._cuda_getCublasLtWorkspaceSize() == 1 << 20\n"
     "    remote(x() @ x().T)\nfinally:\n    torch._C._cuda_setCublasLtWorkspaceSize(old)"),
    ("torch._C._cuda_setCublasWorkspaceSize", "old = torch._C._cuda_getCublasWorkspaceSize()\n"
     "torch._C._cuda_setCublasWorkspaceSize(1 << 20)\ntry:\n    assert torch._C._cuda_getCublasWorkspaceSize() == 1 << 20\n"
     "    remote(x() @ x().T)\nfinally:\n    torch._C._cuda_setCublasWorkspaceSize(old)"),
    ("torch._C._cuda_tunableop_clear_all", "torch._C._cuda_tunableop_clear_all()"),
    ("torch._C._cuda_tunableop_enable", "torch._C._cuda_tunableop_enable(True)\ntry:\n"
     "    assert torch._C._cuda_tunableop_is_enabled()\nfinally:\n    torch._C._cuda_tunableop_enable(False)",
     {"allow": "tuning"}),
    ("torch._C._cuda_tunableop_get_cublaslt_requested_algo_count",
     "assert torch._C._cuda_tunableop_get_cublaslt_requested_algo_count() >= 0"),
    ("torch._C._cuda_tunableop_get_filename", "assert isinstance(torch._C._cuda_tunableop_get_filename(), str)"),
    ("torch._C._cuda_tunableop_get_max_tuning_duration", "assert torch._C._cuda_tunableop_get_max_tuning_duration() >= 0"),
    ("torch._C._cuda_tunableop_get_max_tuning_iterations",
     "assert torch._C._cuda_tunableop_get_max_tuning_iterations() >= 0"),
    ("torch._C._cuda_tunableop_get_results", "assert isinstance(torch._C._cuda_tunableop_get_results(), tuple)"),
    ("torch._C._cuda_tunableop_get_validators", "assert isinstance(torch._C._cuda_tunableop_get_validators(), tuple)"),
    ("torch._C._cuda_tunableop_is_enabled", "assert torch._C._cuda_tunableop_is_enabled() is False"),
    ("torch._C._cuda_tunableop_pop_dynamic_dims_mask", "h = torch._C._cuda_tunableop_push_dynamic_dims_mask(1)\n"
     "torch._C._cuda_tunableop_pop_dynamic_dims_mask(h)"),
    ("torch._C._cuda_tunableop_push_dynamic_dims_mask", "old = torch._C._cuda_tunableop_push_dynamic_dims_mask(1)\n"
     "torch._C._cuda_tunableop_pop_dynamic_dims_mask(old)"),
    *[(f"torch._C._cuda_tunableop_set_{k}", f"old = torch._C._cuda_tunableop_get_{k}()\n"
       f"torch._C._cuda_tunableop_set_{k}({v})\ntry:\n    assert torch._C._cuda_tunableop_get_{k}() == {v}\nfinally:\n"
       f"    torch._C._cuda_tunableop_set_{k}(old)")
      for k, v in (("cublaslt_requested_algo_count", 3), ("max_tuning_duration", 7), ("max_tuning_iterations", 9))],
    ("torch._C._cuda_tunableop_set_numerical_check_tolerances",
     "torch._C._cuda_tunableop_set_numerical_check_tolerances(False, 1e-5, 1e-5)"),
    ("torch._C._cuda_tunableop_tuning_enable", "torch._C._cuda_tunableop_tuning_enable(False)\ntry:\n"
     "    assert torch._C._cuda_tunableop_tuning_is_enabled() is False\nfinally:\n"
     "    torch._C._cuda_tunableop_tuning_enable(True)"),
    ("torch._C._cuda_tunableop_tuning_is_enabled", "assert torch._C._cuda_tunableop_tuning_is_enabled() is True"),
    ("torch._C._cuda_tunableop_wildcard_fallback_enable", "torch._C._cuda_tunableop_wildcard_fallback_enable(True)\n"
     "try:\n    assert torch._C._cuda_tunableop_wildcard_fallback_is_enabled() is True\nfinally:\n"
     "    torch._C._cuda_tunableop_wildcard_fallback_enable(False)"),
    ("torch._C._cuda_tunableop_wildcard_fallback_is_enabled",
     "assert torch._C._cuda_tunableop_wildcard_fallback_is_enabled() is False"),
    ("torch.cuda.tunable.dynamic_dims_mask", "with torch.cuda.tunable.dynamic_dims_mask(1):\n"
     "    same(remote(x() @ x().T), torch.arange(6.0).reshape(2, 3) @ torch.arange(6.0).reshape(2, 3).T)"),
    *[(f"torch.cuda.tunable.{f}", f"assert torch.cuda.tunable.{f}() >= 0")
      for f in ("get_cublaslt_requested_algo_count", "get_max_tuning_duration", "get_max_tuning_iterations")],
    ("torch.cuda.tunable.get_rotating_buffer_size", "assert torch.cuda.tunable.get_rotating_buffer_size() >= 0"),
    ("torch.cuda.tunable.get_validators", "assert isinstance(torch.cuda.tunable.get_validators(), tuple)"),
    ("torch.cuda.tunable.record_untuned_enable", "torch.cuda.tunable.record_untuned_enable(True)\ntry:\n"
     "    assert torch.cuda.tunable.record_untuned_is_enabled() is True\nfinally:\n"
     "    torch.cuda.tunable.record_untuned_enable(False)"),
    ("torch.cuda.tunable.record_untuned_is_enabled", "assert torch.cuda.tunable.record_untuned_is_enabled() is False"),
    *[(f"torch.cuda.tunable.set_{k}", f"old = torch.cuda.tunable.get_{k}()\ntorch.cuda.tunable.set_{k}({v})\ntry:\n"
       f"    assert torch.cuda.tunable.get_{k}() == {v}\nfinally:\n    torch.cuda.tunable.set_{k}(old)")
      for k, v in (("cublaslt_requested_algo_count", 3), ("max_tuning_duration", 7), ("max_tuning_iterations", 9))],
    # Set in MB; PyTorch's getter returns bytes (its docstring says kilobytes).
    ("torch.cuda.tunable.set_rotating_buffer_size", "old = torch.cuda.tunable.get_rotating_buffer_size()\n"
     "torch.cuda.tunable.set_rotating_buffer_size(2)\ntry:\n"
     "    assert torch.cuda.tunable.get_rotating_buffer_size() == 2 << 20\nfinally:\n"
     "    torch.cuda.tunable.set_rotating_buffer_size(old >> 20)"),
    ("torch.cuda.tunable.set_filename", "old = torch.cuda.tunable.get_filename(); p = tmp('r%d.csv')\n"
     "torch.cuda.tunable.set_filename(p)\ntry:\n    assert torch.cuda.tunable.get_filename().startswith(p[:-6])\n"
     "finally:\n    torch.cuda.tunable.set_filename(old)"),
    ("torch.cuda.tunable.set_numerical_check_tolerances",
     "torch.cuda.tunable.set_numerical_check_tolerances(False, 1e-5, 1e-5)"),
    ("torch.cuda.tunable.wildcard_fallback_enable", "torch.cuda.tunable.wildcard_fallback_enable(True)\ntry:\n"
     "    assert torch.cuda.tunable.wildcard_fallback_is_enabled() is True\nfinally:\n"
     "    torch.cuda.tunable.wildcard_fallback_enable(False)"),
    ("torch.cuda.tunable.wildcard_fallback_is_enabled",
     "assert torch.cuda.tunable.wildcard_fallback_is_enabled() is False"),
])
_group(3, "Tuning buffers and file-backed tuning", [
    ("torch._C._cuda_tunableop_get_rotating_buffer_size", "assert torch._C._cuda_tunableop_get_rotating_buffer_size() >= 0"),
    ("torch._C._cuda_tunableop_read_file", "assert torch._C._cuda_tunableop_read_file(tmp('none.csv')) is False"),
    ("torch._C._cuda_tunableop_set_filename", "old = torch._C._cuda_tunableop_get_filename()\n"
     "torch._C._cuda_tunableop_set_filename(tmp('r.csv'), False)\ntry:\n"
     "    assert torch._C._cuda_tunableop_get_filename().endswith('r.csv')\nfinally:\n"
     "    torch._C._cuda_tunableop_set_filename(old, False)"),
    ("torch._C._cuda_tunableop_set_rotating_buffer_size", "old = torch._C._cuda_tunableop_get_rotating_buffer_size()\n"
     "torch._C._cuda_tunableop_set_rotating_buffer_size(2)\ntry:\n"
     "    assert torch._C._cuda_tunableop_get_rotating_buffer_size() == 2 << 20\nfinally:\n"
     "    torch._C._cuda_tunableop_set_rotating_buffer_size(old >> 20)"),
    ("torch.cuda.tunable.get_filename", "assert isinstance(torch.cuda.tunable.get_filename(), str)"),
    ("torch.cuda.tunable.read_file", "assert torch.cuda.tunable.read_file(tmp('none.csv')) is False"),
    ("torch.cuda.tunable.tune_gemm_in_file", "p = tmp('untuned.csv'); open(p, 'w').write('')\n"
     "torch.cuda.tunable.enable(True)\ntry:\n    torch.cuda.tunable.tune_gemm_in_file(p)\nfinally:\n"
     "    torch.cuda.tunable.enable(False)", {"allow": "tuning"}),
])
_group(3, "Device sleep", [
    ("torch._C._cuda_sleep", "torch._C._cuda_sleep(1000); torch.cuda.synchronize()", {"allow": "sleep"}),
    ("torch.cuda._sleep", "torch.cuda._sleep(1000); torch.cuda.synchronize()", {"allow": "sleep"}),
])
_GREEN = {
    "GreenContext": "c = {G}.create(num_sms=8); assert isinstance(c, {G}) and c.sm_count == 8",
    "GreenContext.create": "c = {G}.create(num_sms=8); assert c.sm_count == 8",
    "GreenContext.max_workqueue_concurrency": "assert {G}.max_workqueue_concurrency() > 0",
    "GreenContext.pop_context": "c = {G}.create(num_sms=8); c.set_context()\ntry:\n    y = x() * 2\nfinally:\n"
                                "    c.pop_context()\nsame(y, torch.arange(6.0).reshape(2, 3) * 2)",
    "GreenContext.set_context": "c = {G}.create(num_sms=8); c.set_context()\ntry:\n    y = x() + 1\nfinally:\n"
                                "    c.pop_context()\nsame(y, torch.arange(6.0).reshape(2, 3) + 1)",
    "GreenContext.split": "cs = {G}.split(num_sms=(8, 8)); assert [c.sm_count for c in cs] == [8, 8]",
    "GreenContext.Stream": "c = {G}.create(num_sms=8); s = c.Stream()\nwith torch.cuda.stream(s):\n    y = x() * 3\n"
                           "torch.cuda.current_stream().wait_stream(s); same(y, torch.arange(6.0).reshape(2, 3) * 3)",
}
_group(3, "Green contexts and SM partitioning", [
    *[(f"torch.cuda.green_contexts.{k}", v.format(G="torch.cuda.green_contexts.GreenContext")) for k, v in _GREEN.items()],
    ("torch.cuda.green_contexts.is_localization_supported",
     "assert torch.cuda.green_contexts.is_localization_supported() in (False, True)"),
    ("torch.cuda.green_contexts.SMPartition.from_device", "p = torch.cuda.green_contexts.SMPartition.from_device()\n"
     "assert p.sm_count == torch.cuda.get_device_properties(0).multi_processor_count"),
    ("torch.cuda.green_contexts.SMPartition.split", "p = torch.cuda.green_contexts.SMPartition.from_device()\n"
     "(a,), rest = p.split(num_sms=8); assert a.sm_count == 8"),
    *[(f"torch.cuda.{k}", v.format(G="torch.cuda.GreenContext")) for k, v in _GREEN.items()],
])

# ----------------------------------------------------------------------------- 4. performance tradeoffs

_group(4, "Empty unused allocator cache", [
    (f, f"remote(x()); {f.removesuffix('()')}()") for f in ("torch.cuda.empty_cache()", "torch.cuda.memory.empty_cache",
                                                             "torch._C._cuda_emptyCache")
])
_STATS = ("torch.cuda.max_memory_allocated torch.cuda.memory.max_memory_allocated torch.cuda.memory.memory_allocated "
          "torch.cuda.memory_allocated() torch.cuda.max_memory_reserved torch.cuda.memory.max_memory_reserved "
          "torch.cuda.memory.memory_reserved torch.cuda.memory.memory_stats torch.cuda.memory.memory_summary "
          "torch.cuda.memory_reserved torch.cuda.memory_stats torch.cuda.memory_summary "
          "torch.accelerator.max_memory_allocated torch.accelerator.memory.max_memory_allocated "
          "torch.accelerator.memory.memory_allocated torch.accelerator.memory_allocated "
          "torch.accelerator.max_memory_reserved torch.accelerator.memory.max_memory_reserved "
          "torch.accelerator.memory.memory_reserved torch.accelerator.memory.memory_stats "
          "torch.accelerator.memory_reserved torch.accelerator.memory_stats torch.cuda.max_memory_cached "
          "torch.cuda.memory.max_memory_cached torch.cuda.memory.memory_cached "
          "torch.cuda.memory.memory_stats_as_nested_dict torch.cuda.memory_cached torch.cuda.memory_stats_as_nested_dict "
          "torch.cuda.host_memory_stats torch.cuda.host_memory_stats_as_nested_dict torch.cuda.memory.host_memory_stats "
          "torch.cuda.memory.host_memory_stats_as_nested_dict torch._C._cuda_hostMemoryStats "
          "torch._C._cuda_memoryStats").split()
_RESETS = ("torch.cuda.memory.reset_peak_memory_stats torch.cuda.reset_peak_memory_stats "
           "torch.cuda.memory.reset_accumulated_memory_stats torch.cuda.memory.reset_max_memory_allocated "
           "torch.cuda.reset_accumulated_memory_stats torch.cuda.reset_max_memory_allocated "
           "torch.cuda.memory.reset_max_memory_cached torch.cuda.reset_max_memory_cached "
           "torch._C._cuda_resetAccumulatedHostMemoryStats torch._C._cuda_resetAccumulatedMemoryStats "
           "torch._C._cuda_resetPeakHostMemoryStats torch._C._cuda_resetPeakMemoryStats "
           "torch.cuda.memory.reset_accumulated_host_memory_stats torch.cuda.memory.reset_peak_host_memory_stats "
           "torch.cuda.reset_accumulated_host_memory_stats torch.cuda.reset_peak_host_memory_stats").split()
_SESSION_COUNTERS = [
    "torch.cuda.max_memory_allocated", "torch.cuda.memory.max_memory_allocated", "torch.cuda.memory.memory_allocated",
    "torch.cuda.memory_allocated()", "torch.cuda.max_memory_reserved", "torch.cuda.memory.max_memory_reserved",
    "torch.cuda.memory.memory_reserved", "torch.cuda.memory.memory_stats", "torch.cuda.memory.memory_summary",
    "torch.cuda.memory.reset_peak_memory_stats", "torch.cuda.memory_reserved", "torch.cuda.memory_stats",
    "torch.cuda.memory_summary", "torch.cuda.reset_peak_memory_stats", "torch.accelerator.max_memory_allocated",
    "torch.accelerator.memory.max_memory_allocated", "torch.accelerator.memory.memory_allocated",
    "torch.accelerator.memory_allocated", "torch.accelerator.max_memory_reserved",
    "torch.accelerator.memory.max_memory_reserved", "torch.accelerator.memory.memory_reserved",
    "torch.accelerator.memory.memory_stats", "torch.accelerator.memory_reserved", "torch.accelerator.memory_stats",
    "torch.cuda.memory.reset_accumulated_memory_stats", "torch.cuda.memory.reset_max_memory_allocated",
    "torch.cuda.reset_accumulated_memory_stats", "torch.cuda.reset_max_memory_allocated", "torch.cuda.max_memory_cached",
    "torch.cuda.memory.max_memory_cached", "torch.cuda.memory.memory_cached",
    "torch.cuda.memory.memory_stats_as_nested_dict", "torch.cuda.memory.reset_max_memory_cached",
    "torch.cuda.memory_cached", "torch.cuda.memory_stats_as_nested_dict", "torch.cuda.reset_max_memory_cached",
    "torch.cuda.get_allocator_backend", "torch.cuda.host_memory_stats", "torch.cuda.host_memory_stats_as_nested_dict",
    "torch.cuda.memory.get_allocator_backend", "torch.cuda.memory.host_memory_stats",
    "torch.cuda.memory.host_memory_stats_as_nested_dict", "torch._C._cuda_getAllocatorBackend",
    "torch._C._cuda_hostMemoryStats", "torch._C._cuda_memoryStats", "torch._C._cuda_resetAccumulatedHostMemoryStats",
    "torch._C._cuda_resetAccumulatedMemoryStats", "torch._C._cuda_resetPeakHostMemoryStats",
    "torch._C._cuda_resetPeakMemoryStats", "torch.cuda.memory.caching_allocator_delete",
    "torch.cuda.memory.CUDAPluggableAllocator", "torch.cuda.memory.reset_accumulated_host_memory_stats",
    "torch.cuda.memory.reset_peak_host_memory_stats", "torch.cuda.reset_accumulated_host_memory_stats",
    "torch.cuda.reset_peak_host_memory_stats",
]
for _c in _SESSION_COUNTERS:
    _g = "Session allocator counters and resets"
    _f = _c.removesuffix("()")
    if _c in _STATS:
        _limited(4, _g, [(_c, f"{_f}()", {"error": _f})])
    elif _c in _RESETS:
        _group(4, _g, [(_c, f"remote(x()); {_f}()")])
    elif _c.endswith("get_allocator_backend") or _c.endswith("getAllocatorBackend"):
        _group(4, _g, [(_c, f"assert {_f}() == 'native'")])
    elif _c == "torch.cuda.memory.caching_allocator_delete":
        _limited(4, _g, [(_c, "torch.cuda.memory.caching_allocator_delete(0)")])
    elif _c == "torch.cuda.memory.CUDAPluggableAllocator":
        _limited(4, _g, [(_c, "torch.cuda.memory.CUDAPluggableAllocator('none.so', 'alloc', 'free')")])
    else:
        raise AssertionError(_c)

_EV = "e1 = {E}(enable_timing=True); e2 = {E}(enable_timing=True)\ne1.record(); y = x() @ x().T; e2.record()\n"
_group(4, "Session streams and events", [
    ("torch.cuda.Event", "e = torch.cuda.Event(); e.record(); e.synchronize(); assert e.query()"),
    *[(f"torch.cuda.Event.{m}", _EV.format(E="torch.cuda.Event") + body) for m, body in (
        ("elapsed_time", "e2.synchronize(); assert e1.elapsed_time(e2) >= 0"),
        ("record", "e2.synchronize(); assert e2.query()"))],
    ("torch.cuda.streams.Event", "e = torch.cuda.streams.Event(); e.record(); e.synchronize(); assert e.query()"),
    *[(f"torch.cuda.streams.Event.{m}", _EV.format(E="torch.cuda.streams.Event") + body) for m, body in (
        ("elapsed_time", "e2.synchronize(); assert e1.elapsed_time(e2) >= 0"),
        ("record", "e2.synchronize(); assert e2.query()"))],
    ("torch.cuda.current_stream", "s = torch.cuda.current_stream(); assert s == torch.cuda.default_stream()"),
    ("torch.cuda.Event.synchronize", "e = torch.cuda.Event(); y = x() * 2; e.record(); e.synchronize(); assert e.query()"),
    ("torch.cuda.stream", "s = torch.cuda.Stream()\nwith torch.cuda.stream(s):\n    assert torch.cuda.current_stream() == s\n"
     "    y = x() * 2\ntorch.cuda.current_stream().wait_stream(s); same(y, torch.arange(6.0).reshape(2, 3) * 2)"),
    ("torch.cuda.Stream", "s = torch.cuda.Stream()\nwith torch.cuda.stream(s):\n    y = x() + 1\n"
     "s.synchronize(); same(y, torch.arange(6.0).reshape(2, 3) + 1)"),
    ("torch.cuda.Stream.synchronize", "s = torch.cuda.Stream()\nwith torch.cuda.stream(s):\n    y = x() + 1\n"
     "s.synchronize(); assert s.query()"),
    ("torch.cuda.streams.Event.synchronize", "e = torch.cuda.streams.Event(); e.record(); e.synchronize(); assert e.query()"),
    ("torch.cuda.streams.Stream", "s = torch.cuda.streams.Stream()\nwith torch.cuda.stream(s):\n    y = x() + 1\n"
     "s.synchronize(); same(y, torch.arange(6.0).reshape(2, 3) + 1)"),
    ("torch.cuda.streams.Stream.synchronize", "s = torch.cuda.streams.Stream(); s.synchronize(); assert s.query()"),
    *[(f"{p}.Stream.record_event", f"s = {p}.Stream()\nwith torch.cuda.stream(s):\n    y = x() * 2\n"
       "e = s.record_event(); e.synchronize(); assert e.query()") for p in ("torch.cuda", "torch.cuda.streams")],
    ("torch.Tensor.record_stream", "s = torch.cuda.Stream(); y = x()\nwith torch.cuda.stream(s):\n    z = y * 2\n"
     "y.record_stream(s); del y; s.synchronize(); same(z, torch.arange(6.0).reshape(2, 3) * 2)"),
    ("torch.cuda.default_stream", "assert torch.cuda.default_stream() == torch.cuda.current_stream()"),
    ("torch.cuda.Event.query", "e = torch.cuda.Event(); e.record(); e.synchronize(); assert e.query() is True"),
    ("torch.cuda.Event.wait", "s = torch.cuda.Stream(); e = torch.cuda.Event(); y = x() * 2; e.record()\n"
     "e.wait(s)\nwith torch.cuda.stream(s):\n    z = y + 1\ns.synchronize(); same(z, torch.arange(6.0).reshape(2, 3) * 2 + 1)"),
    ("torch.cuda.set_stream", "s = torch.cuda.Stream(); d = torch.cuda.current_stream()\ntorch.cuda.set_stream(s)\n"
     "try:\n    assert torch.cuda.current_stream() == s\nfinally:\n    torch.cuda.set_stream(d)"),
    *[(f"{p}.Stream.{m}", f"s = {p}.Stream(); t = {p}.Stream()\nwith torch.cuda.stream(s):\n    y = x() * 2\n" + body)
      for p in ("torch.cuda", "torch.cuda.streams") for m, body in (
          ("wait_event", "e = s.record_event(); t.wait_event(e)\nwith torch.cuda.stream(t):\n    z = y + 1\n"
                         "t.synchronize(); same(z, torch.arange(6.0).reshape(2, 3) * 2 + 1)"),
          ("wait_stream", "t.wait_stream(s)\nwith torch.cuda.stream(t):\n    z = y + 1\n"
                          "t.synchronize(); same(z, torch.arange(6.0).reshape(2, 3) * 2 + 1)"))],
    *[(f"torch.cuda.streams.Event.{m}", body) for m, body in (
        ("query", "e = torch.cuda.streams.Event(); e.record(); e.synchronize(); assert e.query() is True"),
        ("wait", "s = torch.cuda.Stream(); e = torch.cuda.streams.Event(); y = x() * 2; e.record(); e.wait(s)\n"
                 "with torch.cuda.stream(s):\n    z = y + 1\ns.synchronize(); same(z, torch.arange(6.0).reshape(2, 3) * 2 + 1)"))],
    ("torch.Event(device='cuda')", "e = torch.Event(device='cuda'); e.record(); e.synchronize(); assert e.query()"),
    ("torch.Stream(device='cuda')", "s = torch.Stream(device='cuda')\nwith s:\n    y = x() + 1\n"
     "s.synchronize(); same(y, torch.arange(6.0).reshape(2, 3) + 1)"),
    ("torch.accelerator.current_stream", "assert torch.accelerator.current_stream() == torch.cuda.current_stream()"),
    ("torch.cuda.Stream.query", "s = torch.cuda.Stream(); s.synchronize(); assert s.query() is True"),
    ("torch.cuda.StreamContext", "s = torch.cuda.Stream()\nwith torch.cuda.StreamContext(s):\n"
     "    assert torch.cuda.current_stream() == s"),
    ("torch.cuda.streams.Stream.query", "s = torch.cuda.streams.Stream(); s.synchronize(); assert s.query() is True"),
    ("torch.accelerator.set_stream", "s = torch.cuda.Stream(); d = torch.cuda.current_stream()\n"
     "torch.accelerator.set_stream(s)\ntry:\n    assert torch.cuda.current_stream() == s\nfinally:\n"
     "    torch.accelerator.set_stream(d)"),
    ("torch._C._cuda_getCurrentStream", "assert isinstance(torch._C._cuda_getCurrentStream(0), tuple)"),
    ("torch._C._cuda_getDefaultStream", "assert isinstance(torch._C._cuda_getDefaultStream(0), tuple)"),
    ("torch._C._cuda_setStream", "s = torch.cuda.Stream(); d = torch.cuda.current_stream()\n"
     "torch._C._cuda_setStream(stream_id=s.stream_id, device_index=s.device_index, device_type=s.device_type)\n"
     "try:\n    assert torch.cuda.current_stream() == s\nfinally:\n    torch.cuda.set_stream(d)"),
])
_group(4, "Current worker RNG state", [
    *[(f, "torch.cuda.manual_seed(1)\n" f"st = {f}(); a = torch.rand(4, device='cuda').cpu()\n"
       "torch.cuda.set_rng_state(st if isinstance(st, torch.Tensor) else st[0])\n"
       "same(torch.rand(4, device='cuda'), a)") for f in (
        "torch.cuda.get_rng_state", "torch.cuda.random.get_rng_state", "torch.accelerator.random.get_rng_state")],
    *[(f, "torch.cuda.manual_seed(1)\n" f"st = {f.removesuffix('()')}(); assert isinstance(st, list) and len(st) == 1\n"
       "a = torch.rand(4, device='cuda').cpu(); torch.cuda.set_rng_state_all(st)\n"
       "same(torch.rand(4, device='cuda'), a)") for f in (
        "torch.cuda.get_rng_state_all()", "torch.cuda.random.get_rng_state_all", "torch.accelerator.random.get_rng_state_all")],
    *[(f, f"torch.cuda.manual_seed(1); st = torch.cuda.get_rng_state(); a = torch.rand(4, device='cuda').cpu()\n"
       f"{f}(st); same(torch.rand(4, device='cuda'), a)") for f in ("torch.cuda.random.set_rng_state",
                                                                    "torch.cuda.set_rng_state")],
    *[(f, f"torch.cuda.manual_seed(1); st = torch.cuda.get_rng_state_all(); a = torch.rand(4, device='cuda').cpu()\n"
       f"{f}(st); same(torch.rand(4, device='cuda'), a)") for f in ("torch.cuda.random.set_rng_state_all",
                                                                    "torch.cuda.set_rng_state_all")],
    ("torch.cuda._get_rng_state_offset", "torch.cuda.manual_seed(1); o = torch.cuda._get_rng_state_offset()\n"
     "torch.rand(4, device='cuda')  # dropped: it still advances the generator\n"
     "o2 = torch.cuda._get_rng_state_offset(); assert o2 == o + 4, (o, o2)"),
])
_group(4, "torch.compile with backend=eager", [
    ("torch.compile [eager with CUDA factory inside]", "f = torch.compile(lambda a: a + torch.ones(3, device='cuda'), "
     "backend='eager')\nsame(remote(f(x())), torch.arange(6.0).reshape(2, 3) + 1)"),
    ("torch.compile [eager]", "f = torch.compile(lambda a: a.cos() * 2, backend='eager')\n"
     "same(remote(f(x())), torch.arange(6.0).reshape(2, 3).cos() * 2)"),
])
_REF = "torch.arange(6.0).reshape(2, 3)"
_group(4, "Single-device parallel data movement", [
    *[(f, f"import torch.cuda.comm\n(a,) = {f}(x(), [0]); same(remote(a), {_REF})")
      for f in ("torch.cuda.comm.scatter", "torch.nn.parallel.comm.scatter")],
    ("torch.nn.parallel.gather", f"same(remote(torch.nn.parallel.gather([x()], 0)), {_REF})"),
    ("torch.nn.parallel.replicate", "m = torch.nn.Linear(3, 2).cuda(); (r,) = torch.nn.parallel.replicate(m, [0])\n"
     "same(r(x()), m(x()).detach().cpu(), 1e-5)"),
    ("torch.nn.parallel.scatter", f"(a,) = torch.nn.parallel.scatter(x(), [0]); same(remote(a), {_REF})"),
    ("torch.cuda.comm.broadcast", f"import torch.cuda.comm\n(a,) = torch.cuda.comm.broadcast({_REF}, [0])\n"
     f"same(remote(a), {_REF})"),
    ("torch.cuda.comm.gather", f"import torch.cuda.comm\nsame(remote(torch.cuda.comm.gather([x()], destination=0)), {_REF})"),
    ("torch.nn.parallel.comm.broadcast", f"(a,) = torch.nn.parallel.comm.broadcast({_REF}, [0]); same(remote(a), {_REF})"),
    ("torch.nn.parallel.comm.gather", f"same(remote(torch.nn.parallel.comm.gather([x()], destination=0)), {_REF})"),
    *[(f, f"import torch.cuda.comm\n((a, b),) = {f}([x(), x() + 1], [0]); same(remote(a), {_REF}); same(b, {_REF} + 1)")
      for f in ("torch.cuda.comm.broadcast_coalesced", "torch.nn.parallel.comm.broadcast_coalesced")],
])
_group(4, "Clearing worker cuBLAS workspaces", [
    ("torch._C._cuda_clearCublasWorkspaces", "remote(x() @ x().T); torch._C._cuda_clearCublasWorkspaces()"),
])
_group(4, "Reset worker host allocator counters", [
    ("torch._C._cuda_record_untuned_enable", "torch._C._cuda_record_untuned_enable(True)\ntry:\n"
     "    assert torch._C._cuda_record_untuned_is_enabled() is True\nfinally:\n"
     "    torch._C._cuda_record_untuned_enable(False)"),
    ("torch._C._cuda_record_untuned_is_enabled", "assert torch._C._cuda_record_untuned_is_enabled() is False"),
])

# ----------------------------------------------------------------------------- 5. native behavior reFLOP cannot reproduce

_limited(5, "NCCL process groups and collectives", [
    ("torch.distributed.init_process_group('nccl', ...)", "import torch.distributed as dist\n"
     "dist.init_process_group('nccl', init_method='tcp://127.0.0.1:1', rank=0, world_size=1)",
     {"error": "nccl"}),
    *[(f"torch.cuda.nccl.{f}", f"torch.cuda.nccl.{f}()")
      for f in ("all_reduce", "broadcast", "all_gather", "reduce", "reduce_scatter", "init_rank", "unique_id")],
])
_limited(5, "Actual CUDA-pinned Guest memory", [
    ("torch.empty [pin_memory=True]", "torch.empty(2, pin_memory=True)", {"error": "pin"}),
    ("torch.Tensor.pin_memory()", "torch.ones(2).pin_memory()", {"error": "pin_memory"}),
    ("torch.Tensor.pin_memory(device='cuda')", "torch.ones(2).pin_memory(device='cuda')", {"error": "pin_memory"}),
])
_limited(5, "DLPack and raw tensor addresses", [
    ("torch.from_dlpack", "torch.from_dlpack(x())", {"error": "dlpack"}),
    ("torch.Tensor.data_ptr", "x().data_ptr()", {"error": "data_ptr"}),
    ("torch.Tensor.__dlpack_device__", "x().__dlpack_device__()", {"error": "dlpack"}),
])
_limited(5, "External CUDA stream pointers", [
    *[(f"{p}.ExternalStream{m}", f"{p}.ExternalStream(1){call}", {"error": "ExternalStream"})
      for p in ("torch.cuda", "torch.cuda.streams") for m, call in (
          (".synchronize", ".synchronize()"), ("", ""), (".query", ".query()"), (".record_event", ".record_event()"),
          (".wait_event", ".wait_event(None)"), (".wait_stream", ".wait_stream(None)"))],
    ("torch.cuda.get_stream_from_external", "torch.cuda.get_stream_from_external(1)"),
    ("torch._C._cuda_getCurrentRawStream", "torch._C._cuda_getCurrentRawStream(0)"),
    ("torch._C._cuda_getStreamFromExternal", "torch._C._cuda_getStreamFromExternal(1, 0)"),
])
_limited(5, "Legacy CUDA Storage classes", [
    (f"torch.cuda.{k}Storage", f"torch.cuda.{k}Storage(2)")
    for k in ("BFloat16", "Bool", "Byte", "Char", "ComplexDouble", "ComplexFloat", "Double", "Float", "Half", "Int",
              "Long", "Short")
])
_limited(5, "Raw CUDA graph and executable handles", [
    (f"{p}.CUDAGraph.{m}", f"g, a, b = captured({p}.CUDAGraph, keep_graph=True); g.{m}()", {"error": m})
    for p in ("torch.cuda", "torch.cuda.graphs") for m in ("raw_cuda_graph", "raw_cuda_graph_exec")
])
_limited(5, "CUDA runtime and library handles", [
    (f, f"{f}()") for f in ("torch.cuda.cudart", "torch.cuda.current_blas_handle", "torch._C._cuda_getCurrentBlasHandle",
                            "torch._C._cuda_getCurrentSolverHandle", "torch.cuda.current_solver_handle",
                            "torch.cuda.profiler.cudart")
])
_limited(5, "CUDA IPC", [
    ("torch.cuda.ipc_collect", "torch.cuda.ipc_collect()"),
    ("torch._C._cuda_ipc_collect", "torch._C._cuda_ipc_collect()"),
    *[(f"{p}.Event.from_ipc_handle", f"{p}.Event.from_ipc_handle(0, bytes(64))", {"error": "ipc"})
      for p in ("torch.cuda", "torch.cuda.streams")],
    *[(f"{p}.Event.ipc_handle", f"{p}.Event(interprocess=True).ipc_handle()", {"error": "ipc"})
      for p in ("torch.cuda", "torch.cuda.streams")],
])
_limited(5, "Raw allocations and pluggable CUDA allocators", [
    ("torch.cuda.caching_allocator_alloc", "torch.cuda.caching_allocator_alloc(16)"),
    ("torch.cuda.memory.caching_allocator_alloc", "torch.cuda.memory.caching_allocator_alloc(16)"),
    ("torch._C._cuda_changeCurrentAllocator", "torch._C._cuda_changeCurrentAllocator(None)"),
    ("torch._C._cuda_cudaCachingAllocator_raw_alloc", "torch._C._cuda_cudaCachingAllocator_raw_alloc(16, 0)"),
    ("torch._C._cuda_cudaCachingAllocator_raw_delete", "torch._C._cuda_cudaCachingAllocator_raw_delete(0)"),
    ("torch._C._cuda_cudaHostAllocator", "torch._C._cuda_cudaHostAllocator()"),
    ("torch._C._cuda_customAllocator", "torch._C._cuda_customAllocator(0, 0)"),
    ("torch.cuda.caching_allocator_delete", "torch.cuda.caching_allocator_delete(0)"),
    ("torch.cuda.change_current_allocator", "torch.cuda.change_current_allocator(None)"),
    ("torch.cuda.CUDAPluggableAllocator", "torch.cuda.CUDAPluggableAllocator('none.so', 'alloc', 'free')"),
    ("torch.cuda.memory.change_current_allocator", "torch.cuda.memory.change_current_allocator(None)"),
])
_limited(5, "Native initialization and the misspelled binding", [
    ("torch._C._cuda_init()", "torch._C._cuda_init()"),
    ("torch._C.cuda_init()", "torch._C.cuda_init()", {"raises": "AttributeError", "error": "cuda_init"}),
])
_limited(5, "Jiterator and compiled kernels", [
    ("torch._C._cuda_jiterator_compile_and_launch_kernel", "torch._C._cuda_jiterator_compile_and_launch_kernel()"),
    ("torch.cuda.jiterator._create_jit_fn", "torch.cuda.jiterator._create_jit_fn('template <typename T> T f(T x) "
     "{ return x; }')"),
    ("torch.cuda.jiterator._create_multi_output_jit_fn", "torch.cuda.jiterator._create_multi_output_jit_fn("
     "'template <typename T> T f(T x) { return x; }', 1)"),
])
_limited(5, "Native CUDA sanitizer", [
    ("torch.cuda._sanitizer.enable_cuda_sanitizer", "import torch.cuda._sanitizer\n"
     "torch.cuda._sanitizer.enable_cuda_sanitizer()"),
])
_limited(5, "GPUDirect Storage I/O", [
    ("torch.cuda.gds.gds_deregister_buffer", "torch.cuda.gds.gds_deregister_buffer(x().untyped_storage())",
     {"error": "gds"}),
    ("torch.cuda.gds.gds_register_buffer", "torch.cuda.gds.gds_register_buffer(x().untyped_storage())",
     {"error": "gds"}),
    *[(f"torch.cuda.gds.GdsFile{m}", f"torch.cuda.gds.GdsFile(tmp('g.bin'), os.O_CREAT | os.O_RDWR){call}",
       {"error": "GdsFile"}) for m, call in (
        ("", ""), (".deregister_handle", ".deregister_handle()"), (".load_storage", ".load_storage(None, 0)"),
        (".register_handle", ".register_handle()"), (".save_storage", ".save_storage(None, 0)"))],
])
_limited(5, "Multi-GPU TunableOp", [
    ("torch.cuda.tunable.mgpu_tune_gemm_in_file", "torch.cuda.tunable.mgpu_tune_gemm_in_file('none.csv', 2)"),
])


def classify(row: Call, outcome: str, error: str, message: str) -> tuple[str, str]:
    """One row's result: (pass | xfail | skip | fail, detail). `outcome` is
    what the program did: "ok", "raised", "timeout" or "absent" (the API is
    not in the installed PyTorch); `error` the class of
    what it raised ("reflop" for a reFLOP error) and `message` its text."""
    if outcome == "timeout":
        return "fail", f"timed out: {message}"
    if outcome == "absent":
        return "skip", f"absent from this PyTorch: {message}"
    if row.expect == "xfail":
        if outcome == "ok":
            return "fail", "XPASS: this limited call now works; move its row to pass and update the docs"
        # The error names the API: by default its last name (a namespace
        # alias may name another of its modules).
        name = row.api().rsplit(".", 1)[-1]
        # A text names what the error must say; a tuple adds to the API's
        # name (a shared message, such as the #327 link, must still name it).
        wants = (name, *row.error) if isinstance(row.error, tuple) else (row.error or name,)
        if error == row.raises and all(w.lower() in message.lower() for w in wants):
            return "xfail", message
        return "fail", f"expected a {row.raises} error naming {' and '.join(map(repr, wants))}, got {error}: {message}"
    if outcome == "ok":
        return "pass", ""
    if row.allow and error == "reflop" and "reflopd allow" in message and row.allow in message:
        return "skip", f"the Owner has not allowed {row.allow} for this Guest (refused as documented)"
    return "fail", f"{error}: {message}"


def by_category() -> dict[int, list[Call]]:
    out: dict[int, list[Call]] = {}
    for c in CALLS:
        out.setdefault(c.category, []).append(c)
    return out
