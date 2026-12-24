# SPDX-License-Identifier: Apache-2.0
"""V5 counts the host memory CPU kernels take for themselves (ADR-199).

Each kernel runs alone in a forked process, whose resident memory at its
highest is compared with what V5 charges for the node. Pages of PyTorch's own
code are left out: a kernel (Linux) that maps files in large pieces adds 16 MiB
of them on the first call."""

from __future__ import annotations

import ctypes
import gc
import os
import select
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from helpers import make_session, register
from parity import Call, encode, graph_of, infer_outputs
from reflop_worker import cost, validators

N = 1 << 21
SQ = 6144  # a column of SQ resized to a row of SQ passes through SQ x SQ
LIBC = ctypes.CDLL(None)
NOISE = 6 << 20  # small blocks the allocator keeps
KINDS = {"upsample_nearest1d": 1, "upsample_nearest2d": 2, "upsample_nearest3d": 3, "_upsample_nearest_exact2d": 2,
         "upsample_linear1d": 1, "upsample_bilinear2d": 2, "upsample_bicubic2d": 2, "upsample_trilinear3d": 3,
         "_upsample_bilinear2d_aa": 2}
FLOATS = [torch.float32, torch.float64, torch.float16, torch.bfloat16]
HALF = FLOATS[2:]


def _status(field: str) -> int:
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) << 10 for line in f if line.startswith(field))


def _held(fn, warm, x_shape, dt) -> int:
    """Bytes fn holds beyond its input, at most, measured in a fork. warm runs
    the same kernel on a few elements first."""
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        # Collecting an earlier test's CUDA objects here would abort: CUDA does
        # not work in a fork.
        gc.disable()
        try:
            torch.set_num_threads(1)
            x = torch.ones(x_shape, dtype=dt)
            warm()
            if hasattr(LIBC, "malloc_trim"):  # free pages of earlier tests would hide what fn takes
                LIBC.malloc_trim(0)
            with open("/proc/self/clear_refs", "w") as f:
                f.write("5")
            peak, code = _status("VmHWM"), _status("RssFile")
            fn(x)
            os.write(w, str(_status("VmHWM") - peak - (_status("RssFile") - code)).encode())
        except BaseException as e:
            os.write(w, repr(e)[:500].encode())
        finally:
            os._exit(0)
    os.close(w)
    with os.fdopen(r) as f:
        # A fork can hang on a lock another thread held; fail, do not wait.
        if not select.select([f], [], [], 120)[0]:
            os.kill(pid, signal.SIGKILL)
        out = f.read()
    status = os.waitpid(pid, 0)[1]
    out = out or f"the fork wrote nothing (wait status {status:#x})"
    assert out.lstrip("-").isdigit(), out
    return int(out)


def _cases():
    for name, k in KINDS.items():
        aa, planar = "_aa" in name, "2d" in name and "nearest" not in name
        for dt in [*FLOATS, torch.uint8]:
            if (aa and dt in HALF) or (dt == torch.uint8 and name in ("upsample_linear1d", "upsample_trilinear3d")):
                continue  # no such CPU kernel
            wide, small = [2] * (k - 1) + [N], [3] * k
            shapes = [(1, small, wide), (1, [3] * (k - 1) + [N], [2] * k)]
            if "nearest" not in name:  # V4 refuses a batch of 0 there
                shapes.append((0, small, wide))
            if k > 1:
                shapes.append((1, small, [N] + [2] * (k - 1)))
            if planar:
                shapes += [(1, [SQ, 1], [1, SQ]), (1, [1, SQ], [SQ, 1])]
            if aa or dt == torch.uint8 and planar:  # one pass, and none
                shapes += [(1, [1, N], [1, N - 1]), (1, [N, 1], [N - 1, 1]), (1, [1, N], [1, N])]
            for b, src, dst in shapes:
                yield name, dt, False, b, src, dst, False
            if aa:  # the widest filter an output can have
                yield name, dt, False, 1, [1, 4 * N], [1, 2], True
                yield name, dt, False, 1, [4 * N, 1], [3, 1], True
            if dt != torch.uint8:
                yield name, dt, True, 1, small, wide, False
                yield name, dt, True, 1, [3] * (k - 1) + [N], [2] * k, False
                if aa:
                    yield name, dt, True, 1, [1, 4 * N], [1, 2], True


def _call(name, dt, backward, b, src, dst, align):
    linear = [] if "nearest" in name else [align]
    if backward:
        return (b, 1, *dst), [dst, [b, 1, *src], *linear], f"aten.{name}_backward.default"
    return (b, 1, *src), [dst, *linear], f"aten.{name}.default"


CASES = list(_cases())


@pytest.mark.skipif(not os.path.exists("/proc/self/clear_refs"), reason="needs /proc/self/clear_refs (not in gVisor)")
@pytest.mark.parametrize("case", CASES, ids=lambda c: "-".join(str(x).replace("torch.", "").replace(" ", "") for x in c))
def test_resize_tables_are_charged(case):
    shape, rest, op = _call(*case)
    fn = getattr(getattr(torch.ops.aten, op.split(".")[1]), op.split(".")[2])
    x = torch.empty(shape, dtype=case[1], device="meta")
    y = fn(x, *rest)
    node = SimpleNamespace(op=SimpleNamespace(name=op), args=[None, *rest])
    charged = cost.WORKSPACE[op](node, [x, *rest], [y], "cpu") + y.numel() * y.element_size()
    name, dt, backward, _, src, _, align = case
    small, few, _ = _call(name, dt, backward, 1, [2] * len(src), [3] * len(src), align)
    held = _held(lambda t: fn(t, *rest), lambda: fn(torch.ones(small, dtype=dt), *few), shape, dt)
    assert held <= charged + NOISE, f"holds {held >> 20} MiB, charged {charged >> 20} MiB"
    # The charge is a bound, not a guess far above it.
    assert charged <= 3 * held + 4 * NOISE + 16 * x.numel() * x.element_size(), (held, charged)


@pytest.mark.skipif(not os.path.exists("/proc/self/clear_refs"), reason="needs /proc/self/clear_refs (not in gVisor)")
def test_resize_tables_are_charged_on_an_older_cpu():
    """The uint8 kernel for a CPU without AVX2 takes a quarter of the memory
    for one channel. PyTorch picks its kernels once, so a process of its own."""
    env = dict(os.environ, ATEN_CPU_CAPABILITY="default", PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__,
                        "-k", "test_resize_tables_are_charged and uint8 and 2d and not nearest and not older"],
                       env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-2000:]


# (input, weight, stride, padding, dilation, transposed, groups, dtype): float32
# goes to oneDNN, the others mostly to PyTorch's own kernels, which unfold the
# input (49 copies of it for a 7x7 kernel).
CONVS = [
    ([2, 64, 512, 256], [64, 64, 3, 3], 1, 1, 1, False, 1, torch.float32),
    ([2, 64, 512, 256], [8, 64, 3, 3], 2, 1, 1, False, 1, torch.float32),
    ([1, 1, 1024, 1024], [1, 1, 3, 3], 1, 1, 1, False, 1, torch.float32),
    ([2, 32, 512, 256], [32, 1, 3, 3], 1, 1, 1, False, 32, torch.float32),
    ([1, 16, 512, 512], [16, 4, 7, 7], 1, 3, 1, False, 4, torch.float32),
    ([1, 16, 256, 256], [16, 16, 5, 5], 1, 0, 2, False, 1, torch.float32),
    ([1, 16, 256, 512], [16, 16, 4, 4], 2, 0, 1, True, 1, torch.float32),
    ([1, 2048, 8, 8], [1024, 2048, 3, 3], 1, 1, 1, False, 1, torch.float32),
    ([2, 64, 512, 256], [64, 64, 3, 3], 1, 1, 1, False, 1, torch.bfloat16),
    ([2, 16, 128, 128], [16, 16, 7, 7], 1, 3, 1, False, 1, torch.float64),
    ([1, 16, 256, 256], [16, 16, 5, 5], 1, 2, 1, False, 1, torch.float16),
    ([2, 16, 128, 128], [16, 16, 5, 5], 1, 0, 2, False, 1, torch.float64),
    ([2, 16, 128, 128], [16, 16, 5, 5], 2, 0, 1, True, 1, torch.float64),
    ([2, 16, 1 << 16], [16, 16, 9], 1, 4, 1, False, 1, torch.float64),
    ([1, 8, 40, 40, 40], [8, 8, 3, 3, 3], 1, 1, 1, False, 1, torch.float64),
    ([1, 16, 40, 40, 40], [16, 2, 3, 3, 3], 1, 1, 1, False, 8, torch.float64),
    ([2, 16, 256, 256], [16, 4, 5, 5], 1, 2, 1, False, 4, torch.float64),
    ([2, 4, 512, 512], [32, 4, 3, 3], 1, 1, 1, False, 1, torch.float16),
    ([2, 1, 512, 512], [48, 1, 1, 1], 1, 0, 1, False, 1, torch.float16),
    ([2, 32, 256, 256], [32, 1, 3, 3], 1, 1, 1, False, 32, torch.float16),
    ([2, 4, 512, 512], [32, 4, 3, 3], 1, 2, 2, False, 1, torch.float16),
    ([2, 4, 256, 256], [4, 32, 2, 2], 2, 0, 1, True, 1, torch.float16),
]


@pytest.mark.skipif(not os.path.exists("/proc/self/clear_refs"), reason="needs /proc/self/clear_refs (not in gVisor)")
@pytest.mark.parametrize("mask", [None, [True, False, False], [False, True, False], [False, False, True],
                                  [True, True, True]],
                         ids=["forward", "grad_input", "grad_weight", "grad_bias", "grads"])
@pytest.mark.parametrize("case", CONVS, ids=lambda c: "-".join(str(x).replace("torch.", "").replace(" ", "") for x in c))
def test_convolution_buffers_are_charged(case, mask):
    shape, wshape, stride, padding, dilation, transposed, groups, dt = case
    n = len(shape) - 2
    rest = [[stride] * n, [padding] * n, [dilation] * n, transposed, [0] * n, groups]
    x, w = torch.empty(shape, dtype=dt, device="meta"), torch.empty(wshape, dtype=dt, device="meta")
    y = torch.ops.aten.convolution.default(x, w, None, *rest)
    weight = torch.ones(wshape, dtype=dt)
    tiny = torch.ones([1, shape[1]] + [dilation * (k - 1) + 1 for k in wshape[2:]], dtype=dt)
    small = torch.ones([1, *wshape[:2]] + [1] * n, dtype=dt)[0]  # the same kernel, without the large weight
    light = weight if weight.numel() < 1 << 20 else small
    if mask is None:
        op, ins, outs, args = "aten.convolution.default", [x, w, None], [y], [None] * 3 + rest

        def fn(t, wt=weight):
            return torch.ops.aten.convolution.default(t, wt, None, *rest)

        held = _held(fn, lambda: fn(tiny, light), shape, dt)
    else:
        op, ins = "aten.convolution_backward.default", [y, x, w, None]
        bias = [y.shape[1]] if mask[2] else None
        outs = [x if mask[0] else None, w if mask[1] else None, torch.empty(bias, dtype=dt, device="meta") if mask[2] else None]
        args = [None] * 4 + [*rest, mask]
        big = torch.ones(shape, dtype=dt)
        tiny_grad = torch.ones(torch.ops.aten.convolution.default(tiny.to("meta"), light.to("meta"), None, *rest).shape, dtype=dt)

        def fn(g, inp=big, wt=weight):
            return torch.ops.aten.convolution_backward.default(g, inp, wt, bias, *rest, mask)

        held = _held(fn, lambda: fn(tiny_grad, tiny, light), tuple(y.shape), dt)
    node = SimpleNamespace(op=SimpleNamespace(name=op), args=args)
    result = sum(t.numel() * t.element_size() for t in outs if t is not None)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # as in the fork
    try:
        charged = cost.WORKSPACE[op](node, ins, outs, "cpu") + result
    finally:
        torch.set_num_threads(threads)
    assert held <= charged + NOISE, f"holds {held >> 20} MiB, charged {charged >> 20} MiB"
    # oneDNN's choice of kernel depends on the CPU, so the charge covers more.
    # No upper bound for the half types: some CPUs have kernels for them that
    # take no buffers, and PyTorch does not say which it will use.
    if dt.itemsize > 2:
        assert charged <= 16 * held + 4 * NOISE, f"holds {held >> 20} MiB, charged {charged >> 20} MiB"


def _peak(call: Call) -> tuple:
    sess = make_session("cpu")
    outs, err = infer_outputs(sess, call)
    assert err is None, err
    inputs, nodes = encode(sess, call)
    r = register(sess, graph_of(sess, inputs, nodes, outs))
    assert r.WhichOneof("body") == "graph_registered", r
    return r.graph_registered.peak_memory_bytes, r.graph_registered.flops


@pytest.mark.skipif(not os.path.exists("/proc/self/clear_refs"), reason="needs /proc/self/clear_refs (not in gVisor)")
@pytest.mark.skipif(not hasattr(LIBC, "malloc_trim"), reason="glibc's settings")
def test_convolution_buffers_are_charged_when_malloc_keeps_them():
    """A buffer a kernel has freed can stay with the process, as it did in a
    long CI run: the same cases with a malloc that gives nothing back."""
    env = dict(os.environ, MALLOC_MMAP_THRESHOLD_=str(1 << 32), MALLOC_TRIM_THRESHOLD_=str(1 << 33),
               PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__,
                        "-k", "test_convolution_buffers_are_charged and not malloc"],
                       env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-2000:]


@pytest.mark.skipif(not os.path.exists("/proc/self/clear_refs"), reason="needs /proc/self/clear_refs (not in gVisor)")
@pytest.mark.parametrize("dims", [1, 2, 3])
@pytest.mark.parametrize("backward", [False, True])
def test_asking_for_the_backend_allocates_nothing(dims, backward):
    """Asked about a 1-D convolution, PyTorch copies the input whole: the
    estimate took the memory it is there to refuse."""
    x = torch.empty([1, 1] + [1] * (dims - 1) + [1 << 26], dtype=torch.float64, device="meta")
    w = torch.empty([1, 1] + [1] * (dims - 1) + [3], dtype=torch.float64, device="meta")
    rest = [[1] * dims, [0] * dims, [1] * dims, False, [0] * dims, 1]
    y = torch.ops.aten.convolution.default(x, w, None, *rest)
    args = [None] * 4 + [*rest, [True, True, False]] if backward else [None] * 3 + rest
    ins, outs = ([y, x, w, None], [x, w, None]) if backward else ([x, w, None], [y])
    ws = cost.WORKSPACE["aten.convolution_backward.default" if backward else "aten.convolution.default"]

    def estimate(_=None):
        assert ws(SimpleNamespace(args=args), ins, outs, "cpu") > 2 * 8 << 26

    assert _held(estimate, lambda: None, (1,), torch.float32) <= NOISE


def test_an_unfolded_convolution_is_refused_by_its_size():
    # 1 MiB of float64 and a 63x63 kernel: the window of every position is
    # 3969 times the input.
    x, w = torch.zeros(1, 1, 256, 512, dtype=torch.float64), torch.zeros(1, 1, 63, 63, dtype=torch.float64)
    peak, _ = _peak(Call("aten.convolution.default", [x, w, None, [1, 1], [31, 31], [1, 1], False, [0, 0], 1]))
    assert peak >= 3969 << 20, peak


def test_an_empty_batch_is_charged_its_tables():
    # 0 x 2 x 2 x 2**31 is empty; its tables are not.
    for op in ("aten.upsample_bilinear2d.vec", "aten._upsample_bilinear2d_aa.vec"):
        peak, _ = _peak(Call(op, [torch.zeros(0, 2, 3, 4), [2, 2**24], False, None]))
        assert peak >= 24 * 2**24, (op, peak)


def test_a_resize_to_the_same_size_is_charged_as_the_copy_it_is():
    x = torch.zeros(1, 1, 1, 2**20)
    peak, _ = _peak(Call("aten._upsample_bilinear2d_aa.vec", [x, [1, 2**20], False, None]))
    assert peak <= 3 * 4 * 2**20, peak


def test_antialiased_backward_is_charged_a_filter_for_each_thread(monkeypatch):
    op = "aten._upsample_bilinear2d_aa_backward.default"
    node = SimpleNamespace(op=SimpleNamespace(name=op), args=[None, [1, 2], [1, 8, 1, 2**20], False, None, None])
    ins, outs = [torch.empty(1, 8, 1, 2, device="meta")], [torch.empty(1, 8, 1, 2**20, device="meta")]
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    assert cost.WORKSPACE[op](node, ins, outs, "cpu") >= 4 * 4 * 2**20


def test_antialiased_work_counts_both_passes():
    _, flops = _peak(Call("aten._upsample_bilinear2d_aa.vec", [torch.zeros(1, 1, 1024, 1), [1, 1024], False, None]))
    assert flops >= 1024 * 1024
    _, flops = _peak(Call("aten._upsample_bilinear2d_aa.vec", [torch.zeros(1, 3, 8, 8), [16, 16], False, None]))
    assert flops <= 8 * 3 * 16 * 16  # an ordinary resize stays near its size


def test_a_bool_range_is_measured_in_place():
    # A mask's upload measured its range on an int64 copy, 8 times its size.
    t = torch.zeros(1 << 20, dtype=torch.bool)
    t[5] = True
    seen = []

    class Sizes(torch.utils._python_dispatch.TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            ptr = t.untyped_storage().data_ptr()
            seen.extend(o.untyped_storage().nbytes() for o in (out if isinstance(out, tuple) else (out,))
                        if isinstance(o, torch.Tensor) and o.untyped_storage().data_ptr() != ptr)
            return out

    with Sizes():
        assert validators.measure(t) == (0, 1)
        assert validators.measure(t[:5]) == (0, 0)
        assert validators.measure(t[5:6]) == (1, 1)
    assert sum(seen) < 1024, seen
