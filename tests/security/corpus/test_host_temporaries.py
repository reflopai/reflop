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


def _peak(call: Call) -> tuple:
    sess = make_session("cpu")
    outs, err = infer_outputs(sess, call)
    assert err is None, err
    inputs, nodes = encode(sess, call)
    r = register(sess, graph_of(sess, inputs, nodes, outs))
    assert r.WhichOneof("body") == "graph_registered", r
    return r.graph_registered.peak_memory_bytes, r.graph_registered.flops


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
