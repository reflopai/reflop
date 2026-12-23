# SPDX-License-Identifier: Apache-2.0
"""PyTorch's antialiased CPU resize reads the input at the start of every
output's window without checking that it is inside. V4 computes the last start
as the kernel does and refuses the call when it is past the end (ADR-199)."""

from __future__ import annotations

import ctypes
import math
import mmap
import os
import random
import sys

import pytest
import torch
import torch.nn.functional as F
from reflop_worker import prechecks
from torch.utils._python_dispatch import TorchDispatchMode

A = torch.ops.aten
AA = "aten._upsample_bilinear2d_aa"
KINDS = {"upsample_nearest1d": 1, "upsample_nearest2d": 2, "upsample_nearest3d": 3, "_upsample_nearest_exact2d": 2,
         "upsample_linear1d": 1, "upsample_bilinear2d": 2, "upsample_bicubic2d": 2, "upsample_trilinear3d": 3,
         "_upsample_bilinear2d_aa": 2}
PAGE = mmap.PAGESIZE


def _check(name, args, cuda=False) -> None:
    op = getattr(getattr(A, name.split(".")[1]), name.split(".")[2])
    prechecks.check(name, 0, dict(zip([x.name for x in op._schema.arguments], args, strict=True)), cuda)


def _x(*shape, dt=torch.float32):
    return torch.empty(1, 1, *shape, dtype=dt, device="meta")


@pytest.mark.parametrize(("name", "args"), [
    (".default", [_x(1, 3), [3, 3], False, 1.5, 1.0]),
    (".default", [_x(2, 5, dt=torch.float64), [2**20, 5], False, 1.5, None]),
    (".default", [_x(5, 5, dt=torch.uint8), [3, 64], False, None, 1.12]),
    # Within the sizes, but float32 rounds the last window past the end.
    (".default", [_x(1, 2**25 + 7), [1, 2**25 + 1007], False, None, None]),
    (".vec", [_x(1, 2**25 + 7), [1, 2**25 + 12], True, None]),
])
def test_a_window_past_the_input_is_refused(name, args):
    with pytest.raises(RuntimeError, match="would read past the input"):
        _check(AA + name, args)
    _check(AA + name, args, cuda=True)  # the CUDA kernel reads nothing in an empty window


def test_what_interpolate_passes_is_accepted():
    r, seen = random.Random(0), []

    class Mode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = f"{func._schema.name.replace('::', '.')}.{func._overloadname}"
            if name.startswith(AA):
                args = [*args, *[None] * (len(func._schema.arguments) - len(args))]
                _check(name, args)
                seen.append(name)
            return func(*args, **(kwargs or {}))

    for _ in range(400):
        x = torch.empty(1, 3, r.randint(1, 700), r.randint(1, 700), device="meta")
        if r.random() < 0.4:
            kw = {"size": (r.randint(1, 900), r.randint(1, 900))}
        else:
            kw = {"scale_factor": tuple(max(r.choice([0.1, 0.3, 1 / 3, 2 / 3, 1.1, 1.5, 3, r.uniform(0.01, 4)]), 1.001 / n)
                                        for n in x.shape[2:])}
        with Mode():
            F.interpolate(x, mode="bilinear", antialias=True, align_corners=r.random() < 0.4, **kw)
    assert len(seen) == 400


def _guarded(libc, shape, dt):
    """A tensor of ones that ends where an unreadable page begins."""
    n = math.prod(shape) * dt.itemsize
    pages = -(-n // PAGE) + 1
    m = mmap.mmap(-1, pages * PAGE)
    start = ctypes.addressof(ctypes.c_char.from_buffer(m))
    if libc.mprotect(ctypes.c_void_p(start + (pages - 1) * PAGE), ctypes.c_size_t(PAGE), 0):
        raise OSError(ctypes.get_errno(), "mprotect")
    t = torch.frombuffer(m, dtype=torch.uint8, count=n, offset=(pages - 1) * PAGE - n).view(dt).view(shape)
    return t.fill_(1)


def _accepted(seed: int) -> list:
    """Random resizes that V4 accepts, as (operator, dtype, input shape, arguments)."""
    r, out = random.Random(seed), []
    for _ in range(250):
        kind = AA[5:] if r.random() < 0.5 else r.choice(list(KINDS))
        k, dt = KINDS[kind], r.choice([torch.float32, torch.float64, torch.uint8])
        src = [r.choice([1, 1, 2, 3, 5, 8, 17, 64, 257]) for _ in range(k)]
        dst = [r.choice([n, 1, 2, 3, 8, 64, 257]) for n in src]
        scales = [r.choice([None, m / n, m / n * 0.99, m / n * 0.7, m / (n + m) * 1.001, m / (n + m) * 5])
                  for n, m in zip(src, dst)]
        args = [dst, *([] if "nearest" in kind else [r.random() < 0.4]), *scales]
        shape = [1, r.choice([1, 3, 5]), *src]
        try:
            _check(f"aten.{kind}.default", [torch.empty(shape, dtype=dt, device="meta"), *args])
        except RuntimeError:
            continue
        out.append((kind, dt, shape, args))
    return out


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="forks PyTorch")
@pytest.mark.parametrize("seed", range(4))
def test_no_accepted_resize_reads_past_its_input(seed):
    libc, cases = ctypes.CDLL(None, use_errno=True), _accepted(seed)
    assert len(cases) > 100
    r, w = os.pipe()
    pid = os.fork()  # one for all cases: a read past the input ends it
    if pid == 0:
        try:
            torch.set_num_threads(1)
            for i, (kind, dt, shape, args) in enumerate(cases):
                os.write(w, i.to_bytes(2, "big"))
                try:
                    getattr(A, kind).default(_guarded(libc, shape, dt), *args)
                except (RuntimeError, NotImplementedError):
                    pass  # no kernel for the dtype
        except BaseException:
            os._exit(1)
        os._exit(0)
    os.close(w)
    with os.fdopen(r, "rb") as f:
        started = f.read()
    status = os.waitpid(pid, 0)[1]
    assert status == 0, (status, cases[int.from_bytes(started[-2:], "big")])
    assert len(started) == 2 * len(cases)
