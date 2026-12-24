# SPDX-License-Identifier: Apache-2.0
"""cuDNN's convolution search takes a bounded amount of memory (ADR-203)."""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import weakref

import pytest
import torch
from helpers import INTS, NONE, B, I, call, decode, graph, make_session, register, tensor_binding, tin, tnode
from reflop_worker import cudnn_search
from reflop_worker._pb import compute_pb2 as cpb

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
F32, MIB = torch.float32, 1 << 20


@pytest.fixture
def sess():
    was = torch.backends.cudnn.benchmark
    s = make_session("cuda")
    torch.backends.cudnn.benchmark = True  # as WorkerInit.numerics sets it before any program
    yield s
    torch.backends.cudnn.benchmark = was
    torch.cuda.set_per_process_memory_fraction(1.0)


def _conv(sess, x, w, pad):
    n = x[2] + 2 * pad - w[2] + 1
    g = graph(sess, [(F32, x), (F32, w)],
              [("aten.convolution.default", [tin(0), tin(1), NONE, INTS(1, 1), INTS(pad, pad), INTS(1, 1), B(False),
                                             INTS(0, 0), I(1)])], [(F32, (x[0], w[0], n, n))])
    r = register(sess, g)
    assert r.WhichOneof("body") == "graph_registered", r
    return r.graph_registered.graph_hash


def _run(sess, h, x, w):
    ex = cpb.Execute(graph_hash=h)
    ex.bindings.extend([tensor_binding(x), tensor_binding(w)])
    ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
    e = call(sess, cpb.Envelope(request_id=2, execute=ex))[0]
    assert e.WhichOneof("body") == "execute_result", e
    return decode(e.execute_result.returned[0])


@pytest.fixture
def limits(sess, monkeypatch):
    """Every limit set on the allocator: a call that is limited sets it twice."""
    out, real = [], torch.cuda.set_per_process_memory_fraction
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, d=None: (out.append(f), real(f, d)))
    return out


def test_only_the_first_execute_is_limited(sess, limits):
    x, w = torch.randn(2, 8, 17, 17), torch.randn(8, 8, 3, 3)
    h = _conv(sess, x.shape, w.shape, 1)
    want = torch.nn.functional.conv2d(x, w, padding=1)
    assert torch.allclose(_run(sess, h, x, w), want, atol=1e-3)
    assert len(limits) == 2 and limits[0] < 1.0 and limits[1] == 1.0
    assert torch.allclose(_run(sess, h, x, w), want, atol=1e-3)
    assert len(limits) == 2


def test_no_limit_without_the_benchmark(sess, monkeypatch):
    torch.backends.cudnn.benchmark = False
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *a: pytest.fail("limited"))
    x, w = torch.randn(2, 8, 18, 18), torch.randn(8, 8, 3, 3)
    _run(sess, _conv(sess, x.shape, w.shape, 1), x, w)


def test_the_guest_s_own_limit_stays(sess, monkeypatch):
    """A lower limit the Guest set is neither raised nor lost."""
    x, w = torch.randn(2, 8, 19, 19), torch.randn(8, 8, 3, 3)
    h = _conv(sess, x.shape, w.shape, 1)
    low = (torch.cuda.memory_reserved() + 300 * MIB) / torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(low)
    real, set_ = torch.cuda.set_per_process_memory_fraction, []
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, d=None: (set_.append(f), real(f, d)))
    _run(sess, h, x, w)
    assert set_ == [] and torch.cuda.get_per_process_memory_fraction() == low


def test_another_alignment_is_limited_too(sess, limits):
    """PyTorch searches again when a tensor starts at another alignment, which
    a stored slice can."""
    x, w = torch.randn(1, 8, 21, 21), torch.randn(8, 8, 3, 3)
    h = _conv(sess, x.shape, w.shape, 1)
    want = torch.nn.functional.conv2d(x, w, padding=1)
    n = x.numel()
    g = graph(sess, [(F32, (n + 8,))], [("aten.slice.Tensor", [tin(0), I(0), I(1), I(n + 1), I(1)]),
                                        ("aten.view.default", [tnode(0), INTS(*x.shape)])], [(F32, tuple(x.shape))])
    cut = register(sess, g).graph_registered.graph_hash
    ex = cpb.Execute(graph_hash=cut, bindings=[tensor_binding(torch.cat([torch.zeros(1), x.flatten(), torch.zeros(7)]))],
                     outputs=[cpb.OutputSpec(kind=cpb.OutputSpec.KIND_STORE, handle=b"s" * 16)])
    assert call(sess, cpb.Envelope(request_id=1, execute=ex))[0].WhichOneof("body") == "execute_result"
    assert sess.handles.t[b"s" * 16].data_ptr() % 32 == 4
    _run(sess, h, x, w)
    assert len(limits) == 2
    ex = cpb.Execute(graph_hash=h, bindings=[cpb.Binding(handle=b"s" * 16), tensor_binding(w)],
                     outputs=[cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN)])
    for _ in range(2):
        e = call(sess, cpb.Envelope(request_id=2, execute=ex))[0]
        assert torch.allclose(decode(e.execute_result.returned[0]), want, atol=1e-3)
        assert len(limits) == 4  # once for this alignment
    _run(sess, h, x, w)
    assert len(limits) == 4


def test_each_tensor_of_a_backward_counts():
    searches, calls = cudnn_search.Searches(torch.device("cuda", 0)), []
    searches._search = lambda fn, room, args: calls.append("limited")
    run = searches.wrap(lambda *a: calls.append("free"), 3, 0)
    buf = torch.zeros(64, device="cuda")
    for at in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 8)):  # 8 floats are 32 bytes
        run(*(buf[k:k + 8] for k in at), None)
    assert calls == ["limited"] * 4 + ["free"]


def test_a_convolution_that_does_not_fit_runs_with_more_room(sess):
    """The limit never makes a convolution fail: more room, then none."""
    seen = []
    # cuDNN's last candidate that does not fit ends in a plain RuntimeError.
    errors = [torch.OutOfMemoryError("too small"), RuntimeError(f"{cudnn_search.NONE_RAN[0]} to execute this")]

    def kernel(*a):
        seen.append(torch.cuda.get_per_process_memory_fraction())
        if errors:
            raise errors.pop()
        return "ran"
    searches = cudnn_search.Searches(torch.device("cuda", 0))
    x = torch.zeros(8, device="cuda")
    assert searches.wrap(kernel, 2, 64 * MIB)(x, x) == "ran"
    assert seen[0] < seen[1] < seen[2] == 1.0 == torch.cuda.get_per_process_memory_fraction()
    errors.append(RuntimeError("another error"))  # the kernel's answer
    run = searches.wrap(kernel, 2, 64 * MIB)
    with pytest.raises(RuntimeError, match="another"):
        run(x, x)
    assert len(seen) == 4 and torch.cuda.get_per_process_memory_fraction() == 1.0
    # A call that failed leaves the limit in place for the next one.
    assert len(searches.ran) == 2  # and counts
    assert run(x, x) == "ran" and seen[4] < 1.0
    assert run(x, x) == "ran" and seen[5] == 1.0


def test_an_allocator_that_reports_more_than_the_gpu(monkeypatch):
    """cudaMallocAsync reports a limit above 1 when none is set; the setter
    refuses that value."""
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda d=None: 1e9)
    x = torch.zeros(8, device="cuda")
    assert cudnn_search.Searches(torch.device("cuda", 0)).wrap(lambda *a: "ran", 2, 64 * MIB)(x, x) == "ran"


@pytest.mark.parametrize("room", [0, 16 * MIB])
def test_a_real_convolution_with_too_little_room(sess, monkeypatch, limits, room):
    """The output (32 MiB) does not fit at first; with 16 MiB of room it fits
    in the second attempt, with none only without a limit."""
    x, w = torch.randn(8, 64, 128 + room // (16 * MIB), 128), torch.randn(64, 64, 3, 3)
    monkeypatch.setattr(cudnn_search.Searches, "wrap", lambda self, fn, n, _, wrap=cudnn_search.Searches.wrap:
                        wrap(self, fn, n, room))
    g = graph(sess, [(F32, x.shape), (F32, w.shape)],
              [("aten.convolution.default", [tin(0), tin(1), NONE, INTS(1, 1), INTS(1, 1), INTS(1, 1), B(False),
                                             INTS(0, 0), I(1)])], [(F32, x.shape)])
    h = register(sess, g).graph_registered.graph_hash
    sess.handles.put_new(b"x" * 16, x.cuda())
    torch.cuda.empty_cache()
    ex = cpb.Execute(graph_hash=h, bindings=[cpb.Binding(handle=b"x" * 16), tensor_binding(w)],
                     outputs=[cpb.OutputSpec(kind=cpb.OutputSpec.KIND_STORE, handle=b"y" * 16)])
    e = call(sess, cpb.Envelope(request_id=2, execute=ex))[0]
    assert e.WhichOneof("body") == "execute_result", e
    assert len(limits) == 4, limits  # set and restored twice: the first attempt did not fit
    assert (limits[0] < limits[2]) == (room > 0) and limits[1] == limits[3] == 1.0
    assert torch.allclose(sess.handles.t[b"y" * 16].cpu(), torch.nn.functional.conv2d(x, w, padding=1), atol=1e-2)


def test_the_limit_returns_before_pytorch_forgets_the_choice(sess, monkeypatch, limits):
    """PyTorch keeps the choices of the 10,000 convolutions used last."""
    assert 2 * cudnn_search.REARM < 10_000
    monkeypatch.setattr(cudnn_search, "REARM", 3)
    w = torch.randn(4, 4, 3, 3)
    xs = [torch.randn(1, 4, 9 + k, 9 + k) for k in range(4)]
    hs = [_conv(sess, x.shape, w.shape, 1) for x in xs]

    def limited(k):
        n = len(limits)
        assert torch.allclose(_run(sess, hs[k], xs[k], w), torch.nn.functional.conv2d(xs[k], w, padding=1), atol=1e-3)
        return len(limits) > n
    assert [limited(k) for k in (0, 1, 0, 1, 1)] == [True, True, False, False, False]
    assert [limited(k) for k in (2, 0, 1, 2)] == [True, False, False, False]
    assert limited(3)  # the fourth first call: the others are limited again
    assert [limited(k) for k in (0, 0, 2, 2)] == [True, False, True, False]
    # A program that left the session is not kept alive for this.
    ref = weakref.ref(sess.programs[hs[0]])
    sess.program_budget = sess.program_bytes
    _conv(sess, (1, 4, 30, 30), w.shape, 1)  # unloads the oldest (ADR-202)
    gc.collect()
    assert hs[0] in sess.unloaded and ref() is None
    assert limited(0)  # compiled again


def _search_peak(bounded: bool) -> int:
    """MiB the first execute of a 7x7 convolution of 256 channels reserves."""
    if not bounded:
        cudnn_search.Searches.bound = lambda *a: None
    s = make_session("cuda")
    torch.backends.cudnn.benchmark = True
    # The most this test may take of a shared GPU, with or without the bound.
    torch.cuda.set_per_process_memory_fraction(3000 * MIB / torch.cuda.get_device_properties(0).total_memory)
    x, w = torch.randn(8, 256, 64, 64), torch.randn(256, 256, 7, 7)
    h = _conv(s, x.shape, w.shape, 3)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    ex = cpb.Execute(graph_hash=h)
    for i, t in enumerate((x, w)):  # too large to send inline
        s.handles.put_new(bytes([i + 1]) * 16, t.cuda())
        ex.bindings.append(cpb.Binding(handle=bytes([i + 1]) * 16))
    ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_DISCARD))
    e = call(s, cpb.Envelope(request_id=2, execute=ex))[0]
    assert e.WhichOneof("body") == "execute_result", e
    return torch.cuda.max_memory_reserved() // MIB


def test_the_search_leaves_the_gpu_s_memory_alone():
    free, _ = torch.cuda.mem_get_info()
    if free < 4000 * MIB:
        pytest.skip("needs 4 GB of free GPU memory")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    peak = {}
    for which in ("free", "bounded"):  # each in a new process: cuDNN's choice is cached in one
        p = subprocess.run([sys.executable, __file__, which], env=env, capture_output=True, text=True, timeout=300)
        assert p.returncode == 0, p.stdout + p.stderr
        peak[which] = int(p.stdout.split()[-1])
    # 81 MiB of tensors: 2 x 81 + 512, and the inputs bound before.
    assert peak["bounded"] < 850, peak
    if peak["free"] <= 1500:  # measured on an RTX 5070; a T4 (80 MiB) and an L4 (384 MiB) have nothing to bound
        pytest.skip(f"cuDNN's search takes little on this GPU: {peak} MiB")


if __name__ == "__main__":
    print(_search_peak(sys.argv[1] == "bounded"))
