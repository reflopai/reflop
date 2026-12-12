# SPDX-License-Identifier: Apache-2.0
"""V5 counts the device memory CUDA linear algebra takes (BUGS #135).

PyTorch's cuBLAS takes a 32 MiB workspace for every GEMM call, and cuSOLVER
and the linalg kernels allocate workspaces and temporaries beyond their
outputs: an unbatched QR of a 4x4 complex128 matrix took 768 MiB, a
matrix_exp of a 2048x2048 one 800 MiB more than V5 counted, a batched eigh
up to 76 times its input. V5 counted none of it, so the device-memory quota
and the check against the GPU's size let such graphs through, and they
failed with OUT_OF_MEMORY while running instead. Each case here is one of
the worst measured for its op (ADR-113); the allocator's peak during the
execute must stay within V5's estimate. cuSOLVER's QR workspace depends
on the GPU (GH#251): before sm_90 a wide matrix takes 8192 elements per
column at any row count.
"""

from __future__ import annotations

import pytest
import torch
from helpers import make_session, tensor_binding
from parity import Call, _call, encode, graph_of, infer_outputs
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker.cost import _qr_words

F32, F64, C64, C128 = torch.float32, torch.float64, torch.complex64, torch.complex128


def _r(*shape, dt):
    return torch.randn(*shape, dtype=dt, generator=torch.Generator().manual_seed(0))


def _spd(*shape, dt):
    a = _r(*shape, dt=dt)
    return a @ a.mT.conj() + shape[-1] * torch.eye(shape[-1], dtype=dt)


def _tri(*shape, dt):
    return (_r(*shape, dt=dt) + shape[-1] * torch.eye(shape[-1], dtype=dt)).tril()


def _lu(*shape, dt):
    return torch.linalg.lu_factor(_r(*shape, dt=dt) + shape[-1] * torch.eye(shape[-1], dtype=dt))


CASES = {
    # cuBLAS's per-call workspace
    "mm": lambda: ("aten.mm.default", [_r(4, 4, dt=F32), _r(4, 4, dt=F32)]),
    "bmm": lambda: ("aten.bmm.default", [_r(2, 4, 4, dt=F32), _r(2, 4, 4, dt=F32)]),
    "addmv": lambda: ("aten.addmv.default", [_r(4, dt=F64), _r(4, 4, dt=F64), _r(4, dt=F64), 1, 1]),
    "dot": lambda: ("aten.dot.default", [_r(8, dt=C64), _r(8, dt=C64)]),
    "solve_triangular": lambda: ("aten.linalg_solve_triangular.default",
                                 [_tri(64, 64, dt=F32), _r(64, 64, dt=F32), False, True, False]),
    # cuSOLVER's QR workspace: fixed, and largest for small matrices
    "qr 4x4 f32": lambda: ("aten.linalg_qr.default", [_r(4, 4, dt=F32), "reduced"]),
    "qr 64x64 c128": lambda: ("aten.linalg_qr.default", [_r(64, 64, dt=C128), "complete"]),
    "qr 1000x1000 f32": lambda: ("aten.linalg_qr.default", [_r(1000, 1000, dt=F32), "r"]),
    "qr 1025x16384 f32": lambda: ("aten.linalg_qr.default", [_r(1025, 16384, dt=F32), "r"]),
    "qr batched": lambda: ("aten.linalg_qr.default", [_r(128, 64, 64, dt=C128), "reduced"]),
    # grow with the matrices
    "svd no uv": lambda: ("aten._linalg_svd.default", [_r(1024, 1024, dt=C128), False, False, None]),
    "svd": lambda: ("aten._linalg_svd.default", [_r(1024, 1024, dt=C64), True, True, None]),
    "svd batched": lambda: ("aten._linalg_svd.default", [_r(16, 256, 256, dt=F64), False, True, None]),
    "eigh": lambda: ("aten._linalg_eigh.default", [_spd(1024, 1024, dt=F64), "L", False]),
    "eigh batched": lambda: ("aten._linalg_eigh.default", [_spd(1024, 64, 64, dt=F32), "L", True]),
    "eigh batched small c128": lambda: ("aten._linalg_eigh.default", [_spd(128, 8, 8, dt=C128), "L", False]),
    "pinv": lambda: ("aten.linalg_pinv.atol_rtol_tensor", [_r(1024, 1024, dt=C64), None, None, False]),
    "pinv hermitian batched": lambda: ("aten.linalg_pinv.atol_rtol_tensor", [_spd(1024, 64, 64, dt=C64), None, None, True]),
    "inv batched": lambda: ("aten.linalg_inv_ex.default", [_r(1024, 128, 128, dt=F32) + 128 * torch.eye(128), False]),
    "matrix_exp": lambda: ("aten.linalg_matrix_exp.default", [_r(1024, 1024, dt=F64) / 1024]),
    "matrix_exp batched": lambda: ("aten.linalg_matrix_exp.default", [_r(128, 256, 256, dt=C64) / 256]),
    "solve": lambda: ("aten._linalg_solve_ex.default",
                      [_r(1024, 1024, dt=C128) + 1024 * torch.eye(1024), _r(1024, 1024, dt=C128), True, False]),
    "lu_solve": lambda: ("aten.linalg_lu_solve.default", [*_lu(1024, 1024, dt=C128), _r(1024, 1024, dt=C128), True, False]),
}


def _peak(sess, request):
    """The allocator's peak during request, above what was allocated before."""
    dev = sess.device
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    base = torch.cuda.memory_allocated(dev)
    reply = _call(sess, request)
    torch.cuda.synchronize(dev)
    return reply, torch.cuda.max_memory_allocated(dev) - base


@pytest.fixture(scope="module")
def sess():
    return make_session("cuda", max_inline_tensor_bytes=1 << 30, max_frame_bytes=1 << 30)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
@pytest.mark.parametrize("case", sorted(CASES))
def test_v5_counts_what_linalg_allocates(sess, case):
    op, args = CASES[case]()
    call = Call(op, args)
    outs, err = infer_outputs(sess, call)
    assert err is None, err
    inputs, nodes = encode(sess, call)
    g = graph_of(sess, inputs, nodes, outs)
    r = _call(sess, cpb.Envelope(request_id=1, register_graph=cpb.RegisterGraph(graph=g)))
    assert r.WhichOneof("body") == "graph_registered", r
    v5 = r.graph_registered.peak_memory_bytes
    ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash)
    for t in inputs:
        ex.bindings.append(tensor_binding(t))
    for _ in g.outputs:
        ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_DISCARD))
    e, peak = _peak(sess, cpb.Envelope(request_id=2, execute=ex))
    assert e.WhichOneof("body") == "execute_result", e
    # 4 KiB: the allocator rounds each block up to 512 bytes.
    assert peak <= v5 + 4096, f"{case}: the execute took {peak / 2**20:.1f} MiB, V5 counted {v5 / 2**20:.1f} MiB"


# The worst of about 850 QR workspaces measured per GPU (float32, one
# matrix, bytes above the outputs, sides within linalg_static's 32768): (compute capability, m, n, bytes).
# T4, L4 and A100 gave the same numbers. The bound before GH#251 had
# been measured on the RTX 5070 only and was short on every GPU here.
QR_MEASURED = [
    ((7, 5), 1025, 16384, 671094272), ((7, 5), 1000, 1000, 201331968), ((7, 5), 2048, 1000, 210111232),
    ((7, 5), 8192, 1000, 234886400), ((8, 0), 1025, 16384, 671094272), ((8, 9), 1025, 16384, 671094272), ((9, 0), 4096, 1, 83887616), ((9, 0), 4096, 1000, 100862720),
    ((10, 0), 1025, 1, 83888632), ((10, 0), 2048, 1000, 92670720), ((12, 0), 1025, 16384, 134223360),
]


@pytest.mark.parametrize(("cc", "m", "n", "measured"), QR_MEASURED)
def test_qr_bound_covers_the_measured_workspaces(cc, m, n, measured):
    assert 4 * _qr_words(m, n, cc) >= measured
    # A GPU not measured gets the largest bound.
    assert _qr_words(m, n, (13, 0)) >= max(_qr_words(m, n, c) for c in ((7, 5), (9, 0), (10, 0), (12, 0)))
