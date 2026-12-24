# SPDX-License-Identifier: Apache-2.0
"""The worker's tuning settings under reflop run (ADR-168) are Guest-chosen
requests:

- turning TunableOp on needs the Owner's tuning allowance, which the worker
  checks as well as reflopd;
- a TunableOp results file is the Guest's, and a solution name is an
  algorithm configuration cuBLASLt is handed as is: the worker loads only
  results it signed for the identity, and Default records;
- a cuBLAS workspace the Guest sets is charged by V5, also to programs
  registered before it was set;
- what tuning allocates outside V5 stays small (a PyTorch that starts using
  the rotating buffer on CUDA fails here first).

TunableOp's state is the whole process's, so each test puts it back.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import pytest
import torch
from helpers import NONE, F, call, graph, register, tensor_binding, tin
from reflop_worker import cost
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb
from reflop_worker._pb import worker_pb2 as wpb
from reflop_worker.core import Session
from reflop_worker.tuning import RESULTS_MAX, LoadFile

S = cpb.SessionRuntime
KEY = b"k" * 32
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")


@pytest.fixture(autouse=True)
def _restore(tmp_path):
    if not torch.cuda.is_available():
        yield
        return
    tun = torch.cuda.tunable
    # PyTorch writes new results into this file when the process ends.
    tun.set_filename(str(tmp_path / "tunableop_results.csv"))
    yield
    tun.enable(False)
    tun.tuning_enable(True)
    tun.set_max_tuning_iterations(100)
    tun.set_max_tuning_duration(30)
    tun._clear_all()
    torch._C._cuda_resetCublasWorkspaceSize()
    torch._C._cuda_resetCublasLtWorkspaceSize()
    cost.set_gemm_charge(cost.GEMM_WORKSPACE, 0)


def _session(allowed=(), key=KEY, quota=0, device="cuda") -> Session:
    from reflop.connection import default_limits
    from reflop_worker._pb import capabilities_pb2 as kpb

    init = wpb.WorkerInit(seed=0, owner_allowed=list(allowed), tuning_key=key, device_memory_quota_bytes=quota)
    init.device.kind = gpb.DEVICE_CUDA if device == "cuda" else gpb.DEVICE_CPU
    init.limits.CopyFrom(default_limits(kpb))
    fd, path = tempfile.mkstemp(suffix=".csv")
    return Session(init, tuning_load=LoadFile(fd, path))


def _rt(sess, **fields):
    out = call(sess, cpb.Envelope(request_id=1, session_runtime=S(**fields)))
    assert len(out) == 1
    return out[0]


def _ok(r):
    assert r.WhichOneof("body") == "session_runtime_reply", r
    return r.session_runtime_reply


def _err(r, code):
    assert r.WhichOneof("body") == "error" and r.error.code == code, r
    return r.error.message


def _tuned(sess, n=96):
    """Turn TunableOp on and tune one GEMM; its signed results."""
    _ok(_rt(sess, op=S.OP_SET_TUNING, tuning=cpb.TuningSettings(tunableop_enabled=True)))
    a = torch.randn(n, n, device="cuda")
    (a @ a).sum().item()
    return _ok(_rt(sess, op=S.OP_GET_TUNABLEOP_RESULTS))


def test_tuning_ops_need_a_cuda_device():
    sess = _session(("tuning",), device="cpu")
    for op in (S.OP_SET_TUNING, S.OP_GET_TUNING, S.OP_GET_TUNABLEOP_RESULTS, S.OP_READ_TUNABLEOP_RESULTS,
               S.OP_CLEAR_TUNABLEOP_RESULTS):
        assert "no CUDA tuning settings" in _err(_rt(sess, op=op), cpb.ERROR_BINDING)


@cuda
def test_turning_tunableop_on_needs_the_allowance():
    sess = _session()
    msg = _err(_rt(sess, op=S.OP_SET_TUNING, tuning=cpb.TuningSettings(tunableop_enabled=True, tunableop_tuning=False)),
               cpb.ERROR_PERMISSION_DENIED)
    assert "tuning" in msg
    # Refused before anything was applied.
    assert not torch.cuda.tunable.is_enabled() and torch.cuda.tunable.tuning_is_enabled()
    # Turning it off and every other setting need none.
    _ok(_rt(sess, op=S.OP_SET_TUNING, tuning=cpb.TuningSettings(tunableop_enabled=False,
                                                                 tunableop_max_tuning_iterations=7)))
    assert torch.cuda.tunable.get_max_tuning_iterations() == 7


@cuda
@pytest.mark.parametrize("t", [
    cpb.TuningSettings(tunableop_max_tuning_duration_ms=1 << 31),
    cpb.TuningSettings(tunableop_max_tuning_iterations=-(1 << 31) - 1),
    cpb.TuningSettings(cudnn_benchmark_limit=1 << 40),
    cpb.TuningSettings(tunableop_dynamic_dims_mask=16),
    cpb.TuningSettings(cublas_workspace_bytes=1 << 62),
], ids=["duration", "iterations", "benchmark-limit", "mask", "workspace"])
def test_out_of_range_settings_change_nothing(t):
    sess = _session(("tuning",))
    t.tunableop_enabled = True
    _err(_rt(sess, op=S.OP_SET_TUNING, tuning=t), cpb.ERROR_BINDING)
    assert not torch.cuda.tunable.is_enabled()
    assert torch._C._cuda_getCublasWorkspaceSize() == _ok(_rt(sess, op=S.OP_GET_TUNING)).tuning.cublas_workspace_bytes


@cuda
def test_only_signed_results_and_default_load():
    sess = _session(("tuning",))
    r = _tuned(sess)
    vals, recs = list(r.tunableop_validators), list(r.tunableop_results)
    assert recs and all(len(x.mac) == 32 for x in recs)
    macs = [x.mac for x in recs]
    torch.cuda.tunable._clear_all()
    got = _ok(_rt(sess, op=S.OP_READ_TUNABLEOP_RESULTS, tunableop_validators=vals, tunableop_results=recs,
                  tunableop_macs=macs))
    assert got.tunableop_read and {x[1] for x in torch.cuda.tunable.get_results()} >= {x.params_signature for x in recs}

    # A solution name the Guest chose, or one signed for another record.
    algo = "Gemm_Cublaslt_id_20_tile_16_stages_28_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_0"
    forged = cpb.TunableOpResult(op_signature=recs[0].op_signature, params_signature="nn_8_8_8_ld_8_8_8",
                                 solution=algo)
    for bad in (forged, cpb.TunableOpResult(op_signature=forged.op_signature, params_signature=recs[0].params_signature,
                                            solution="Gemm_Cublaslt_id_99999_tile_9999")):
        msg = _err(_rt(sess, op=S.OP_READ_TUNABLEOP_RESULTS, tunableop_validators=vals, tunableop_results=[bad],
                       tunableop_macs=macs), cpb.ERROR_PERMISSION_DENIED)
        assert bad.solution in msg
        r = _ok(_rt(sess, op=S.OP_READ_TUNABLEOP_RESULTS, tunableop_validators=vals, tunableop_results=recs + [bad],
                    tunableop_macs=macs, tunableop_skip_unsigned=True))
        assert r.tunableop_refused == 1 and list(r.tunableop_refused_records) == [len(recs)]
    assert not any(x[1] == "nn_8_8_8_ld_8_8_8" for x in torch.cuda.tunable.get_results())

    # Default names no algorithm: it needs no signature.
    default = cpb.TunableOpResult(op_signature=forged.op_signature, params_signature="nn_8_8_8_ld_8_8_8",
                                  solution="Default")
    assert _ok(_rt(sess, op=S.OP_READ_TUNABLEOP_RESULTS, tunableop_validators=vals,
                   tunableop_results=[default])).tunableop_read

    # What one identity's workers signed loads for it, and for no other
    # identity, nor a worker without a key. (The tuned results above may
    # all be Default, so sign a record the way the worker does.)
    from reflop_worker.tuning import _validators

    rec = cpb.TunableOpResult(op_signature=forged.op_signature, params_signature="nn_16_16_16_ld_16_16_16",
                              solution=algo)
    mac = sess.tuning._mac(_validators(), rec.op_signature, rec.params_signature, rec.solution)
    assert _ok(_rt(sess, op=S.OP_READ_TUNABLEOP_RESULTS, tunableop_validators=vals, tunableop_results=[rec],
                   tunableop_macs=[mac])).tunableop_read
    for other in (_session(("tuning",), key=b"z" * 32), _session(("tuning",), key=b"")):
        _err(_rt(other, op=S.OP_READ_TUNABLEOP_RESULTS, tunableop_validators=vals, tunableop_results=[rec],
                 tunableop_macs=[mac]), cpb.ERROR_PERMISSION_DENIED)
    assert not any(len(x.mac) for x in _ok(_rt(_session(key=b""), op=S.OP_GET_TUNABLEOP_RESULTS)).tunableop_results)


@cuda
def test_a_signature_binds_the_gpu_it_was_tuned_on():
    """Two GPUs of an Owner can share PyTorch and cuBLASLt validators: a
    result signed for one does not load on a worker of another model."""
    from reflop_worker.tuning import _validators

    sess = _session(("tuning",))
    vals = _ok(_rt(sess, op=S.OP_GET_TUNING)).tunableop_validators
    rec = cpb.TunableOpResult(op_signature="GemmTunableOp_float_NN", params_signature="nn_16_16_16_ld_16_16_16",
                              solution="Gemm_Cublaslt_id_20_tile_16_stages_28_splitk_1_red_0_swizzle_0_custom_0_"
                                       "inner_0_cluster_0")
    mac = sess.tuning._mac(_validators(), rec.op_signature, rec.params_signature, rec.solution)
    other = _session(("tuning",))
    other.tuning.device_id = "NVIDIA A100-SXM4-80GB:8.0"
    _err(_rt(other, op=S.OP_READ_TUNABLEOP_RESULTS, tunableop_validators=vals, tunableop_results=[rec],
             tunableop_macs=[mac]), cpb.ERROR_PERMISSION_DENIED)
    assert _ok(_rt(sess, op=S.OP_READ_TUNABLEOP_RESULTS, tunableop_validators=vals, tunableop_results=[rec],
                   tunableop_macs=[mac])).tunableop_read


@cuda
def test_a_file_for_another_runtime_reads_false():
    sess = _session(("tuning",))
    r = _tuned(sess)
    vals, recs = list(r.tunableop_validators), list(r.tunableop_results)
    macs = [x.mac for x in recs]
    changed = [cpb.TunableOpValidator(key=v.key, value=v.value + "x") for v in vals]
    extra = vals + [cpb.TunableOpValidator(key="EXTRA", value="1")]
    for v in (changed, vals[:-1], extra, []):
        assert not _ok(_rt(sess, op=S.OP_READ_TUNABLEOP_RESULTS, tunableop_validators=v, tunableop_results=recs,
                           tunableop_macs=macs)).tunableop_read


@cuda
@pytest.mark.parametrize("field", ["Gemm,x", "a\nb", "", "x" * 513, "é"])
def test_record_fields_that_would_break_the_file_are_refused(field):
    sess = _session(("tuning",))
    vals = _ok(_rt(sess, op=S.OP_GET_TUNING)).tunableop_validators
    rec = cpb.TunableOpResult(op_signature="GemmTunableOp_float_NN", params_signature=field, solution="Default")
    _err(_rt(sess, op=S.OP_READ_TUNABLEOP_RESULTS, tunableop_validators=vals, tunableop_results=[rec]),
         cpb.ERROR_BINDING)


@cuda
def test_too_many_records_are_refused_before_any_is_checked():
    sess = _session(("tuning",))
    rec = cpb.TunableOpResult(op_signature="GemmTunableOp_float_NN", params_signature="nn", solution="Default")
    _err(_rt(sess, op=S.OP_READ_TUNABLEOP_RESULTS, tunableop_results=[rec] * (RESULTS_MAX + 1)),
         cpb.ERROR_RESOURCE_LIMIT)


@cuda
def test_the_load_file_must_still_be_the_one_reflopd_opened(tmp_path):
    path = tmp_path / "load.csv"
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    load = LoadFile(fd, str(path))
    load.fill(b"x")
    os.unlink(path)
    path.write_text("")  # another file at the path TunableOp reads
    with pytest.raises(Exception, match="replaced"):
        load.fill(b"y")
    os.close(fd)


def _mm(sess, n):
    f32 = torch.float32
    g = graph(sess, [(f32, (n, n)), (f32, (n, n))], [("aten.mm.default", [tin(0), tin(1)])], [(f32, (n, n))])
    reg = register(sess, g)
    assert reg.WhichOneof("body") == "graph_registered", reg
    return reg.graph_registered


def _execute(sess, h, n):
    ex = cpb.Execute(graph_hash=h)
    for _ in range(2):
        ex.bindings.append(tensor_binding(torch.ones(n, n)))
    ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
    return call(sess, cpb.Envelope(request_id=2, execute=ex))[0]


@cuda
def test_v5_charges_the_workspace_the_session_set():
    n = 64
    sess = _session(quota=96 << 20)
    reg = _mm(sess, n)
    assert reg.peak_memory_bytes >= cost.GEMM_WORKSPACE
    assert _execute(sess, reg.graph_hash, n).WhichOneof("body") == "execute_result"
    # A program registered before the change is counted again before it runs.
    _ok(_rt(sess, op=S.OP_SET_TUNING, tuning=cpb.TuningSettings(cublas_workspace_bytes=128 << 20)))
    assert cost.gemm_workspace() == 128 << 20
    r = _execute(sess, reg.graph_hash, n)
    assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_QUOTA, r
    # And one registered after it.
    r = register(sess, graph(sess, [(torch.float32, (n, n + 1))] * 1 + [(torch.float32, (n + 1, n))],
                             [("aten.mm.default", [tin(0), tin(1)])], [(torch.float32, (n, n))]))
    assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_QUOTA, r
    # cuBLASLt's workspace is charged the same way.
    _ok(_rt(sess, op=S.OP_SET_TUNING, tuning=cpb.TuningSettings(reset_cublas_workspace=True,
                                                                 cublaslt_workspace_bytes=128 << 20)))
    for _ in range(2):  # a refused program is checked again at every execute
        assert _execute(sess, reg.graph_hash, n).error.code == cpb.ERROR_QUOTA
    _ok(_rt(sess, op=S.OP_SET_TUNING, tuning=cpb.TuningSettings(reset_cublaslt_workspace=True)))
    assert _execute(sess, reg.graph_hash, n).WhichOneof("body") == "execute_result"


@cuda
def test_a_refused_tolerance_changes_nothing_and_a_valid_one_is_charged():
    """PyTorch refuses tolerances that are not positive. Checked before
    anything changes: otherwise TunableOp and its rotating buffer would be on
    with V5 still charging the old workspace."""
    sess = _session(("tuning",), quota=96 << 20)
    reg = _mm(sess, 64)
    bad = cpb.TuningSettings(tunableop_enabled=True, tunableop_rotating_buffer_mb=512, tunableop_numerical_check=True,
                             tunableop_atol=0.0, tunableop_rtol=1e-5)
    assert "must be positive" in _err(_rt(sess, op=S.OP_SET_TUNING, tuning=bad), cpb.ERROR_BINDING)
    assert not torch.cuda.tunable.is_enabled() and cost.tuning_bytes(1, 1) == 0
    assert _execute(sess, reg.graph_hash, 64).WhichOneof("body") == "execute_result"
    bad.tunableop_atol = 1e-3
    _ok(_rt(sess, op=S.OP_SET_TUNING, tuning=bad))
    # 3 bytes a GEMM: buffer / 3 + 1 copies of three 512-byte blocks (ADR-189).
    assert cost.tuning_bytes(2, 1) == ((512 << 20) // 3 + 1) * 3 * 512 + cost.NUMERICAL_CHECK_COPIES
    assert _execute(sess, reg.graph_hash, 64).error.code == cpb.ERROR_QUOTA


@cuda
def test_taking_the_allowance_away_stops_tuning_at_once():
    """reflopd sends OwnerAllowed when a reload changes the identity's
    allowances; without tuning, the worker turns TunableOp off, and on again
    when it is given back."""
    sess = _session(("tuning", "gpu-info"))
    _ok(_rt(sess, op=S.OP_SET_TUNING, tuning=cpb.TuningSettings(tunableop_enabled=True,
                                                                 tunableop_rotating_buffer_mb=64)))
    assert torch.cuda.tunable.is_enabled() and cost.tuning_bytes(0, 0) == 64 << 20
    sess.set_owner_allowed(["gpu-info"])
    assert not torch.cuda.tunable.is_enabled() and cost.tuning_bytes(0, 0) == 0
    a = torch.randn(88, 88, device="cuda")
    (a @ a).sum().item()
    assert not any("_88_" in r[1] for r in torch.cuda.tunable.get_results())
    _err(_rt(sess, op=S.OP_SET_TUNING, tuning=cpb.TuningSettings(tunableop_enabled=True)),
         cpb.ERROR_PERMISSION_DENIED)
    sess.set_owner_allowed(["gpu-info", "tuning"])  # given back: on again, as the Guest left it
    assert torch.cuda.tunable.is_enabled()
    _ok(_rt(sess, op=S.OP_SET_TUNING, tuning=cpb.TuningSettings(tunableop_enabled=False)))
    sess.set_owner_allowed(["gpu-info"])
    sess.set_owner_allowed(["gpu-info", "tuning"])  # the Guest turned it off: it stays off
    assert not torch.cuda.tunable.is_enabled()


def _mm_shaped(sess, m, k):
    f32 = torch.float32
    g = graph(sess, [(f32, (m, k)), (f32, (k, m))], [("aten.mm.default", [tin(0), tin(1)])], [(f32, (m, m))])
    reg = register(sess, g)
    assert reg.WhichOneof("body") == "graph_registered", reg
    return reg.graph_registered


def _tuning_memory(case: str) -> int:
    """MiB the device lost (the allocator took, in the small cases) while the
    worker ran one GEMM, beyond what V5 charged for its program: untuned; tuned with a 512 MiB rotating buffer;
    tuned with the numerical check and no buffer. The result is 64 MiB, the
    operands 1 MiB each (the inline limit)."""
    import threading

    sess = _session(("tuning",))
    m, k = 4096, 64
    t = cpb.TuningSettings(tunableop_enabled=True, tunableop_max_tuning_iterations=3)
    if case == "rotating":
        t.tunableop_rotating_buffer_mb = 512
    elif case == "tiny":  # a 1x1 GEMM: 1 MiB of buffer is 87382 copies of 3 blocks
        t.tunableop_rotating_buffer_mb = 1
    elif case == "check":
        t.tunableop_rotating_buffer_mb = 0
        t.tunableop_numerical_check, t.tunableop_atol, t.tunableop_rtol = True, 1e-1, 1e-1
    elif case == "cdist_small":  # a GEMM inside an op, of 1 KiB tensors, with a buffer
        t.tunableop_rotating_buffer_mb = 60
    if case == "cdist":  # an op with a GEMM inside, whose result is the op's output
        t.tunableop_rotating_buffer_mb = 0
        t.tunableop_numerical_check, t.tunableop_atol, t.tunableop_rtol = True, 1e-1, 1e-1
    if case != "untuned":
        _ok(_rt(sess, op=S.OP_SET_TUNING, tuning=t))
    shapes = [(m, k), (k, m)]
    if case in ("cdist", "cdist_small"):
        f32 = torch.float32
        # 26 rows: over 25, so the p = 2 distance is a GEMM of padded copies.
        shapes = [(m, k), (m, k)] if case == "cdist" else [(26, 1), (7, 1)]
        g = graph(sess, [(f32, shapes[0]), (f32, shapes[1])],
                  [("aten._cdist_forward.default", [tin(0), tin(1), F(2.0), NONE])],
                  [(f32, (shapes[0][0], shapes[1][0]))])
        r = register(sess, g)
        assert r.WhichOneof("body") == "graph_registered", r
        reg = r.graph_registered
    elif case == "tiny":
        m = k = 1
        shapes = [(m, k), (k, m)]
        reg = _mm_shaped(sess, m, k)
    else:
        reg = _mm_shaped(sess, m, k)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    small = case in ("tiny", "cdist_small")
    torch.cuda.reset_peak_memory_stats()
    held = torch.cuda.memory_reserved()
    free0 = torch.cuda.mem_get_info()[0]
    low, stop = [free0], threading.Event()

    def watch():
        while not stop.is_set():
            low[0] = min(low[0], torch.cuda.mem_get_info()[0])
            stop.wait(0.001)

    th = threading.Thread(target=watch)
    th.start()
    try:
        ex = cpb.Execute(graph_hash=reg.graph_hash)
        ex.bindings.append(tensor_binding(torch.ones(*shapes[0])))
        ex.bindings.append(tensor_binding(torch.ones(*shapes[1])))
        ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_DISCARD))
        r = call(sess, cpb.Envelope(request_id=2, execute=ex))[0]
        assert r.WhichOneof("body") == "execute_result", r.error
        torch.cuda.synchronize()
    finally:
        stop.set()
        th.join()
    assert bool(torch.cuda.tunable.get_results()) == (case != "untuned")
    # The small cases check the allocator's blocks alone: the kernels cuBLASLt
    # loads for its candidates take up to 66 MiB more on an A100 and an H100.
    used = torch.cuda.max_memory_reserved() - held if small else free0 - low[0]
    if case == "cdist_small":  # how far above the use V5's charge is, too
        print("over", max(0, reg.peak_memory_bytes - used) >> 20)
    return max(0, used - reg.peak_memory_bytes) >> 20


@cuda
def test_v5_charges_the_rotating_buffer_while_tuning():
    sess = _session(("tuning",))
    # The worker's workspace size: without CUBLAS_WORKSPACE_CONFIG, which
    # reflopd sets, PyTorch's default is smaller before sm_90.
    _ok(_rt(sess, op=S.OP_SET_TUNING, tuning=cpb.TuningSettings(cublas_workspace_bytes=cost.GEMM_WORKSPACE)))
    reg = _mm(sess, 32)
    base = reg.peak_memory_bytes
    _ok(_rt(sess, op=S.OP_SET_TUNING, tuning=cpb.TuningSettings(tunableop_enabled=True,
                                                                 tunableop_rotating_buffer_mb=100)))
    # rotating / (A + B + C) + 1 copies of A, B and C (4 KiB each), each
    # tensor rounded to the allocator's 512 bytes, A and B within one block.
    copies = (100 << 20) // (3 * 4096) + 1
    assert _mm(sess, 32).peak_memory_bytes == base + copies * (2 * 4096 + 512 + 4096)
    # 2048 MiB overflows PyTorch's int: it uses the L2 cache's size, as reported.
    _ok(_rt(sess, op=S.OP_SET_TUNING, tuning=cpb.TuningSettings(tunableop_rotating_buffer_mb=2048)))
    assert cost.tuning_bytes(0, 0) == torch.cuda.tunable.get_rotating_buffer_size()
    # Without a buffer, a copy of the result; with the numerical check, 8 more.
    _ok(_rt(sess, op=S.OP_SET_TUNING, tuning=cpb.TuningSettings(tunableop_rotating_buffer_mb=0)))
    assert cost.tuning_bytes(10, 1) == 1
    _ok(_rt(sess, op=S.OP_SET_TUNING, tuning=cpb.TuningSettings(
        tunableop_numerical_check=True, tunableop_atol=1e-3, tunableop_rtol=1e-3)))
    assert cost.tuning_bytes(10, 1) == 1 + cost.NUMERICAL_CHECK_COPIES
    # Not while results are only looked up.
    _ok(_rt(sess, op=S.OP_SET_TUNING, tuning=cpb.TuningSettings(tunableop_tuning=False)))
    assert cost.tuning_bytes(10, 1) == 0


@cuda
def test_tuning_allocates_little_beyond_v5():
    # A fresh process: the allocator and TunableOp start from nothing.
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8",
               PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    extra = {}
    for case in ("untuned", "rotating", "check", "cdist", "tiny", "cdist_small"):
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run([sys.executable, __file__, case], env=env, capture_output=True, text=True,
                               timeout=300, cwd=d)
        assert p.returncode == 0, p.stdout + p.stderr
        lines = p.stdout.strip().splitlines()
        extra[case] = int(lines[-1])
        if case == "cdist_small":
            over = int(next(x for x in lines if x.startswith("over ")).split()[1])
    # Beyond what an untuned first GEMM costs (the cuBLAS handle, which V5
    # does not count, 36 MiB): measured 0 for both on an RTX 5070 (torch
    # 2.15). Without V5's tuning charge, the rotating buffer's copies (over
    # 512 MiB) and the numerical check's copies of the 64 MiB result (about
    # 7.5 of them) were not counted, nor were cdist's, whose inner GEMM
    # writes its output.
    for case in ("rotating", "check", "cdist"):
        assert extra[case] - extra["untuned"] < 64, f"tuning used {extra} MiB beyond V5's count"
    # A tiny GEMM's copies are mostly the allocator's 512-byte blocks: 128 MiB
    # for a 1 MiB buffer, which V5 charged as 1 MiB before (ADR-189).
    assert extra["tiny"] < 8, f"tuning used {extra} MiB beyond V5's count"
    # The same inside an op: cdist's inner GEMM of 312, 84 and 728 bytes
    # makes about 56,000 sets of 2 KiB from a 60 MiB buffer, while V5 saw
    # only the op's inflated sizes (found in #388's review).
    assert extra["cdist_small"] < 8, f"tuning used {extra} MiB beyond V5's count"
    # ...and not far above it: the floor is that GEMM's own size, not the op's
    # smallest tensor (#388's review). Measured: 29 MiB.
    assert over < 64, f"V5 charged {over} MiB more than the cdist used"


SMALL_GEMMS = {
    "matrix_exp": ("aten.linalg_matrix_exp.default", lambda: [torch.eye(3) * 0.1]),
    "matrix_exp of a batch, by norm": ("aten.linalg_matrix_exp.default", lambda: [
        torch.eye(3).repeat(3, 1, 1) * torch.tensor([1e-3, 1.0, 50.0]).view(3, 1, 1)]),
    "addmm": ("aten.addmm.default", lambda: [torch.ones(16, 16), torch.ones(16, 1), torch.ones(1, 16), 1, 1]),
    "baddbmm": ("aten.baddbmm.default", lambda: [torch.ones(2, 6, 6), torch.ones(2, 6, 1), torch.ones(2, 1, 6), 1, 1]),
    "addbmm": ("aten.addbmm.default", lambda: [torch.ones(2, 2), torch.ones(8, 2, 9), torch.ones(8, 9, 2), 1, 1]),
    "affine_grid": ("aten.affine_grid_generator.default", lambda: [torch.ones(1, 2, 3), [1, 1, 2, 2], False]),
    "pinv": ("aten.linalg_pinv.atol_rtol_tensor", lambda: [torch.eye(3, 2), None, None, False]),
}


@cuda
@pytest.mark.parametrize("name", SMALL_GEMMS)
def test_v5_charges_the_copies_of_a_small_gemm_inside_an_op(name):
    # Measured as the allocator's peak. V5 sized the copies by all of the
    # op's inputs, more than its smallest GEMM has: matrix_exp of 3 x 3 took
    # 749 MB, charged 93 (the graph fuzzer with TunableOp on).
    from parity import Call, encode, graph_of, infer_outputs

    sess = _session(("tuning",))
    _ok(_rt(sess, op=S.OP_SET_TUNING, tuning=cpb.TuningSettings(
        tunableop_enabled=True, tunableop_max_tuning_iterations=2, tunableop_rotating_buffer_mb=4,
        cublas_workspace_bytes=1 << 20)))
    _ok(_rt(sess, op=S.OP_CLEAR_TUNABLEOP_RESULTS))
    op, args = SMALL_GEMMS[name]
    call_ = Call(op, args())
    outs, err = infer_outputs(sess, call_)
    assert err is None, err
    inputs, nodes = encode(sess, call_)
    r = register(sess, graph_of(sess, inputs, nodes, outs))
    assert r.WhichOneof("body") == "graph_registered", r
    ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash)
    ex.bindings.extend(tensor_binding(t) for t in inputs)
    ex.outputs.extend(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_DISCARD) for _ in outs)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    got = call(sess, cpb.Envelope(request_id=2, execute=ex))[0]
    assert got.WhichOneof("body") == "execute_result", got.error
    torch.cuda.synchronize()
    used = torch.cuda.max_memory_allocated() - before
    assert torch.cuda.tunable.get_results(), "nothing was tuned"
    assert used <= r.graph_registered.peak_memory_bytes + (64 << 10), (used, r.graph_registered.peak_memory_bytes)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    print(_tuning_memory(sys.argv[1]))
