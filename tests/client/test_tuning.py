# SPDX-License-Identifier: Apache-2.0
"""torch.cuda.tunable, the cuBLAS workspace sizes and the cuDNN benchmark
limit under reflop run (reflop/_shim_tuning.py, ADR-168), through the
torch._C bindings the shim installs, here on in-process sessions. The
in-process worker shares this process, so on CUDA its TunableOp is
torch.cuda.tunable's own here: each test puts it back."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import reflop
import torch
from reflop import _session_state as state
from reflop import _shim_tuning as T
from reflop import session
from reflop.errors import ReflopError

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def fresh(tmp_path, monkeypatch):
    """A process that set nothing yet; PyTorch's TunableOp as it found it."""
    monkeypatch.setattr(T, "_P", T._Process())
    for k in list(os.environ):
        if k.startswith("PYTORCH_TUNABLEOP_"):
            monkeypatch.delenv(k)
    monkeypatch.chdir(tmp_path)  # results files PyTorch or the client write
    yield
    if torch.cuda.is_available():
        tun = torch.cuda.tunable
        tun.enable(False)
        tun.tuning_enable(True)
        tun.set_max_tuning_iterations(100)
        tun.set_max_tuning_duration(30)
        tun.set_filename(str(tmp_path / "native.csv"))  # PyTorch writes new results at exit
        tun._clear_all()
        torch._C._cuda_resetCublasWorkspaceSize()
        torch._C._cuda_resetCublasLtWorkspaceSize()
        from reflop_worker import cost

        cost.set_gemm_charge(cost.GEMM_WORKSPACE, 0)


@pytest.fixture(scope="module")
def plain_dev(devname):
    return reflop.device(index=123, local=devname)


@pytest.fixture(scope="module")
def tuning_dev(devname):
    """A session whose in-process Owner allowed tuning."""
    os.environ["REFLOP_LOCAL_ALLOW"] = "tuning"
    try:
        return reflop.device(index=124, local=devname)
    finally:
        del os.environ["REFLOP_LOCAL_ALLOW"]


def _bind(sess):
    sess.tuning_ready, sess.tuning_values = False, None
    return T.bindings(lambda: sess, lambda: sess)


def _cuda(devname):
    if devname != "cuda":
        pytest.skip("needs CUDA")


def test_switches_and_the_filename_answer_without_a_session():
    def no_session():
        raise AssertionError("opened a session")

    B = T.bindings(no_session, lambda: None)
    assert not B["_cuda_tunableop_is_enabled"]() and B["_cuda_tunableop_tuning_is_enabled"]()
    assert not B["_cuda_record_untuned_is_enabled"]() and not B["_cuda_tunableop_wildcard_fallback_is_enabled"]()
    B["_cuda_tunableop_tuning_enable"](False)
    B["_cuda_tunableop_set_max_tuning_iterations"](5)
    B["_cuda_tunableop_enable"](False)
    assert not B["_cuda_tunableop_tuning_is_enabled"]() and B["_cuda_tunableop_get_max_tuning_iterations"]() == 5
    assert B["_cuda_tunableop_get_filename"]() == ""
    B["_cuda_tunableop_set_filename"]("r.csv", True)
    assert B["_cuda_tunableop_get_filename"]() == "r0.csv"
    assert B["_cuda_tunableop_get_results"]() == ()
    assert B["_cuda_tunableop_read_file"]("") is False
    for name, bad in (("_cuda_tunableop_enable", 1), ("_cuda_tunableop_set_max_tuning_duration", 1.5),
                      ("_cuda_tunableop_set_filename", 3)):
        with pytest.raises(TypeError):
            B[name](bad)
    with pytest.raises(RuntimeError, match="Overflow"):
        B["_cuda_tunableop_set_max_tuning_duration"](1 << 40)
    with pytest.raises(RuntimeError, match="dynamic dims mask"):
        B["_cuda_tunableop_push_dynamic_dims_mask"](16)
    with pytest.raises(TypeError):
        B["_cuda_tunableop_pop_dynamic_dims_mask"](object())


def test_environment_pins_settings_as_in_pytorch(monkeypatch):
    monkeypatch.setenv("PYTORCH_TUNABLEOP_TUNING", "0")
    monkeypatch.setenv("PYTORCH_TUNABLEOP_RECORD_UNTUNED", "1")
    monkeypatch.setenv("PYTORCH_TUNABLEOP_MAX_TUNING_ITERATIONS", "9")
    monkeypatch.setenv("PYTORCH_TUNABLEOP_ENABLED", "0")  # only "1" pins it
    B = T.bindings(lambda: None, lambda: None)
    B["_cuda_tunableop_tuning_enable"](True)
    B["_cuda_record_untuned_enable"](False)
    B["_cuda_tunableop_set_max_tuning_iterations"](55)
    assert not B["_cuda_tunableop_tuning_is_enabled"]() and B["_cuda_record_untuned_is_enabled"]()
    assert B["_cuda_tunableop_get_max_tuning_iterations"]() == 9
    assert not B["_cuda_tunableop_is_enabled"]()
    settings = T._P.settings()
    assert not settings.tunableop_tuning and settings.tunableop_max_tuning_iterations == 9


def test_turning_on_names_the_owners_command(devname, plain_dev):
    sess = session.of_device(plain_dev)
    B = _bind(sess)
    with pytest.raises(ReflopError, match="has not allowed for you.*`reflopd allow .* tuning`"):
        B["_cuda_tunableop_enable"](True)
    assert not B["_cuda_tunableop_is_enabled"]()
    if devname == "cuda":
        assert not torch.cuda.tunable.is_enabled()
    caps = list(sess.caps.capabilities)
    try:  # an Owner without allowances says it is too old instead
        del sess.caps.capabilities[:]
        sess.caps.capabilities.extend(c for c in caps if c != state.OWNER_ALLOW)
        with pytest.raises(ReflopError, match=f"reflopd {state.OWNER_ALLOW_VERSION} or newer"):
            B["_cuda_tunableop_enable"](True)
        del sess.caps.capabilities[:]
        sess.caps.capabilities.extend(c for c in caps if c != T.CAPABILITY)
        with pytest.raises(ReflopError, match=f"reflopd {state.OWNER_ALLOW_VERSION} or newer"):
            B["_cuda_tunableop_get_max_tuning_duration"]()
    finally:
        del sess.caps.capabilities[:]
        sess.caps.capabilities.extend(caps)


def test_cpu_sessions_have_no_tuning(devname, tuning_dev):
    if devname != "cpu":
        pytest.skip("the session is on CUDA")
    B = _bind(session.of_device(tuning_dev))
    for call in (lambda: B["_cuda_tunableop_enable"](True), B["_cuda_get_cudnn_benchmark_limit"],
                 B["_cuda_getCublasWorkspaceSize"], B["_cuda_tunableop_get_validators"]):
        with pytest.raises(ReflopError, match="needs a CUDA device"):
            call()
    assert B["_cuda_tunableop_get_results"]() == ()


def test_settings_reach_the_worker(devname, tuning_dev):
    _cuda(devname)
    sess = session.of_device(tuning_dev)
    B = _bind(sess)
    tun = torch.cuda.tunable
    # The worker's values before any is set.
    assert B["_cuda_tunableop_get_max_tuning_duration"]() == tun.get_max_tuning_duration()
    assert B["_cuda_getCublasWorkspaceSize"]() == torch._C._cuda_getCublasWorkspaceSize()
    assert B["_cuda_tunableop_get_validators"]() == tun.get_validators()
    B["_cuda_tunableop_enable"](True)
    B["_cuda_tunableop_set_max_tuning_iterations"](17)
    B["_cuda_tunableop_set_max_tuning_duration"](11)
    B["_cuda_tunableop_set_rotating_buffer_size"](3)
    B["_cuda_tunableop_set_numerical_check_tolerances"](True, 1e-3, 1e-4)
    B["_cuda_set_cudnn_benchmark_limit"](4)
    B["_cuda_setCublasWorkspaceSize"](48 << 20)
    reflop.synchronize()
    assert tun.is_enabled() and tun.get_max_tuning_iterations() == 17 and tun.get_max_tuning_duration() == 11
    assert tun.get_rotating_buffer_size() == 3 << 20 == B["_cuda_tunableop_get_rotating_buffer_size"]()
    assert torch._C._cuda_get_cudnn_benchmark_limit() == 4 == B["_cuda_get_cudnn_benchmark_limit"]()
    assert torch._C._cuda_getCublasWorkspaceSize() == 48 << 20 == B["_cuda_getCublasWorkspaceSize"]()
    a = torch.randn(80, 80, device=tuning_dev)
    assert torch.allclose((a @ a).cpu(), a.cpu() @ a.cpu(), atol=1e-3)
    assert any(r[1].startswith("nn_80_80_80") for r in B["_cuda_tunableop_get_results"]())
    B["_cuda_resetCublasWorkspaceSize"]()
    reflop.synchronize()
    assert B["_cuda_getCublasWorkspaceSize"]() == torch._C._cuda_getCublasWorkspaceSize() != 48 << 20

    # A worker that replaced the session's (reflop.recover, reflop.resume) gets them again.
    tun.enable(False)
    tun.set_max_tuning_iterations(100)
    state.reapply(sess)
    reflop.synchronize()
    assert tun.is_enabled() and tun.get_max_tuning_iterations() == 17


def test_dynamic_dims_mask_follows_the_process_stack(devname, tuning_dev):
    _cuda(devname)
    sess = session.of_device(tuning_dev)
    B = _bind(sess)
    sent = []
    real = T._send
    try:
        T._send = lambda s, t, wait=False: (sent.append(t.tunableop_dynamic_dims_mask), real(s, t, wait=wait))
        outer = B["_cuda_tunableop_push_dynamic_dims_mask"](1)
        inner = B["_cuda_tunableop_push_dynamic_dims_mask"](6)
        B["_cuda_tunableop_pop_dynamic_dims_mask"](inner)
        B["_cuda_tunableop_pop_dynamic_dims_mask"](outer)
    finally:
        T._send = real
    reflop.synchronize()
    assert sent == [1, 6, 1, 0]


def _tune(dev, B, n):
    B["_cuda_tunableop_enable"](True)
    a = torch.randn(n, n, device=dev)
    (a @ a).sum().item()


def test_results_files_load_only_what_the_owner_signed(devname, tuning_dev, tmp_path):
    _cuda(devname)
    sess = session.of_device(tuning_dev)
    B = _bind(sess)
    B["_cuda_tunableop_set_filename"]("res.csv", False)
    _tune(tuning_dev, B, 72)
    T.at_exit(sess)  # what the process's end writes
    text = Path("res.csv").read_text()
    assert text.startswith("Validator,PT_VERSION,") and "nn_72_72_72" in text
    assert Path("res.csv" + T.SIG_SUFFIX).read_text().startswith(T.SIG_HEADER)
    written = Path("res.csv").stat().st_mtime_ns

    torch.cuda.tunable._clear_all()
    T._P = T._Process()
    B = _bind(sess)
    assert B["_cuda_tunableop_read_file"]("res.csv")
    assert any("nn_72_72_72" in r[1] for r in torch.cuda.tunable.get_results())
    assert B["_cuda_tunableop_read_file"]("missing.csv") is False

    # A record the Owner's workers did not find: refused, by name.
    good = [line for line in text.splitlines() if line.startswith("Gemm")][0]
    op = good.split(",")[0]
    forged = f"{op},nn_9_9_9_ld_9_9_9,Gemm_Cublaslt_id_20_tile_16_stages_28_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_0"
    Path("forged.csv").write_text(text + forged + ",0.1\n")
    Path("forged.csv" + T.SIG_SUFFIX).write_text(Path("res.csv" + T.SIG_SUFFIX).read_text())
    with pytest.raises(ReflopError, match="nn_9_9_9.*was not found by this reFLOP Owner's workers"):
        B["_cuda_tunableop_read_file"]("forged.csv")
    # Default names no algorithm, and a file without its signatures loads only those.
    Path("default.csv").write_text(text.split("Gemm")[0] + f"{op},nn_9_9_9_ld_9_9_9,Default,0.1\n")
    assert B["_cuda_tunableop_read_file"]("default.csv")
    Path("unsigned.csv").write_text(text)
    if any(line.split(",")[2] != "Default" for line in text.splitlines() if line.startswith("Gemm")):
        with pytest.raises(ReflopError, match="reflop-sig"):
            B["_cuda_tunableop_read_file"]("unsigned.csv")

    # TunableOp's first use reads the file, skipping what is not signed, and
    # nothing new is tuned: the process's end leaves the file alone.
    torch.cuda.tunable._clear_all()
    T._P = T._Process()
    B = _bind(sess)
    B["_cuda_tunableop_set_filename"]("forged.csv", False)
    with pytest.warns(UserWarning, match="no solution for 1 TunableOp results"):
        _tune(tuning_dev, B, 72)
    assert not any("nn_9_9_9" in r[1] for r in torch.cuda.tunable.get_results())
    # What was skipped is not "read": tuned again, it is new at the process's end.
    assert not any(k[1].startswith("nn_9_9_9") for k in T._P.loaded) and T._P.loaded
    T._P.filename = "res.csv"
    T.at_exit(sess)
    assert Path("res.csv").stat().st_mtime_ns == written


def test_the_process_end_writes_new_results(devname, tuning_dev, tmp_path):
    """Through the session module's exit hooks, as at interpreter exit."""
    _cuda(devname)
    sess = session.of_device(tuning_dev)
    B = _bind(sess)
    _tune(tuning_dev, B, 56)
    assert B["_cuda_tunableop_get_filename"]() == "tunableop_results0.csv"
    T.at_exit_hook(sess)
    assert "nn_56_56_56" in Path("tunableop_results0.csv").read_text()
    T._P.session = None  # another process's: nothing to write
    os.unlink("tunableop_results0.csv")
    T.at_exit_hook(sess)
    assert not Path("tunableop_results0.csv").exists()


def test_tune_gemm_in_file_runs_on_the_session(devname, tuning_dev, tmp_path):
    """PyTorch's offline tuning is Python over the shim's calls; here the
    same GEMM it would build, with the module's own checks first."""
    if devname != "cpu":
        pytest.skip("runs under the shim, on the CPU device")
    script = """
import torch
from reflop import ReflopError
tun = torch.cuda.tunable
assert not tun.is_enabled() and tun.tuning_is_enabled()
try:
    tun.tune_gemm_in_file("untuned.csv")
except AssertionError:  # PyTorch 2.10 asserts without a message
    pass
else:
    raise AssertionError("tune_gemm_in_file ran without TunableOp")
try:
    tun.enable(True)
except ReflopError as e:
    assert "reflopd allow" in str(e) and "tuning" in str(e), str(e)
else:
    raise AssertionError("enabled without the allowance")
try:
    tun.mgpu_tune_gemm_in_file("untuned?.csv", 2)
except ReflopError as e:
    assert "single logical CUDA device" in str(e)
tun.set_filename("x.csv", True)
assert tun.get_filename() == "x0.csv" and tun.read_file("") is False and tun.get_results() == ()
for call in (lambda: torch.backends.cudnn.benchmark_limit, tun.get_max_tuning_duration,
             lambda: torch._C._cuda_getCublasWorkspaceSize()):
    try:
        call()
    except ReflopError as e:
        assert "needs a CUDA device" in str(e), str(e)
    else:
        raise AssertionError(call)
"""
    (tmp_path / "probe.py").write_text(script)
    paths = [str(tmp_path), str(ROOT / "client/python"), str(ROOT / "server/worker")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), REFLOP_NO_KEYCHAIN="1", REFLOP_LOCAL="cpu",
               CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([sys.executable, "-m", "reflop", "run", sys.executable, str(tmp_path / "probe.py")], env=env,
                       capture_output=True, text=True, timeout=120, cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr


def test_no_request_is_sent_holding_the_settings_lock(devname, tuning_dev, monkeypatch):
    """Recovery holds the session's lock when it gives a new worker the
    settings, and the shim holds its own while a session becomes ready:
    the settings lock is never held across a request, so the orders cannot
    cross."""
    _cuda(devname)
    sess = session.of_device(tuning_dev)
    B = _bind(sess)
    real = state._request

    def request(*args, **kwargs):
        assert not T._P.lock._is_owned(), "a request sent under the settings lock"
        return real(*args, **kwargs)

    monkeypatch.setattr(state, "_request", request)
    B["_cuda_tunableop_set_max_tuning_iterations"](12)
    B["_cuda_tunableop_enable"](True)
    B["_cuda_tunableop_set_numerical_check_tolerances"](True, 1e-3, 1e-3)
    B["_cuda_tunableop_pop_dynamic_dims_mask"](B["_cuda_tunableop_push_dynamic_dims_mask"](2))
    B["_cuda_setCublasWorkspaceSize"](40 << 20)
    B["_cuda_resetCublasWorkspaceSize"]()
    B["_cuda_tunableop_get_results"]()
    B["_cuda_tunableop_clear_all"]()
    state.reapply(sess)
    T.at_exit(sess)
    reflop.synchronize()


def test_settings_from_the_environment_are_tracked(plain_dev, monkeypatch):
    """PYTORCH_TUNABLEOP_RECORD_UNTUNED=1 records untuned GEMMs as the API
    does: the process's end appends them."""
    monkeypatch.setenv("PYTORCH_TUNABLEOP_RECORD_UNTUNED", "1")
    sess = session.of_device(plain_dev)
    sess.tuning_ready = False
    T.ready(sess)
    assert T._P.recorded


def test_tolerances_are_checked_before_they_are_kept():
    B = T.bindings(lambda: None, lambda: None)
    for atol, rtol in ((0.0, 1e-5), (1e-5, -1.0), (float("nan"), 1e-5)):
        with pytest.raises(RuntimeError, match="must be positive"):
            B["_cuda_tunableop_set_numerical_check_tolerances"](True, atol, rtol)
    assert "tunableop_numerical_check" not in T._P.values


def test_recovery_reloads_read_files_and_clear_forgets_them(devname, tuning_dev):
    _cuda(devname)
    sess = session.of_device(tuning_dev)
    B = _bind(sess)
    B["_cuda_tunableop_set_filename"]("keep.csv", False)
    _tune(tuning_dev, B, 40)
    T.at_exit(sess)
    torch.cuda.tunable._clear_all()
    T._P = T._Process()
    B = _bind(sess)
    assert B["_cuda_tunableop_read_file"]("keep.csv")
    # A new worker with TunableOp off still gets the results read before.
    torch.cuda.tunable._clear_all()
    state.reapply(sess)
    reflop.synchronize()
    assert any("_40_" in r[1] for r in torch.cuda.tunable.get_results())
    B["_cuda_tunableop_clear_all"]()
    reflop.synchronize()
    assert T._P.read_from == [] and torch.cuda.tunable.get_results() == ()
    state.reapply(sess)
    reflop.synchronize()
    assert torch.cuda.tunable.get_results() == ()


def test_a_results_file_reflop_cannot_read_does_not_undo_enable(devname, tuning_dev, monkeypatch):
    """TunableOp is on in the worker once it took the setting: a file over
    reFLOP's size limit at the first read only warns."""
    _cuda(devname)
    sess = session.of_device(tuning_dev)
    B = _bind(sess)
    Path("big.csv").write_text("x" * 64)
    B["_cuda_tunableop_set_filename"]("big.csv", False)
    monkeypatch.setattr(T, "FILE_MAX", 16)
    with pytest.warns(UserWarning, match="did not read the TunableOp results in big.csv"):
        B["_cuda_tunableop_enable"](True)
    reflop.synchronize()
    assert B["_cuda_tunableop_is_enabled"]() and torch.cuda.tunable.is_enabled()


def test_the_process_end_waits_a_bounded_time_and_sends_no_work(devname, tuning_dev, monkeypatch):
    _cuda(devname)
    sess = session.of_device(tuning_dev)
    B = _bind(sess)
    _tune(tuning_dev, B, 24)
    seen = {}
    real = state._request

    def request(s, op, **kwargs):
        if op == T.S.OP_GET_TUNABLEOP_RESULTS:
            seen.update(kwargs)
        return real(s, op, **kwargs)

    monkeypatch.setattr(state, "_request", request)
    T.at_exit(sess)
    assert seen == {"flush": False, "timeout": T.EXIT_TIMEOUT_S}


def test_an_in_process_worker_closes_its_load_file(devname):
    _cuda(devname)
    from reflop.connection import LocalConnection

    c = LocalConnection("cuda")
    first = c._tuning_load
    c.new_session()  # a new worker: the old one's file goes
    assert first.fd == -1 and not os.path.exists(first.path)
    second = c._tuning_load
    assert second.fd >= 0 and os.path.exists(second.path)
    c.close()
    assert second.fd == -1 and not os.path.exists(second.path)


def test_a_new_worker_after_tuning_was_taken_away_gets_the_other_settings(devname, tuning_dev):
    """The Owner took tuning away (the worker turned TunableOp off), then a
    new worker takes over: the other settings still reach it, and turning
    TunableOp on there is refused with a warning, not an error later."""
    _cuda(devname)
    sess = session.of_device(tuning_dev)
    B = _bind(sess)
    B["_cuda_tunableop_enable"](True)
    B["_cuda_setCublasWorkspaceSize"](40 << 20)
    reflop.synchronize()
    worker = sess.conn.worker
    allowed = worker.owner_allowed
    try:
        worker.set_owner_allowed([])  # what reflopd's OwnerAllowed does
        assert not torch.cuda.tunable.is_enabled()
        torch._C._cuda_resetCublasWorkspaceSize()
        with pytest.warns(UserWarning, match="TunableOp is off in the new worker"):
            state.reapply(sess)
        reflop.synchronize()
        assert torch._C._cuda_getCublasWorkspaceSize() == 40 << 20 and not torch.cuda.tunable.is_enabled()
        assert not B["_cuda_tunableop_is_enabled"]()  # the process says what the worker does
    finally:
        worker.set_owner_allowed(allowed)


def test_the_results_file_named_after_enable_is_read(devname, tuning_dev):
    """PyTorch reads its file at the first GEMM, after any set_filename()."""
    _cuda(devname)
    sess = session.of_device(tuning_dev)
    B = _bind(sess)
    B["_cuda_tunableop_set_filename"]("named.csv", False)
    _tune(tuning_dev, B, 48)
    T.at_exit(sess)
    torch.cuda.tunable._clear_all()
    T._P = T._Process()
    B = _bind(sess)
    B["_cuda_tunableop_enable"](True)  # no tunableop_results0.csv here
    B["_cuda_tunableop_set_filename"]("named.csv", False)
    assert any("_48_" in r[1] for r in torch.cuda.tunable.get_results())
    assert T._P.read_from == ["named.csv"]


def test_no_results_are_read_while_recording_untuned(devname, tuning_dev):
    _cuda(devname)
    sess = session.of_device(tuning_dev)
    B = _bind(sess)
    B["_cuda_tunableop_set_filename"]("rec.csv", False)
    _tune(tuning_dev, B, 52)
    T.at_exit(sess)
    torch.cuda.tunable._clear_all()
    T._P = T._Process()
    B = _bind(sess)
    B["_cuda_tunableop_set_filename"]("rec.csv", False)
    B["_cuda_tunableop_tuning_enable"](False)
    B["_cuda_record_untuned_enable"](True)
    B["_cuda_tunableop_enable"](True)
    assert T._P.read_from == [] and torch.cuda.tunable.get_results() == ()
    B["_cuda_record_untuned_enable"](False)


def test_an_owner_without_tuning_settings_says_so(devname, plain_dev):
    _cuda(devname)
    sess = session.of_device(plain_dev)
    B = _bind(sess)
    caps = list(sess.caps.capabilities)
    try:
        del sess.caps.capabilities[:]
        sess.caps.capabilities.extend(c for c in caps if c != T.CAPABILITY)
        for call in (B["_cuda_tunableop_get_results"], B["_cuda_tunableop_clear_all"],
                     B["_cuda_resetCublasWorkspaceSize"], lambda: B["_cuda_tunableop_enable"](False),
                     lambda: B["_cuda_tunableop_push_dynamic_dims_mask"](1)):
            with pytest.raises(ReflopError, match=f"reflopd {state.OWNER_ALLOW_VERSION} or newer"):
                call()
    finally:
        del sess.caps.capabilities[:]
        sess.caps.capabilities.extend(caps)


def test_a_new_worker_under_the_environment_pin_and_other_errors(devname, tuning_dev, monkeypatch):
    """Pinned on by PYTORCH_TUNABLEOP_ENABLED=1, a refused turn-on keeps
    is_enabled() True and says so; an error other than the Owner's refusal
    is raised and changes no setting."""
    _cuda(devname)
    sess = session.of_device(tuning_dev)
    B = _bind(sess)
    B["_cuda_tunableop_enable"](True)
    reflop.synchronize()
    worker = sess.conn.worker
    allowed = worker.owner_allowed
    try:
        worker.set_owner_allowed([])
        monkeypatch.setenv("PYTORCH_TUNABLEOP_ENABLED", "1")
        T._P.pins = None
        with pytest.warns(UserWarning, match="PYTORCH_TUNABLEOP_ENABLED=1 keeps is_enabled"):
            state.reapply(sess)
        assert B["_cuda_tunableop_is_enabled"]()
    finally:
        worker.set_owner_allowed(allowed)
    monkeypatch.delenv("PYTORCH_TUNABLEOP_ENABLED")
    T._P.pins = None

    real = T._send

    def lost(s, t, wait=False):
        if t.tunableop_enabled:
            raise ReflopError("the worker is gone")
        return real(s, t, wait=wait)

    monkeypatch.setattr(T, "_send", lost)
    with pytest.raises(ReflopError, match="the worker is gone"):
        state.reapply(sess)
    assert B["_cuda_tunableop_is_enabled"]()
