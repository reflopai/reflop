# SPDX-License-Identifier: Apache-2.0
"""reflop.save/load, automatic checkpoints and reflop.recover (ADR-028,
ADR-029), through the client API and the in-process worker."""

import gc
import random
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import reflop
import torch
import torch.nn as nn
import torch.nn.functional as F
from reflop import session as S
from reflop.tensor import is_remote as _is_remote
from reflop_worker import checkpoint


@pytest.fixture
def owner_interval(monkeypatch):
    def set_(seconds):
        monkeypatch.setenv("REFLOP_LOCAL_CHECKPOINT_S", str(seconds))
    yield set_
    reflop.close()


def model_on(dev, capturable=False):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Dropout(0.1), nn.Linear(16, 3)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2, capturable=capturable)
    x = torch.randn(32, 8).to(dev)
    y = torch.randint(0, 3, (32,)).to(dev)

    def step(x, y):
        opt.zero_grad(set_to_none=False)
        loss = F.cross_entropy(m(x), y)
        loss.backward()
        opt.step()
        return loss
    step.opt = opt
    return m, step, x, y


def take_checkpoint(sess):
    ck = sess.checkpoints
    n = ck.saved
    ck.start -= 10_000  # due now (tests do not wait an interval)
    ck.last_ok = None
    ck.last_try = float("-inf")  # 0.0 is a recent try on a machine that just booted
    reflop.step_boundary()
    reflop.synchronize()
    t0 = time.time()
    while ck.saved == n and time.time() - t0 < 30:
        time.sleep(0.01)
    assert ck.saved == n + 1


def test_owner_must_enable(owner_interval):
    owner_interval(0)
    with pytest.raises(reflop.ReflopError, match="has not enabled checkpoints"):
        reflop.device(local="cpu", checkpoint=True)


def test_interval_never_below_the_owners(owner_interval, capsys):
    owner_interval(600)
    with pytest.raises(reflop.ReflopError, match="allows one checkpoint every 10 min"):
        reflop.device(local="cpu", checkpoint=True, checkpoint_interval=60)
    reflop.device(local="cpu", checkpoint=True, checkpoint_interval=900)
    assert S.current().checkpoints.interval == 900
    err = capsys.readouterr().err
    assert "checkpoints on (one every 15 min, on the Owner's disk)" in err and "doubles" in err


@pytest.mark.parametrize("mode", ["eager", "capture"])
def test_recover_continues_from_the_checkpoint(owner_interval, mode):
    owner_interval(1)
    dev = reflop.device(local="cpu", checkpoint=True)
    sess = S.current()
    m, step, x, y = model_on(dev, capturable=mode == "capture")
    fn = reflop.capture(step) if mode == "capture" else step
    for _ in range(4):
        fn(x, y)
        reflop.step_boundary()
    reflop.checkpoint_tag({"step": 4})
    take_checkpoint(sess)
    at_ckpt = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    for _ in range(3):
        fn(x, y)
        reflop.step_boundary()
    later = (torch.ones(2) * 5).to(dev)
    sess.conn.kill_worker()
    with pytest.raises(reflop.SessionLostError, match="reflop.recover"):
        fn(x, y)
        reflop.step_boundary()
        reflop.synchronize()
    assert reflop.recover() == {"step": 4}
    for k, v in m.state_dict().items():
        assert torch.equal(v.detach().cpu(), at_ckpt[k]), k
    with pytest.raises(reflop.SessionLostError, match="after the last checkpoint"):
        (later + 1).cpu()
    loss = fn(x, y)
    reflop.step_boundary()
    assert torch.isfinite(loss.detach().cpu())


def test_recovery_is_bit_identical_to_an_uninterrupted_run(owner_interval):
    """Replaying the same steps after recover() gives exactly the parameters
    of a run that never stopped (CPU, dropout: the RNG state is restored).

    capturable=True keeps AdamW's step counter on the server, so it is in the
    checkpoint; a plain AdamW counts steps on the Guest's machine (GUEST_GUIDE)."""
    owner_interval(1)
    dev = reflop.device(local="cpu", checkpoint=True)
    sess = S.current()
    m, step, x, y = model_on(dev, capturable=True)
    for _ in range(3):
        step(x, y)
        reflop.step_boundary()
    take_checkpoint(sess)
    for _ in range(3):
        step(x, y)
        reflop.step_boundary()
    straight = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    sess.conn.kill_worker()
    reflop.recover()
    for _ in range(3):
        step(x, y)
        reflop.step_boundary()
    for k, v in m.state_dict().items():
        assert torch.equal(v.detach().cpu(), straight[k]), k


def test_recover_without_a_checkpoint(owner_interval):
    owner_interval(1)
    reflop.device(local="cpu", checkpoint=True)
    S.current().conn.kill_worker()
    with pytest.raises(reflop.ReflopError, match="cannot recover"):
        reflop.recover()


# GH#268: a recover() that fails after opening its new session names the
# old session again, so that recover() can be retried. It passed the new,
# empty session's id the second time.
def test_a_failed_recover_can_be_retried(owner_interval, monkeypatch):
    owner_interval(1)
    dev = reflop.device(local="cpu", checkpoint=True)
    sess = S.current()
    m, step, x, y = model_on(dev)
    step(x, y)
    reflop.checkpoint_tag({"step": 1})
    take_checkpoint(sess)
    old = sess.conn.session_id
    sess.conn.kill_worker()
    call = sess.conn.call
    failed = []

    def flaky(env, timeout=None):
        if env.WhichOneof("body") == "recover_session" and not failed:
            failed.append(True)
            raise reflop.ReflopRemoteError(0, "the Owner's disk is full")
        return call(env, timeout)

    monkeypatch.setattr(sess.conn, "call", flaky)
    with pytest.raises(reflop.ReflopError, match="cannot recover: the Owner's disk is full"):
        reflop.recover()
    assert sess.conn.session_id == old
    assert reflop.recover() == {"step": 1}


def _lose_in_place(w, dev):
    """A request that writes w in place (buffer donation, ADR-120) and then
    fails an index check: the server drops w's handle."""
    bad = torch.tensor([10_000]).to(dev)
    w.mul_(2)
    with pytest.raises(reflop.ReflopRemoteError, match="updating in place are lost: go back to the last checkpoint"):
        torch.index_select(w, 0, bad).cpu()
    with pytest.raises(reflop.ReflopRemoteError, match="is lost"):
        w.sum().item()


def _try_checkpoint(sess):
    """take_checkpoint, for a checkpoint that may be skipped."""
    sess.conn._last_ckpt = None  # the in-process server's interval
    ck = sess.checkpoints
    ck.start -= 10_000
    ck.last_ok = None
    ck.last_try = float("-inf")  # 0.0 is a recent try on a machine that just booted
    reflop.step_boundary()
    reflop.synchronize()
    t0 = time.time()
    while (ck.inflight is None or not ck.inflight.done()) and time.time() - t0 < 30:
        time.sleep(0.01)


# GH#214, ADR-152: tensors lost by a failed in-place request come back with
# the rest of the session, from its last checkpoint, in the same session's
# process, while the session still runs.
def test_recover_rolls_a_running_session_back_after_lost_tensors(owner_interval, capsys):
    owner_interval(1)
    dev = reflop.device(local="cpu", checkpoint=True)
    sess = S.current()
    w = torch.ones(512, 1024).to(dev)  # 2 MiB: large enough to be donated
    m, step, x, y = model_on(dev)
    step(x, y)
    counter = {"n": 1}
    reflop.checkpoint_state({"counter": SimpleNamespace(state_dict=lambda: dict(counter),
                                                        load_state_dict=counter.update)})
    reflop.checkpoint_tag({"step": 1})
    take_checkpoint(sess)
    at_ckpt = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    step(x, y)
    counter["n"] = 2
    _lose_in_place(w, dev)
    # A checkpoint now would leave w out, and recover() would land on it.
    saved = sess.checkpoints.saved
    _try_checkpoint(sess)
    assert sess.checkpoints.saved == saved
    assert "checkpoint skipped: 1 stored tensor(s) were lost" in capsys.readouterr().err
    assert reflop.recover() == {"step": 1}
    assert torch.equal(w.cpu(), torch.ones(512, 1024))
    assert counter == {"n": 1}
    for k, v in m.state_dict().items():
        assert torch.equal(v.detach().cpu(), at_ckpt[k]), k
    loss = step(x, y)
    reflop.step_boundary()
    assert torch.isfinite(loss.detach().cpu())
    take_checkpoint(sess)  # the new session checkpoints again


def test_recover_rolls_a_running_session_back(owner_interval):
    """Without a failure: back to the last checkpoint (a loss that went NaN)."""
    owner_interval(1)
    dev = reflop.device(local="cpu", checkpoint=True)
    sess = S.current()
    w = torch.ones(4).to(dev)
    reflop.checkpoint_tag({"step": 0})
    take_checkpoint(sess)
    w.mul_(float("nan"))
    assert torch.isnan(w.cpu()).all()
    assert reflop.recover() == {"step": 0}
    assert torch.equal(w.cpu(), torch.ones(4))


def test_recover_leaves_a_running_session_without_a_checkpoint_running(owner_interval):
    owner_interval(1)
    dev = reflop.device(local="cpu", checkpoint=True)
    sess = S.current()
    old = sess.conn.session_id
    w = torch.ones(512, 1024).to(dev)
    v = (torch.ones(3) * 3).to(dev)
    _lose_in_place(w, dev)
    with pytest.raises(reflop.ReflopError, match="cannot recover: the Owner holds no checkpoint of this session.*"
                                                 "keeps running"):
        reflop.recover()
    assert sess.conn.session_id == old
    assert torch.equal(v.cpu(), torch.full((3,), 3.0))
    w = torch.zeros(2).to(dev)  # create it again
    assert torch.equal((w + v[:2]).cpu(), torch.full((2,), 3.0))


def test_recover_on_an_older_server_says_it_cannot_roll_back(owner_interval, monkeypatch):
    """A reflopd without "require_checkpoint" refuses a second session on the
    connection; recover() names the reason instead of the protocol error."""
    owner_interval(1)
    reflop.device(local="cpu", checkpoint=True)
    sess = S.current()
    sess.caps.capabilities.remove("require_checkpoint")
    monkeypatch.setattr(sess.conn, "end_for_recovery", lambda: None)

    def refuse():
        raise reflop.ReflopRemoteError(2, "this connection already has a session")
    monkeypatch.setattr(sess.conn, "new_session", refuse)
    with pytest.raises(reflop.ReflopError, match="cannot recover: the session is still running.*update reflopd"):
        reflop.recover()


def test_freeing_lost_tensors_lets_checkpoints_resume(owner_interval, capsys):
    owner_interval(1)
    dev = reflop.device(local="cpu", checkpoint=True)
    sess = S.current()
    w = torch.ones(512, 1024).to(dev)
    _lose_in_place(w, dev)
    _try_checkpoint(sess)
    assert sess.checkpoints.saved == 0
    del w
    gc.collect()
    capsys.readouterr()
    sess.checkpoints.last_ok = None
    take_checkpoint(sess)


def test_save_and_load(owner_interval):
    owner_interval(0)
    dev = reflop.device(local="cpu")
    m, step, x, y = model_on(dev)
    step(x, y)
    w = m[0].weight
    obj = {"model": m.state_dict(), "extra": {"view": w[:2, :3]}}
    n = reflop.save("run1", obj)
    assert n > 0
    assert [s["name"] for s in reflop.snapshots()] == ["run1"]
    got = reflop.load("run1")
    assert set(got) == {f"model.{k}" for k in m.state_dict()} | {"extra.view"}
    assert torch.equal(got["extra.view"].cpu(), w[:2, :3].detach().cpu())
    m2 = model_on(dev)[0]
    m2.load_state_dict({k.removeprefix("model."): v for k, v in got.items() if k.startswith("model.")})
    for k, v in m.state_dict().items():
        assert torch.equal(m2.state_dict()[k].cpu(), v.detach().cpu())
    reflop.delete_snapshot("run1")
    assert reflop.snapshots() == []


def test_save_refuses_what_it_cannot_store(owner_interval):
    owner_interval(0)
    dev = reflop.device(local="cpu")
    t = torch.ones(2).to(dev)
    with pytest.raises(TypeError, match="tensors only"):
        reflop.save("x", {"t": t, "step": 3})
    with pytest.raises(TypeError, match="not on the reflop device"):
        reflop.save("x", {"t": torch.ones(2)})
    with pytest.raises(ValueError, match="cannot be used"):
        reflop.save("x", {"__reflop__/meta": t})


def test_owner_turning_checkpoints_off_does_not_break_training(owner_interval):
    owner_interval(1)
    dev = reflop.device(local="cpu", checkpoint=True)
    sess = S.current()
    m, step, x, y = model_on(dev)
    sess.conn.checkpoint_interval_s = 0  # the Owner runs `reflopd checkpoints off`
    sess.checkpoints.start -= 10_000
    step(x, y)
    reflop.step_boundary()
    reflop.synchronize()
    t0 = time.time()
    while not sess.checkpoints.disabled and time.time() - t0 < 10:
        time.sleep(0.01)
    assert sess.checkpoints.disabled
    reflop.checkpoint_tag({"step": 1})  # still fine
    step(x, y)
    reflop.step_boundary()


@pytest.mark.parametrize("replace_worker", [False, True], ids=["close", "replace"])
def test_local_teardown_joins_before_releasing_partial_registration(owner_interval, monkeypatch, replace_worker):
    registered = []
    events = []

    def register(ptr, _size, _flags):
        registered.append(ptr)
        return int(len(registered) > 1)

    def unregister(ptr):
        events.append(ptr)
        return 0

    monkeypatch.setattr(checkpoint, "RING", 4096)
    monkeypatch.setattr(torch.cuda, "device", lambda _device: nullcontext())
    monkeypatch.setattr(torch.cuda, "cudart", lambda: SimpleNamespace(cudaHostRegister=register,
                                                                   cudaHostUnregister=unregister))
    reflop.device(local="cpu")
    sess = S.current()
    conn = sess.conn
    writer = conn.worker.writer
    writer.ring = checkpoint.Ring(torch.device("cuda:0"))
    assert not writer.ring.pinned  # second registration failed; the first is still live
    writer.thread = SimpleNamespace(join=lambda: events.append("joined"))

    if replace_worker:
        conn.new_session()
    else:
        sess.close()
    assert events == ["joined", registered[0]]
    assert writer.ring is None
    writer.close()
    assert events == ["joined", registered[0]]


def test_ring_keeps_only_failed_unregistration_for_retry(monkeypatch):
    monkeypatch.setattr(checkpoint, "RING", 4096)
    monkeypatch.setattr(torch.cuda, "device", lambda _device: nullcontext())
    runtime = SimpleNamespace(cudaHostRegister=Mock(return_value=0),
                              cudaHostUnregister=Mock(side_effect=[1, 0, 0]))
    monkeypatch.setattr(torch.cuda, "cudart", lambda: runtime)
    monkeypatch.setattr(torch.cuda, "check_error", Mock(side_effect=RuntimeError("unregister failed")))
    ring = checkpoint.Ring(torch.device("cuda:0"))
    first, second = (view.data_ptr() for view in ring.views)

    try:
        with pytest.raises(RuntimeError, match="unregister failed"):
            ring.close()
        assert checkpoint._registered_buffers[first] is ring.bufs[0]
        assert second not in checkpoint._registered_buffers
    finally:
        ring.close()

    assert first not in checkpoint._registered_buffers
    assert [call.args[0] for call in runtime.cudaHostUnregister.call_args_list] == [first, second, first]


def test_snapshot_drains_cuda_stream_after_write_error(monkeypatch):
    stream = Mock()
    monkeypatch.setattr(checkpoint, "RING", 4)
    monkeypatch.setattr(torch.cuda, "Stream", lambda _device: stream)
    monkeypatch.setattr(torch.cuda, "Event", Mock)
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    write = Mock(side_effect=[None, OSError("disk full")])
    monkeypatch.setattr(checkpoint, "_write_all", write)

    writer = checkpoint.Writer(SimpleNamespace(device=torch.device("cuda:0")))
    writer.ring = checkpoint.Ring(torch.device("cpu"))
    writer.ring.pinned = True
    tensor = torch.arange(8, dtype=torch.uint8)
    with pytest.raises(OSError, match="disk full"):
        writer._write(-1, [("value", tensor)], b"header", object())
    stream.synchronize.assert_called_once_with()


@pytest.mark.parametrize("checkpointing", [False, True], ids=["snapshot", "checkpoint"])
def test_reopening_local_cuda_preserves_saved_values(owner_interval, devname, checkpointing):
    if devname != "cuda":
        pytest.skip("requires CUDA")
    owner_interval(1)
    for i in range(5):
        dev = reflop.device(local="cuda", checkpoint=checkpointing)
        sess = S.current()
        expected = torch.arange(256 * 1024, dtype=torch.float32) + i + 1
        tensor = expected.to(dev)
        if checkpointing:
            reflop.checkpoint_tag({"iteration": i})
            take_checkpoint(sess)
            tensor.zero_()
            reflop.synchronize()
            sess.conn.kill_worker()
            assert reflop.recover() == {"iteration": i}
            restored = tensor
        else:
            reflop.save("weights", {"tensor": tensor})
            restored = reflop.load("weights")["tensor"]
        assert torch.equal(restored.cpu(), expected), f"session {i}"
        reflop.close()
        del sess, tensor, restored
        gc.collect()


def test_recover_keeps_a_tensor_overwritten_from_the_cpu(owner_interval):
    """Regression (GH#61): b.copy_(cpu) moved b to a new handle and kept the
    old one in sess.storages, unfreed. recover() then found the old handle,
    saw it was not b's, and marked b lost."""
    owner_interval(1)
    dev = reflop.device(local="cpu", checkpoint=True)
    sess = S.current()
    b = torch.zeros(4).to(dev)
    reflop.synchronize()
    b.copy_(torch.full((4,), 7.0))
    reflop.synchronize()
    take_checkpoint(sess)
    sess.conn.kill_worker()
    reflop.recover()
    assert b.cpu().tolist() == [7.0] * 4


def test_recover_keeps_a_strided_tensors_layout(owner_interval):
    """Regression: a checkpoint is saved and restored contiguous, so a
    tensor with other strides read the wrong elements after recover()."""
    owner_interval(1)
    dev = reflop.device(local="cpu", checkpoint=True)
    sess = S.current()
    a = torch.arange(24.0).reshape(6, 4)
    b = torch.empty_strided((4, 6), (1, 4), device=dev).copy_(a.t())
    reflop.synchronize()
    take_checkpoint(sess)
    sess.conn.kill_worker()
    reflop.recover()
    assert b.stride() == (1, 4)
    assert torch.equal(b.as_strided((4,), (1,)).cpu(), a[0])
    assert torch.equal(b.t().view(-1).cpu(), a.reshape(-1))


def _caps(interval, disk):
    from reflop._pb import capabilities_pb2 as kpb

    c = kpb.ServerCapabilities(checkpoint_interval_s=interval, checkpoint_disk_interval_s=disk)
    c.capabilities.append("checkpoints")
    return c


def test_guest_is_told_where_checkpoints_go(capsys):
    """ADR-061: with RAM checkpoints the Guest's interval is the RAM one, and
    the message says when they reach the disk; an older server says neither."""
    from reflop import checkpoints as C

    sess = SimpleNamespace(caps=_caps(60, 600), checkpoints=None)
    C.enable(sess)
    err = capsys.readouterr().err
    assert sess.checkpoints.interval == 60
    assert "one every 1 min, kept in the Owner's RAM, on the Owner's disk every 10 min" in err
    assert "your work waits while the state is copied" in err
    old = SimpleNamespace(caps=_caps(600, 0), checkpoints=None)
    C.enable(old)
    err = capsys.readouterr().err
    assert "one every 10 min, on the Owner's disk)" in err and "the checkpoint is skipped" in err


def _fut(saved=None, exc=None):
    f = Mock()
    f.exception.return_value = exc
    f.result.return_value = SimpleNamespace(checkpoint_saved=saved)
    return f


def test_pause_and_skip_warnings_once(capsys):
    from reflop import checkpoints as C
    from reflop._pb import compute_pb2 as cpb

    ck = C.AutoCheckpoint(SimpleNamespace(caps=_caps(60, 600)), 60)
    for _ in range(3):
        ck._done(_fut(cpb.CheckpointSaved(generation=1, paused_ms=1200, in_ram=True)))
    for free in (2717, 2721, 2690):
        ck._done(_fut(cpb.CheckpointSaved(skipped=True, reason=f"the GPU has {free} MiB free; a background copy")))
    err = capsys.readouterr().err
    assert err.count("your state fills the GPU") == 1 and "(1.2 s; once every 10 min)" in err
    assert err.count("checkpoint skipped") == 1
    assert ck.saved == 3


# ---------------------------------------------------------------- Guest-side state (ADR-074)


def _train(step, x, y, n):
    for _ in range(n):
        step(x, y)
        reflop.step_boundary()


def test_plain_adamw_recovers_bit_identical_with_checkpoint_state(owner_interval):
    """Regression (GH#2, idea 4): a plain AdamW counts its steps on the
    Guest's machine. recover() rewound its moments on the server but not the
    step count, so the bias correction no longer matched them and training
    went on with slightly different numbers, silently. With the optimizer
    given to reflop.checkpoint_state() the run matches one that never stopped."""
    owner_interval(1)
    dev = reflop.device(local="cpu", checkpoint=True)
    sess = S.current()
    m, step, x, y = model_on(dev, capturable=False)
    opt = step.opt
    reflop.checkpoint_state({"model": m, "optimizer": opt})
    _train(step, x, y, 3)
    take_checkpoint(sess)
    _train(step, x, y, 3)
    straight = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    assert int(opt.state[next(m.parameters())]["step"]) == 6
    sess.conn.kill_worker()
    reflop.recover()
    assert int(opt.state[next(m.parameters())]["step"]) == 3
    _train(step, x, y, 3)
    for k, v in m.state_dict().items():
        assert torch.equal(v.detach().cpu(), straight[k]), k


class Loader:
    """A data loader that can report and restore its position."""

    def __init__(self):
        self.pos = 0
        self.seen = []

    def next(self):
        self.pos += 1
        return self.pos

    def state_dict(self):
        return {"pos": self.pos, "seen": self.seen}

    def load_state_dict(self, sd):
        self.pos, self.seen = sd["pos"], sd["seen"]


def test_guest_objects_and_rngs_rewind_to_the_recovered_checkpoint(owner_interval):
    import numpy as np

    owner_interval(1)
    dev = reflop.device(local="cpu", checkpoint=True)
    sess = S.current()
    loader = Loader()
    local = nn.Linear(2, 2)  # a module kept on this machine
    bn = nn.BatchNorm1d(3).to(dev)  # on the server: restored by the checkpoint, not copied
    reflop.checkpoint_state({"loader": loader, "local": local, "bn": bn})
    bn(torch.randn(4, 3).to(dev))
    w = (torch.ones(3) * 2).to(dev)
    loader.next()
    loader.seen.append("a")
    take_checkpoint(sess)
    at_cut = (torch.rand(4), random.random(), np.random.rand(), local.weight.detach().clone(),
              {k: v.cpu() for k, v in bn.state_dict().items()})
    assert all(_is_remote(v) for v in sess.checkpoints.cuts[1].objects["bn"][1].values())
    loader.next()
    loader.seen.append("b")
    torch.rand(10), random.random(), np.random.rand()
    with torch.no_grad():
        local.weight.add_(1)
    w.mul_(3)
    bn(torch.randn(4, 3).to(dev))
    for _ in range(2):  # the same checkpoint can be recovered twice: its copy is not used up
        sess.conn.kill_worker()
        reflop.recover()
        assert loader.pos == 1 and loader.seen == ["a"]
        assert torch.equal(local.weight, at_cut[3])
        assert torch.equal(torch.rand(4), at_cut[0]) and random.random() == at_cut[1] and np.random.rand() == at_cut[2]
        assert w.cpu().tolist() == [2.0] * 3
        assert all(torch.equal(v.cpu(), at_cut[4][k]) for k, v in bn.state_dict().items())
        loader.next()
        loader.seen.append("c")


def _guide_replay_stream():
    """The Guest guide's ReplayStream, as printed there."""
    guide = (Path(__file__).parents[2] / "docs" / "GUEST_GUIDE.md").read_text(encoding="utf-8")
    code = guide[:guide.index("\nloader = ReplayStream(")]
    ns = {}
    exec(code[code.rindex("```python\n") + len("```python\n"):], ns)  # noqa: S102 - our own document
    return ns["ReplayStream"]


def test_the_guides_replay_stream_redoes_a_stream_read_once(owner_interval):
    owner_interval(600)
    replay_stream = _guide_replay_stream()

    def run(crashes):
        reads = []

        def stream():  # each batch exists once
            g = torch.Generator().manual_seed(7)
            while True:
                reads.append(1)
                yield torch.randn(32, 8, generator=g), torch.randint(0, 3, (32,), generator=g)

        dev = reflop.device(local="cpu", checkpoint=True)
        reflop.seed(3)
        sess = S.current()
        m, train, _, _ = model_on(dev)
        loader = replay_stream(stream())
        reflop.checkpoint_state({"model": m, "optimizer": train.opt, "loader": loader})
        step = done = 0
        while step < 10:
            if step == 4 and not sess.checkpoints.saved:
                take_checkpoint(sess)
            if crashes and step == crashes[0]:
                crashes.pop(0)
                sess.conn.kill_worker()
            try:
                x, y = next(loader)
                train(x.to(dev), y.to(dev))
                step += 1
                reflop.checkpoint_tag({"step": step})  # before the boundary: it can take a checkpoint
                reflop.step_boundary()
                reflop.synchronize()
                done += 1
            except reflop.SessionLostError:
                step = reflop.recover()["step"]
        out = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        reflop.close()
        return out, len(reads), done

    straight, reads, done = run([])
    assert reads == done == 10
    # The second crash comes while the kept batches are being replayed.
    recovered, reads, done = run([8, 6])
    assert reads == 10 and done == 16  # steps 5 to 8 and then 5 and 6 ran again
    for k, v in straight.items():
        assert torch.equal(recovered[k], v), k


def test_the_guides_replay_stream_keeps_what_a_recovery_can_need(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])

    def stream():
        for i in range(200):
            if i == 105:
                now[0] += 1000  # the source is quiet for long
            yield i

    loader = _guide_replay_stream()(stream(), keep_s=10)
    cuts = []  # (time, state): one checkpoint every 3 batches, one batch per second

    def read(n):
        for _ in range(n):
            if loader.pos % 3 == 0:
                cuts.append((now[0], loader.state_dict()))
            assert next(loader) == loader.pos - 1
            now[0] += 1

    read(100)
    assert len(loader.log) < 20  # old batches go
    with pytest.raises(RuntimeError, match="no longer kept"):
        loader.load_state_dict(cuts[0][1])
    with pytest.raises(RuntimeError, match="no longer kept"):
        loader.load_state_dict({"pos": 1000})  # another process's position
    # The newest checkpoint before the quiet time still works after it, and twice.
    last = {"pos": 102}
    read(7)
    for _ in range(2):
        loader.load_state_dict(last)
        read(5)
    # So does every checkpoint of the last keep_s and the newest one before them.
    read(40)
    recent = [state for at, state in cuts if now[0] - at <= 10]
    older = [state for at, state in cuts if now[0] - at > 10][-1]
    for state in (*reversed(recent), older):
        loader.load_state_dict(state)
        assert next(loader) == state["pos"]


def test_rng_rewind_can_be_turned_off(owner_interval):
    """Python's random and numpy: the in-process worker shares this
    process's torch RNG and restores it itself, which a real worker does not."""
    import numpy as np

    owner_interval(1)
    reflop.device(local="cpu", checkpoint=True)
    sess = S.current()
    reflop.checkpoint_state(rng=False)
    take_checkpoint(sess)
    random.seed(5)
    np.random.seed(5)
    expect = (random.random(), np.random.rand())
    random.seed(5)
    np.random.seed(5)
    sess.conn.kill_worker()
    reflop.recover()
    assert (random.random(), np.random.rand()) == expect


def test_torch_rng_rewind_without_a_server():
    """The torch CPU RNG on its own (the in-process worker restores the same
    generator, so the tests through it cannot tell)."""
    from reflop import checkpoints as C

    ck = C.AutoCheckpoint(SimpleNamespace(caps=_caps(60, 600)), 60)
    ck._keep(1, ck.take_cut(), time.monotonic())
    expect = torch.rand(5)
    torch.rand(7)
    ck.rewind(1)
    assert torch.equal(torch.rand(5), expect)
    ck.rng = False
    assert ck.take_cut() is None  # nothing to keep


def test_no_copy_for_the_recovered_checkpoint_fails_closed(owner_interval, capsys):
    """The server can come back at an older checkpoint than the newest one
    (a RAM checkpoint dropped, ADR-061). Without a matching copy recover()
    must not go on with Guest state from another checkpoint."""
    owner_interval(1)
    reflop.device(local="cpu", checkpoint=True)
    sess = S.current()
    loader = Loader()
    reflop.checkpoint_state({"loader": loader})
    take_checkpoint(sess)
    sess.checkpoints.cuts.clear()
    loader.next()
    sess.conn.kill_worker()
    with pytest.raises(reflop.ReflopError, match=r"back to checkpoint 1, .*\(loader\).*server-side state is recovered"):
        reflop.recover()
    assert loader.pos == 1
    # Only the RNGs to rewind: a warning, not an error.
    reflop.checkpoint_state({})
    take_checkpoint(sess)
    sess.checkpoints.cuts.clear()
    sess.conn.kill_worker()
    reflop.recover()
    assert "the CPU RNGs were not rewound" in capsys.readouterr().err


def test_checkpoint_state_checks_its_arguments(owner_interval):
    owner_interval(0)
    reflop.device(local="cpu")
    with pytest.raises(reflop.ReflopError, match="checkpoints are off"):
        reflop.checkpoint_state({"loader": Loader()})
    reflop.close()
    owner_interval(1)
    reflop.device(local="cpu", checkpoint=True)
    with pytest.raises(TypeError, match="StatefulDataLoader"):
        reflop.checkpoint_state({"loader": torch.utils.data.DataLoader([1, 2])})
    with pytest.raises(TypeError, match="not a string"):
        reflop.checkpoint_state({1: Loader()})
    with pytest.raises(TypeError, match="dict of name"):
        reflop.checkpoint_state([Loader()])
    with pytest.raises(TypeError, match="True or False"):
        reflop.checkpoint_state(rng=1)


def test_copies_follow_the_checkpoints_they_belong_to():
    """Unit: a skipped checkpoint drops its copy, a saved one keeps it under
    the server's generation, a lost worker keeps the in-flight copy (the
    server may have saved it), and copies older than a disk interval go,
    but for the newest of them."""
    from reflop import checkpoints as C
    from reflop._pb import compute_pb2 as cpb

    ck = C.AutoCheckpoint(SimpleNamespace(caps=_caps(60, 600)), 60)
    assert ck._window() == 720
    cut = C.Cut()
    ck.pending = (1, cut)
    ck._done(_fut(cpb.CheckpointSaved(skipped=True, reason="no room")))
    assert ck.pending is None and not ck.cuts
    ck.pending = (1, cut)
    ck._done(_fut(cpb.CheckpointSaved(generation=1)))
    assert ck.cuts == {1: cut} and ck.pending is None
    lost = C.Cut()
    ck.pending = (2, lost)
    ck._done(_fut(exc=reflop.SessionLostError(cpb.ERROR_SESSION_LOST, "gone")))
    assert ck.pending == (2, lost)
    ck.rewind(2)
    assert ck.cuts[2] is lost and ck.pending is None
    # After a recovery to generation 1 the server numbers the next
    # checkpoint 2 again: the old copy under 2 must not be loaded later.
    ck.rewind(1)
    assert list(ck.cuts) == [1]
    ck.cuts.clear()
    now = time.monotonic()
    for g, age in ((3, 2000), (4, 1000), (5, 700), (6, 10)):
        ck.cuts[g] = C.Cut(at=now - age)
    ck._keep(7, C.Cut(), now)
    assert sorted(ck.cuts) == [4, 5, 6, 7]
    old = C.AutoCheckpoint(SimpleNamespace(caps=_caps(600, 0)), 600)  # every checkpoint on disk
    for g in (1, 2, 3):
        old._keep(g, C.Cut(), time.monotonic())
    assert sorted(old.cuts) == [2, 3]


def test_a_failed_reapply_still_records_the_recovered_owner(owner_interval, monkeypatch):
    """The server moves the checkpoint to the new session before reapply
    runs. If reapply fails (a lost session while green contexts are made
    again, ADR-170), the resume store must still name the new session and
    the Guest's objects must still be rewound, and the error is raised."""
    from reflop import _session_state

    owner_interval(1)
    dev = reflop.device(local="cpu", checkpoint=True)
    sess = S.current()
    m, step, x, y = model_on(dev)
    step(x, y)
    take_checkpoint(sess)
    store = Mock()
    sess.checkpoints.store = store
    rewound = []
    monkeypatch.setattr(sess.checkpoints, "rewind", lambda gen: rewound.append(gen))

    def fail(s):
        raise RuntimeError("reapply failed")

    monkeypatch.setattr(_session_state, "reapply", fail)
    sess.conn.kill_worker()
    with pytest.raises(RuntimeError, match="reapply failed"):
        reflop.recover()
    store.set_session.assert_called_once_with(sess.conn.session_id)
    assert len(rewound) == 1
    sess.checkpoints.store = None


def test_recover_restores_explicit_generators(owner_interval):
    """A checkpoint keeps the session generators' states (ADR-171): after
    reflop.recover() they draw what they drew after the checkpoint. One
    made after the checkpoint starts again from its seed."""
    owner_interval(1)
    dev = reflop.device(local="cpu", checkpoint=True)
    sess = S.current()
    g = torch.Generator(device=dev).manual_seed(3)
    torch.rand(4, device=dev, generator=g).cpu()
    take_checkpoint(sess)
    after = torch.rand(4, device=dev, generator=g).cpu()
    late = torch.Generator(device=dev).manual_seed(8)
    late_first = torch.rand(4, device=dev, generator=late).cpu()
    torch.rand(4, device=dev, generator=late).cpu()
    sess.conn.kill_worker()
    with pytest.raises(reflop.SessionLostError):
        torch.rand(2, device=dev, generator=g).cpu()
    reflop.recover()
    assert torch.equal(torch.rand(4, device=dev, generator=g).cpu(), after)
    assert torch.equal(torch.rand(4, device=dev, generator=late).cpu(), late_first)
    assert set(sess.conn.worker.generators.t) == {g._id, late._id}


def test_recover_takes_each_generators_seed_from_the_restored_state(owner_interval):
    """A generator reseeded after the checkpoint is restored with the
    checkpoint's seed: the seed a later recovery would remake a clone from
    is that one, not the Guest's newer one (W8a review)."""
    owner_interval(1)
    dev = reflop.device(local="cpu", checkpoint=True)
    sess = S.current()
    g = torch.Generator(device=dev).manual_seed(1)
    torch.rand(2, device=dev, generator=g).cpu()
    take_checkpoint(sess)
    g.manual_seed(9)
    torch.rand(2, device=dev, generator=g).cpu()
    sess.conn.kill_worker()
    with pytest.raises(reflop.SessionLostError):
        torch.rand(2, device=dev, generator=g).cpu()
    reflop.recover()
    assert g._box == [1] and g.initial_seed() == 1
    assert g.clone_state()._box == [1]
