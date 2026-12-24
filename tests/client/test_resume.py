# SPDX-License-Identifier: Apache-2.0
"""reflop.resume: continuing a run in a new Guest process (ADR-075, GH#2
idea 5), through the in-process worker.

A "process" here is a session and the objects built for it. A crash is
simulated by detaching the session (as reflopd sees a Guest that went away)
and forgetting it without closing; the "new process" opens a new session in
the same Python process, with newly built objects."""

import json
import os
import random
import shutil
import time
from collections import OrderedDict

import numpy as np
import pytest
import reflop
import torch
import torch.nn as nn
import torch.nn.functional as F
from reflop import connection as C
from reflop import resuming as R
from reflop import session as S


@pytest.fixture
def owner(tmp_path, monkeypatch):
    # Only take_checkpoint() makes one: at 1 s, a slow machine took its own in between.
    monkeypatch.setenv("REFLOP_LOCAL_CHECKPOINT_S", "3600")
    monkeypatch.setenv("REFLOP_LOCAL_STATE_DIR", str(tmp_path / "owner"))
    os.makedirs(tmp_path / "owner")
    monkeypatch.setattr(R, "_crashed", False)
    yield tmp_path
    reflop.close()
    for conn in list(C._LOCAL_LIVE.values()):
        conn.close(keep_checkpoint=True)


class Loader:
    def __init__(self):
        self.pos = 0

    def state_dict(self):
        return {"pos": self.pos}

    def load_state_dict(self, sd):
        self.pos = sd["pos"]


def build(dev, seed):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Dropout(0.1), nn.Linear(16, 3)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)  # plain: counts its steps on this machine
    return m, opt, Loader()


X, Y = torch.randn(32, 8, generator=torch.Generator().manual_seed(1)), torch.randint(0, 3, (32,))


def train(dev, m, opt, loader, n):
    x, y = X.to(dev), Y.to(dev)
    for _ in range(n):
        opt.zero_grad(set_to_none=False)
        F.cross_entropy(m(x), y).backward()
        opt.step()
        loader.pos += 1
        reflop.checkpoint_tag({"step": loader.pos})
        reflop.step_boundary()


def take_checkpoint():
    sess = S.current()
    sess.conn._last_ckpt = None  # the in-process server's interval
    ck = sess.checkpoints
    n = ck.saved
    ck.start -= 10_000
    ck.last_ok, ck.last_try = None, float("-inf")
    reflop.step_boundary()
    reflop.synchronize()
    t0 = time.time()
    while ck.saved == n and time.time() - t0 < 30:
        time.sleep(0.01)
    assert ck.saved == n + 1
    ck.store.flush()


def crash(index=0):
    """The process dies: its session waits on the server, unclosed."""
    sess = S.by_index(index)
    sess.checkpoints.store.flush()
    sess.conn.detach()
    with S._glock:
        S._sessions.pop(index)
        if sess in S._default:
            S._default.remove(sess)
    return sess


def params(m):
    return {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}


def test_a_new_process_continues_bit_identical(owner):
    run = owner / "run"
    dev = reflop.device(local="cpu", checkpoint=True)
    m, opt, loader = build(dev, 0)
    assert reflop.resume(run, {"model": m, "optimizer": opt, "loader": loader}) is None
    train(dev, m, opt, loader, 3)
    take_checkpoint()
    assert sorted(os.listdir(run)) == ["cut-1.safetensors", "reflop-resume.json"]
    train(dev, m, opt, loader, 3)
    straight = params(m)
    crash()

    dev = reflop.device(local="cpu", checkpoint=True)
    m2, opt2, loader2 = build(dev, 99)  # other values: they must come from the checkpoint
    assert reflop.resume(run, {"model": m2, "optimizer": opt2, "loader": loader2}) == {"step": 3}
    assert loader2.pos == 3
    assert int(opt2.state[next(m2.parameters())]["step"]) == 3
    train(dev, m2, opt2, loader2, 3)
    for k, v in params(m2).items():
        assert torch.equal(v, straight[k]), k
    # The new session owns the checkpoint now: the manifest says so.
    man = json.loads((run / "reflop-resume.json").read_text())
    assert man["session"] == S.current().conn.session_id.hex()


def test_tensors_made_before_resume_are_lost(owner):
    run = owner / "run"
    dev = reflop.device(local="cpu", checkpoint=True)
    m, opt, loader = build(dev, 0)
    reflop.resume(run, {"model": m, "optimizer": opt, "loader": loader})
    train(dev, m, opt, loader, 1)
    take_checkpoint()
    crash()
    dev = reflop.device(local="cpu", checkpoint=True)
    early = torch.ones(3).to(dev)
    reflop.synchronize()
    m2, opt2, loader2 = build(dev, 5)
    reflop.resume(run, {"model": m2, "optimizer": opt2, "loader": loader2})
    with pytest.raises(reflop.SessionLostError, match="before reflop.resume"):
        early.cpu()
    assert torch.isfinite(m2[0].weight.cpu()).all()


def test_an_attached_session_is_not_taken_over(owner):
    run = owner / "run"
    dev = reflop.device(local="cpu", checkpoint=True)
    m, opt, loader = build(dev, 0)
    reflop.resume(run, {"model": m, "optimizer": opt, "loader": loader})
    take_checkpoint()
    first = S.by_index(0)
    with S._glock:  # still connected: the other process is alive
        S._sessions.pop(0)
        S._default.remove(first)
    dev = reflop.device(local="cpu", checkpoint=True)
    m2, opt2, loader2 = build(dev, 5)
    with pytest.raises(reflop.ReflopError, match="still connected"):
        reflop.resume(run, {"model": m2, "optimizer": opt2, "loader": loader2})
    first.conn.close()


@pytest.mark.parametrize("crashed", [False, True])
def test_exit_keeps_the_checkpoint_only_after_an_error(owner, crashed, monkeypatch):
    run = owner / "run"
    dev = reflop.device(local="cpu", checkpoint=True)
    m, opt, loader = build(dev, 0)
    reflop.resume(run, {"model": m, "optimizer": opt, "loader": loader})
    train(dev, m, opt, loader, 2)
    take_checkpoint()
    sid = S.current().conn.session_id
    ckpt = owner / "owner" / ".checkpoints" / f"{sid.hex()}.safetensors"
    assert ckpt.exists()
    monkeypatch.setattr(R, "_crashed", crashed)
    S._close_at_exit()
    assert ckpt.exists() == crashed
    assert run.exists() == crashed
    if crashed:  # the next run continues from it
        dev = reflop.device(local="cpu", checkpoint=True)
        m2, opt2, loader2 = build(dev, 7)
        assert reflop.resume(run, {"model": m2, "optimizer": opt2, "loader": loader2}) == {"step": 2}
        assert loader2.pos == 2


def test_recover_in_process_then_resume(owner):
    """reflop.recover() moves the checkpoint to the new session; the files follow."""
    run = owner / "run"
    dev = reflop.device(local="cpu", checkpoint=True)
    m, opt, loader = build(dev, 0)
    reflop.resume(run, {"model": m, "optimizer": opt, "loader": loader})
    train(dev, m, opt, loader, 2)
    take_checkpoint()
    S.current().conn.kill_worker()
    assert reflop.recover() == {"step": 2}
    S.current().checkpoints.store.flush()
    man = json.loads((run / "reflop-resume.json").read_text())
    assert man["session"] == S.current().conn.session_id.hex()
    train(dev, m, opt, loader, 1)
    take_checkpoint()
    straight = params(m)
    crash()
    dev = reflop.device(local="cpu", checkpoint=True)
    m2, opt2, loader2 = build(dev, 3)
    assert reflop.resume(run, {"model": m2, "optimizer": opt2, "loader": loader2}) == {"step": 3}
    for k, v in params(m2).items():
        assert torch.equal(v, straight[k]), k


def test_resume_fails_closed_and_can_be_retried(owner):
    """A resume that cannot be exact raises. One that fails after the server
    handed over the checkpoint keeps it, so the Guest can fix and run again."""
    run = owner / "run"
    dev = reflop.device(local="cpu", checkpoint=True)
    m, opt, loader = build(dev, 0)
    reflop.resume(run, {"model": m, "optimizer": opt, "loader": loader})
    train(dev, m, opt, loader, 2)
    take_checkpoint()
    straight = params(m)
    crash()
    dev = reflop.device(local="cpu", checkpoint=True)
    m2, opt2, loader2 = build(dev, 5)
    with pytest.raises(reflop.ReflopError, match="same names"):  # checked before anything is taken over
        reflop.resume(run, {"model": m2, "optimizer": opt2})
    S.current().close()
    # The copy for the checkpoint the server came back to is missing.
    dev = reflop.device(local="cpu", checkpoint=True)
    m3, opt3, loader3 = build(dev, 5)
    os.rename(run / "cut-1.safetensors", owner / "aside")
    with pytest.raises(reflop.ReflopError, match="no copy of the Guest-side state"):
        reflop.resume(run, {"model": m3, "optimizer": opt3, "loader": loader3})
    S._close_at_exit()  # the program ends with that error
    os.rename(owner / "aside", run / "cut-1.safetensors")
    dev = reflop.device(local="cpu", checkpoint=True)
    m4, opt4, loader4 = build(dev, 5)
    assert reflop.resume(run, {"model": m4, "optimizer": opt4, "loader": loader4}) == {"step": 2}
    for k, v in params(m4).items():
        assert torch.equal(v, straight[k]), k


def _crashed_run(owner):
    run = owner / "run"
    dev = reflop.device(local="cpu", checkpoint=True)
    m, opt, loader = build(dev, 0)
    reflop.resume(run, {"model": m, "optimizer": opt, "loader": loader})
    train(dev, m, opt, loader, 1)
    take_checkpoint()
    crash()
    return run


def _resume(run):
    m, opt, loader = build(reflop.device(local="cpu", checkpoint=True), 5)
    return reflop.resume(run, {"model": m, "optimizer": opt, "loader": loader})


def test_later_copies_go_only_once_the_servers_checkpoint_is_found(owner):
    """The server names the checkpoint it is back at. A number without a copy
    here must not delete the copies that are (ADR-193)."""
    run = _crashed_run(owner)
    (run / "cut-7.safetensors").write_bytes(b"later")
    os.rename(run / "cut-1.safetensors", owner / "aside")
    with pytest.raises(reflop.ReflopError, match="no copy of the Guest-side state"):
        _resume(run)
    assert (run / "cut-7.safetensors").exists()
    S._close_at_exit()
    os.rename(owner / "aside", run / "cut-1.safetensors")
    assert _resume(run) == {"step": 1}
    assert not (run / "cut-7.safetensors").exists()


@pytest.mark.parametrize("bad", ["deep", "overflow"])
def test_a_copy_nothing_can_hold_is_refused(owner, bad):
    from safetensors.torch import save_file

    run = _crashed_run(owner)
    cut = run / "cut-1.safetensors"
    meta, tensors = R.read_cut(str(cut))
    v = {"ns": "i1", "v": 10**30}
    if bad == "deep":
        v = {"v": 1}
        for _ in range(1500):
            v = {"l": [v]}
    meta["objects"]["loader"] = v
    save_file(tensors, cut, metadata={R._META_KEY: _dumps_deep(meta)})
    # Python before 3.12 stops at the nesting while it reads the JSON.
    with pytest.raises(reflop.ReflopError, match="not a valid resume file|cannot read it"):
        _resume(run)


def _dumps_deep(meta):
    import sys

    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(20_000)
    try:
        return json.dumps(meta)
    finally:
        sys.setrecursionlimit(limit)


# GH#270: a resume that fails after the takeover leaves no object on the
# closed session's handles, and a damaged copy raises ReflopError. Starting
# again in the same process then trained on dead handles (UNKNOWN_HANDLE).
def test_a_failed_resume_leaves_no_dead_handles(owner):
    run = owner / "run"
    dev = reflop.device(local="cpu", checkpoint=True)
    m, opt, loader = build(dev, 0)
    reflop.resume(run, {"model": m, "optimizer": opt, "loader": loader})
    train(dev, m, opt, loader, 1)
    take_checkpoint()
    crash()
    dev = reflop.device(local="cpu", checkpoint=True)
    m2, opt2, loader2 = build(dev, 5)
    (run / "cut-1.safetensors").write_bytes(b"\0" * 4)
    with pytest.raises(reflop.ReflopError, match="cannot read it"):
        reflop.resume(run, {"model": m2, "optimizer": opt2, "loader": loader2})
    shutil.rmtree(run)  # as the docs say: delete the directory to start again
    reflop.resume(run, {"model": m2, "optimizer": opt2, "loader": loader2})
    with pytest.raises(reflop.SessionLostError, match="before reflop.resume"):
        train(dev, m2, opt2, loader2, 1)
        reflop.synchronize()


def test_a_run_of_another_server_is_refused(owner):
    run = owner / "run"
    run.mkdir()
    (run / "reflop-resume.json").write_text(json.dumps({
        "version": 1, "session": "00" * 16, "server": {"fingerprint": "ab" * 32, "identity": "x", "kind": "cpu"}}))
    dev = reflop.device(local="cpu", checkpoint=True)
    m, opt, loader = build(dev, 0)
    with pytest.raises(reflop.ReflopError, match="another server"):
        reflop.resume(run, {"model": m, "optimizer": opt, "loader": loader})


def test_unstorable_state_is_refused_up_front(owner):
    class Odd:
        def state_dict(self):
            return {"when": object()}

        def load_state_dict(self, sd):
            pass

    reflop.device(local="cpu", checkpoint=True)
    with pytest.raises(TypeError, match=r"cannot store odd\['when'\]: a builtins.object"):
        reflop.resume(owner / "run", {"odd": Odd()})
    assert not (owner / "run").exists()


def test_old_servers_are_told(owner, monkeypatch):
    reflop.device(local="cpu", checkpoint=True)
    caps = S.current().caps
    caps.capabilities.remove("keep_checkpoint")
    with pytest.raises(reflop.ReflopError, match="needs reflopd 0.5.0 or newer"):
        reflop.resume(owner / "run", {"loader": Loader()})


@pytest.mark.parametrize("old_safetensors", [False, True])
def test_encoding_round_trip(tmp_path, monkeypatch, old_safetensors):
    """Every storable type comes back as itself, with nothing pickled. safetensors before 0.6.2 stores no unsigned
    or complex tensor, and NumPy's random state has one: no resume file could be written with it (GH#368)."""
    from reflop.checkpoints import Cut

    if old_safetensors:
        monkeypatch.setattr(R, "_writable", lambda dtype: str(dtype) not in R._NEWER_DTYPES)

    state = {
        "od": OrderedDict([("a", 1), (2, 2.5)]), "list": [None, True, "s", b"\x00\xff"],
        "tuple": (1, (2, 3)), "t": torch.arange(6, dtype=torch.int16).reshape(2, 3),
        "g": torch.ones(2, requires_grad=True), "np": np.arange(4, dtype=np.float32), "nps": np.int64(7),
        "big": 2 ** 70, "rng": random.getstate(), "nprng": np.random.get_state(),
        "c": torch.tensor([[1 + 2j], [3 - 4j]]).conj().requires_grad_(), "u64": np.uint64([[2 ** 64 - 1, 0]]),
        "none": np.zeros((0, 3), np.uint16), "dot": np.array(5, np.uint32),
    }
    cut = Cut({"x": (None, state)}, None)
    meta, tensors = R.encode_cut(cut)
    assert old_safetensors <= all(str(t.dtype) not in R._NEWER_DTYPES for t in tensors.values())
    from safetensors.torch import save_file

    p = tmp_path / "c.safetensors"
    save_file(tensors, str(p), metadata={"reflop": json.dumps(dict(meta, version=1, generation=1))})
    meta2, tensors2 = R.read_cut(str(p))
    back = R._Decoder(tensors2, None).dec(meta2["objects"]["x"], None, "x")
    assert type(back["od"]) is OrderedDict and list(back["od"].items()) == [("a", 1), (2, 2.5)]
    assert back["list"] == [None, True, "s", b"\x00\xff"] and back["tuple"] == (1, (2, 3))
    assert torch.equal(back["t"], state["t"]) and back["t"].dtype == torch.int16
    assert back["g"].requires_grad
    assert np.array_equal(back["np"], state["np"]) and back["np"].dtype == np.float32
    assert back["nps"] == 7 and isinstance(back["nps"], np.int64) and back["big"] == 2 ** 70
    assert torch.equal(back["c"], state["c"]) and back["c"].dtype == torch.complex64 and back["c"].requires_grad
    for k in ("u64", "none", "dot"):
        assert np.array_equal(back[k], state[k]) and (back[k].dtype, back[k].shape) == (state[k].dtype, state[k].shape)
    assert np.array_equal(back["nprng"][1], state["nprng"][1]) and back["nprng"][1].dtype == np.uint32
    random.setstate(back["rng"])
    np.random.set_state(back["nprng"])


@pytest.mark.parametrize("change", [
    {"dt": "torch.float32"}, {"dt": None}, {"s": [3]}, {"s": [-2]}, {"s": "2"}, {"s": [True, 2]}, {"bytes": None},
    {"bytes": {"N": "gone"}}, {"bytes": {"N": "f"}}, {"bytes": {}},
])
def test_a_wrong_bytes_entry_is_refused(change):
    tensors = {"t0": torch.arange(8, dtype=torch.uint8), "f": torch.zeros(8)}
    entry = {"bytes": {"N": "t0"}, "dt": "torch.uint32", "s": [2]}
    assert R._Decoder(dict(tensors), None).dec(entry, None, "x").tolist() == [0x03020100, 0x07060504]
    with pytest.raises(reflop.ReflopError, match="resume file"):
        R._Decoder(dict(tensors), None).dec({**entry, **change}, None, "x")


def test_an_older_reflop_leaves_the_checkpoint_of_a_bytes_entry(owner, monkeypatch):
    # It cannot read the entry, so it has to stop at the manifest, before it takes the checkpoint over.
    run = owner / "run"
    monkeypatch.setattr(R, "_writable", lambda dtype: str(dtype) not in R._NEWER_DTYPES)
    dev = reflop.device(local="cpu", checkpoint=True)
    m, opt, loader = build(dev, 0)
    reflop.resume(run, {"model": m, "optimizer": opt, "loader": loader})
    train(dev, m, opt, loader, 2)
    take_checkpoint()
    crash()
    before = (run / R.MANIFEST).read_bytes()
    assert json.loads(before)["version"] == R.BYTES_VERSION

    dev = reflop.device(local="cpu", checkpoint=True)
    m, opt, loader = build(dev, 9)
    with monkeypatch.context() as old:
        old.setattr(R, "BYTES_VERSION", R.VERSION)        # what an older reflop knows
        with pytest.raises(reflop.ReflopError, match="another version"):
            reflop.resume(run, {"model": m, "optimizer": opt, "loader": loader})
    assert (run / R.MANIFEST).read_bytes() == before
    monkeypatch.setattr(R, "_writable", lambda dtype: True)
    assert reflop.resume(run, {"model": m, "optimizer": opt, "loader": loader}) == {"step": 2}
    # The cut is still there, so the mark stays with a newer safetensors.
    assert json.loads((run / R.MANIFEST).read_text())["version"] == R.BYTES_VERSION


def test_the_server_is_recorded_as_json(owner, monkeypatch):
    """Regression: reflopd's identity id is bytes; the manifest could not be
    written, and the next run started over without a word."""
    from types import SimpleNamespace

    from reflop._pb import graph_pb2 as gpb

    sess = SimpleNamespace(conn=SimpleNamespace(fp=b"\x18\xe3", auth=SimpleNamespace(identity_id=b"\x01\x02")),
                           gdevice=gpb.Device(kind=gpb.DEVICE_CUDA))
    server = R._server_of(sess)
    assert server == {"fingerprint": "18e3", "identity": "0102", "kind": "cuda"}
    R.write_manifest(str(owner), server, b"\xaa" * 16, ["b", "a"])
    m = json.loads((owner / R.MANIFEST).read_text())
    assert m["server"] == server and m["objects"] == ["a", "b"]
    monkeypatch.setattr(R, "_writable", lambda dtype: True)
    (owner / R.MANIFEST).unlink()
    R.write_manifest(str(owner), server, b"\xaa" * 16, ["a"])
    assert json.loads((owner / R.MANIFEST).read_text())["version"] == 1    # older releases read it


def test_a_run_moves_to_another_owner_through_the_guest(owner, monkeypatch):
    """The Guest guide's recipe for GH#164: resume on Owner A, download the
    state, load it on Owner B. No dropout: the server's RNG does not move."""
    run = owner / "run"

    def build_plain(dev, seed):
        torch.manual_seed(seed)
        m = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3)).to(dev)
        return m, torch.optim.AdamW(m.parameters(), lr=1e-2), Loader()

    dev = reflop.device(local="cpu", checkpoint=True)
    m, opt, loader = build_plain(dev, 0)
    reflop.resume(run, {"model": m, "optimizer": opt, "loader": loader})
    train(dev, m, opt, loader, 3)
    take_checkpoint()
    train(dev, m, opt, loader, 2)
    crash()

    # A new process on Owner A: resume, then save everything on the Guest's disk.
    dev = reflop.device(local="cpu", checkpoint=True)
    m, opt, loader = build_plain(dev, 99)
    assert reflop.resume(run, {"model": m, "optimizer": opt, "loader": loader}) == {"step": 3}
    reflop.fetch(m.state_dict(), str(owner / "model.safetensors"))
    opt_state = reflop.fetch(opt.state_dict())
    assert not any(R._is_remote(t) for s in opt_state["state"].values() for t in s.values())
    torch.save({"optimizer": opt_state, "loader": loader.state_dict()}, owner / "rest.pt")
    with pytest.raises(TypeError, match="torch.save"):
        reflop.fetch(opt.state_dict(), str(owner / "opt.safetensors"))
    train(dev, m, opt, loader, 3)  # what A would have computed
    on_a = params(m)
    reflop.close()

    # Owner B: another server, nothing of the run on it.
    monkeypatch.setenv("REFLOP_LOCAL_STATE_DIR", str(owner / "owner-b"))
    os.makedirs(owner / "owner-b")
    from safetensors.torch import load_file

    dev = reflop.device(local="cpu", checkpoint=True)
    m2, opt2, loader2 = build_plain(dev, 7)
    m2.load_state_dict({k: v.to(dev) for k, v in load_file(owner / "model.safetensors").items()})
    rest = torch.load(owner / "rest.pt")
    opt2.load_state_dict(rest["optimizer"])
    loader2.load_state_dict(rest["loader"])
    assert loader2.pos == 3
    assert reflop.resume(owner / "run-b", {"model": m2, "optimizer": opt2, "loader": loader2}) is None
    train(dev, m2, opt2, loader2, 3)
    for k, v in params(m2).items():
        assert torch.equal(v, on_a[k]), k


def test_fetch_saves_a_conjugate_as_its_values(tmp_path):
    """safetensors writes a tensor's memory, which for t.conj() holds the values before the conjugation."""
    from safetensors.torch import load_file

    if not R._writable(torch.complex64):
        pytest.skip("this safetensors writes no complex tensors")
    t = torch.tensor([1 + 2j, 3 - 4j])
    p = str(tmp_path / "x.safetensors")
    reflop.fetch({"conj": t.conj(), "neg": t.conj().imag}, p)
    back = load_file(p)
    assert back["conj"].tolist() == [1 - 2j, 3 + 4j] and back["neg"].tolist() == [-2.0, 4.0]
    reflop.fetch(t.conj(), p)
    assert load_file(p)["tensor"].tolist() == [1 - 2j, 3 + 4j]


def test_fetch_walks_nested_containers(owner):
    dev = reflop.device(local="cpu")
    a, b = torch.arange(3.0).to(dev), torch.ones(2).to(dev)
    out = reflop.fetch({"x": {"y": [a, (b, 4)]}, "n": 1})
    assert torch.equal(out["x"]["y"][0], torch.arange(3.0))
    assert isinstance(out["x"]["y"][1], tuple) and out["x"]["y"][1][1] == 4
    assert not R._is_remote(out["x"]["y"][1][0])
    assert out["n"] == 1


def test_copies_without_a_manifest_are_refused(owner):
    run = owner / "run"
    run.mkdir()
    (run / "cut-3.safetensors").write_bytes(b"")
    reflop.device(local="cpu", checkpoint=True)
    with pytest.raises(reflop.ReflopError, match="no reflop-resume.json"):
        reflop.resume(run, {"loader": Loader()})


def test_reading_builds_only_plain_types():
    """The metadata is data: a numpy dtype other than bool, int or float, or
    an entry of no known kind, is refused."""
    dec = R._Decoder({}, None)
    for bad in ({"ns": "O", "v": 1}, {"ns": "<U3", "v": "abc"}, {"x": 1}, {"v": [1]}, {"d": [[{"k": 1}, {"v": 1}]]}):
        with pytest.raises(reflop.ReflopError, match="resume file"):
            dec.dec(bad, None, "x")
