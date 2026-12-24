# SPDX-License-Identifier: Apache-2.0
"""`reflop test` (ADR-064): the client side, against the in-process worker on the CPU."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CLIENT_ZOO = ROOT / "client/python/reflop/testzoo.py"
WORKER_ZOO = ROOT / "server/worker/reflop_worker/testzoo.py"


@pytest.fixture
def local():
    import reflop

    reflop.close()
    yield reflop.device(local="cpu")
    reflop.close()


def test_zoo_copies_are_identical():
    # The worker's copy is the native baseline; the client's is what runs on reFLOP. They must be one model.
    assert CLIENT_ZOO.read_bytes() == WORKER_ZOO.read_bytes()


def test_cli_lists_the_zoo():
    from reflop import testzoo
    from reflop.cli.main import TEST_WORKLOADS

    assert TEST_WORKLOADS == tuple((w.name, w.label) for w in testzoo.WORKLOADS.values())


def test_never_touches_cuda_on_this_machine():
    # The Guest may have no CUDA, and the baseline is the server's device, never this machine's.
    for f in (CLIENT_ZOO, ROOT / "client/python/reflop/speedtest.py"):
        assert "torch.cuda" not in f.read_text(), f


def test_cli_needs_exactly_one_architecture(capsys):
    from reflop.cli.main import main

    for argv in (["test"], ["test", "--mlp", "--unet"], ["test", "--mlp", "--all"], ["test", "--mlp", "--batch", "7"]):
        with pytest.raises(SystemExit) as e:
            main(argv)
        assert e.value.code == 2, argv
    assert "--transformer" in capsys.readouterr().err


def test_all_warns_first(monkeypatch, capsys):
    from reflop import speedtest
    from reflop.cli.main import TEST_ALL_MINUTES, TEST_WORKLOADS, main

    seen = {}
    monkeypatch.setattr(speedtest, "run", lambda names, **kw: seen.update(names=names, **kw) or 0)
    assert main(["test", "--all", "--batch", "64"]) == 0
    err = capsys.readouterr().err
    assert f"up to {TEST_ALL_MINUTES[1]}" in err and "Ctrl-C" in err
    assert seen["names"] == [n for n, _ in TEST_WORKLOADS] and seen["batch"] == 64
    assert main(["test", "--gru"]) == 0
    assert seen["names"] == ["gru"] and "minutes" not in capsys.readouterr().err


def test_one_workload_end_to_end(local):
    from reflop import speedtest

    out, err = io.StringIO(), io.StringIO()
    assert speedtest.run(["mlp"], dev=local, server="local", out=out, err=err) == 0
    text = out.getvalue()
    for want in ("reflop test: mlp", "round trip", "of native speed with reflop.capture", "uploading each batch",
                 "eager, without capture", "ms/step native (measured now)"):
        assert want in text, (want, text)
    assert "\033" not in text   # not a terminal: no colors
    # Not a terminal: plain progress lines, no spinner control codes.
    assert "mlp: native baseline" in err.getvalue() and "\r" not in err.getvalue()


def test_native_baseline_of_an_in_process_cuda_session(devname, monkeypatch):
    """This process cannot run a CUDA backward once the reflop device is
    registered, so another one measures the baseline (GH#418)."""
    if devname != "cuda":
        pytest.skip("needs CUDA")
    import reflop
    import torch
    from reflop import connection, speedtest
    from reflop.errors import OutOfMemoryError, ReflopRemoteError

    # What `reflop run` sets: its torch.cuda must not reach the baseline.
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "client/python/reflop/_shim"))
    reflop.close()
    try:
        dev = reflop.device(local="cuda", numerics={"tf32_cudnn": False, "cudnn_benchmark": True})
        x = torch.ones(1 << 26, device=dev)
        x.sum().item()
        del x
        reflop.synchronize()  # sends the release
        native, note = speedtest._native(dev, "mlp", 8)
        assert torch.cuda.memory_reserved() < 1 << 28, "the session keeps its cache from the other process"
        assert native["ms_per_step"] > 0 and len(native["ms_reps"]) == speedtest.testzoo.REPEATS and note == ""
        with pytest.raises(ReflopRemoteError, match="batch 7"):
            speedtest._native(dev, "mlp", 7)
        # The other process has this session's numerics, and an error there keeps its kind.
        measure = """
import torch
from reflop_worker import nativebench
def fail(*_):
    assert not torch.backends.cudnn.allow_tf32 and torch.backends.cudnn.benchmark
    raise torch.OutOfMemoryError
nativebench._measure = fail
worker.handle("""
        assert connection._BASELINE.count("\nworker.handle(") == 1
        monkeypatch.setattr(connection, "_BASELINE", connection._BASELINE.replace("\nworker.handle(", measure))
        with pytest.raises(OutOfMemoryError):
            speedtest._native(dev, "mlp", 8)
        monkeypatch.setattr(connection, "_BASELINE", "raise SystemExit('no worker')")
        with pytest.raises(ReflopRemoteError, match="the native baseline failed: no worker"):
            speedtest._native(dev, "mlp", 8)
    finally:
        reflop.close()


def test_guarded_workload_replays_under_gcapture(local, monkeypatch):
    """The padded GPT reads `mask.all()` on the host in its step: `reflop test` runs it under reflop.gcapture,
    whose replays check that read as a guard (GH#194)."""
    import reflop
    from reflop import speedtest, testzoo

    assert [w.name for w in testzoo.WORKLOADS.values() if w.guarded] == ["padded"]
    x, _ = testzoo.WORKLOADS["padded"].batch(8)
    assert not (x != testzoo.PAD).all()   # the masked path, the one real padded training takes
    made, real = [], reflop.gcapture
    monkeypatch.setattr(reflop, "capture", lambda *a, **kw: pytest.fail("a guarded workload under reflop.capture"))
    monkeypatch.setattr(reflop, "gcapture", lambda fn, **kw: made.append(real(fn, **kw)) or made[-1])
    out = io.StringIO()
    assert speedtest.run(["padded"], batch=8, dev=local, server="local", out=out, err=io.StringIO()) == 0
    assert "of native speed with reflop.gcapture" in out.getvalue(), out.getvalue()
    (g,) = made
    assert g.counts["replay"] > 0 and g.guard_checks == g.counts["replay"] and g.guard_failures == 0, g.counts


def test_scores(local):
    from reflop import speedtest

    r = speedtest.measure(local, "cnn", 8, speedtest.Progress(io.StringIO()), budget_s=0.3)
    assert not r.error and r.native and not r.native["cached"]
    for mode in ("captured", "upload", "eager"):
        s = r.score(mode)
        assert 0 < s <= 100, (mode, s)
    assert r.batch_bytes == 8 * 3 * 32 * 32 * 4 + 8 * 8


def test_server_without_native_baselines(local, monkeypatch):
    from reflop import session, speedtest

    sess = session.by_index(local.index)
    old = type(sess.caps)()
    old.CopyFrom(sess.caps)
    del old.capabilities[:]
    old.capabilities.extend(c for c in sess.caps.capabilities if c != "native_baseline")
    monkeypatch.setattr(sess, "caps", old)
    r = speedtest.measure(local, "mlp", 8, speedtest.Progress(io.StringIO()), budget_s=0.2)
    assert r.native is None and "reflopd" in r.native_note and r.score("captured") is None
    text = speedtest.render_one(r, speedtest.Network(3.0, 10.0), "srv")
    assert "No score" in text and "reflopd" in text


def test_busy_server(local, monkeypatch):
    from reflop import session, speedtest
    from reflop._pb import compute_pb2 as cpb
    from reflop.errors import ReflopRemoteError

    conn = session.by_index(local.index).conn
    real = conn.call

    def call(env, *a, **kw):
        if env.WhichOneof("body") == "native_baseline":
            raise ReflopRemoteError(cpb.ERROR_BUSY, "another session is using cpu; try again later")
        return real(env, *a, **kw)

    monkeypatch.setattr(conn, "call", call)
    r = speedtest.measure(local, "mlp", 8, speedtest.Progress(io.StringIO()), budget_s=0.2)
    assert r.native is None and "try again" in r.native_note


def test_server_without_the_workload(local, monkeypatch):
    """A reflopd older than the client refuses a workload it does not have: no score, not a failure."""
    from reflop import session, speedtest
    from reflop._pb import compute_pb2 as cpb
    from reflop.errors import ReflopRemoteError

    conn = session.by_index(local.index).conn
    real = conn.call

    def call(env, *a, **kw):
        if env.WhichOneof("body") == "native_baseline":
            raise ReflopRemoteError(cpb.ERROR_PROTOCOL, 'unknown test workload "mlp"')
        return real(env, *a, **kw)

    monkeypatch.setattr(conn, "call", call)
    r = speedtest.measure(local, "mlp", 8, speedtest.Progress(io.StringIO()), budget_s=0.2)
    assert not r.error and r.native is None and "update" in r.native_note


def test_all_table():
    from reflop import speedtest

    def res(name, native, cap, err=""):
        r = speedtest.Result(workload=name, batch=32, error=err)
        if not err:
            r.native = {"ms_per_step": native, "cached": True, "measured_unix": 0}
            r.captured = r.upload = r.eager = {"ms_per_step": cap}
        return r

    text = speedtest.render_all([res("mlp", 1.0, 4.0), res("lstm", 1.0, 40.0), res("gpt", 0, 0, "RuntimeError: x")],
                                speedtest.Network(4.1, 10.2), "srv cuda:0 GPU", 32, 95.0)
    assert "round trip 4.1 ms, upload 10.2 MiB/s" in text and "· 95 s" in text
    assert "25% slow" in text and "2.5% slow" in text and "failed: RuntimeError" in text
    assert text.index("mlp") < text.index("lstm") < text.index("gpt")   # best first, failures last
    assert "RNNs are slow" in text and "\033" not in text
    colored = speedtest.render_all([res("mlp", 3.0, 4.0)], speedtest.Network(4.1, 10.2), "srv", 32, 95.0, color=True)
    assert "\033[32m● " in colored and "75% great" in colored


def test_all_table_prints_upload_and_eager_scores():
    import re

    from reflop import speedtest

    def res(name, native, cap, up, eager):
        r = speedtest.Result(workload=name, batch=32)
        r.native = {"ms_per_step": native, "cached": True, "measured_unix": 0}
        r.captured, r.upload, r.eager = ({"ms_per_step": v} for v in (cap, up, eager))
        return r

    rows = [res("resnet", 4.0, 4.5, 140.0, 18.0), res("mlp", 0.2, 0.5, 30.0, 2.1), res("lstm", 1.0, 2.0, 400.0, 1.0)]
    for color in (True, False):
        text = speedtest.render_all(rows, speedtest.Network(4.1, 10.2), "srv", 32, 95.0, color=color)
        plain = re.sub(r"\033\[[0-9;]*m", "", text)
        lines = plain.splitlines()
        head = next(x for x in lines if "capture" in x)
        body = {x.split()[0]: x for x in lines if x.split() and x.split()[0] in ("resnet", "mlp", "lstm")}
        # Every score has its number, in the column under its heading, on a terminal too.
        for name, up, eager in (("resnet", "2.9%", "22%"), ("mlp", "0.7%", "9.5%"), ("lstm", "0.2%", "100%")):
            row = body[name]
            assert row.rstrip().endswith(eager), row
            assert row.index(up) + len(up) == head.index("upload") + len("upload"), (row, head)
            assert len(row.rstrip()) == len(head.rstrip()), (row, head)
            assert row.count("●") == (3 if color else 1)
        if color:  # each upload and eager number is colored with its band
            assert "\033[31m● 2.9%\033[0m" in text and "\033[32m● 100%\033[0m" in text
        else:
            assert "\033" not in text


def test_spinner_on_a_terminal():
    import threading

    from reflop import speedtest

    drawn = threading.Event()

    class Tty(io.StringIO):
        def isatty(self):
            return True

        def write(self, text):
            n = super().write(text)
            if "unet: eager" in text:
                drawn.set()
            return n

    s = Tty()
    with speedtest.Progress(s) as p:
        p.update("unet: eager")
        # Waits for the spinner thread's first frame; a fixed sleep failed
        # on a loaded machine (BUGS #122).
        assert drawn.wait(30), "the spinner never drew the status text"
    out = s.getvalue()
    assert "unet: eager" in out and "\r" in out and out.endswith("\r\033[K")


def test_header_names_the_pairing_the_session_used(monkeypatch):
    """REFLOP_SERVER chooses another pairing than the default; the header
    named the default (BUGS #111). It names the session's own pairing."""
    import types

    from reflop import session, speedtest

    gdev = types.SimpleNamespace(kind=1, index=0)
    caps = types.SimpleNamespace(devices=[types.SimpleNamespace(device=gdev, name="RTX\x1b[31m 5070")])
    conn = types.SimpleNamespace(entry=types.SimpleNamespace(name="lab-gpu"))
    monkeypatch.setattr(session, "by_index", lambda i: types.SimpleNamespace(caps=caps, gdevice=gdev, conn=conn))
    dev = types.SimpleNamespace(index=0)
    assert speedtest.where_of(dev) == "lab-gpu cuda:0 RTX 5070"
    assert speedtest.where_of(dev, "chosen") == "chosen cuda:0 RTX 5070"
    conn.entry = None  # in-process sessions have no pairing
    monkeypatch.setattr(session, "by_index", lambda i: types.SimpleNamespace(caps=caps, gdevice=gdev,
                                                                             conn=types.SimpleNamespace()))
    assert speedtest.where_of(dev) == "cuda:0 RTX 5070"
