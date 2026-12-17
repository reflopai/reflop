# SPDX-License-Identifier: Apache-2.0
"""torch.cuda.green_contexts under reflop run (reflop/_shim_green.py,
ADR-170), driven here on in-process sessions: the classes act on the
session's worker, arguments and the worker's CUDA versions are checked as
PyTorch checks them, ops recorded on a context's stream run on its worker
stream, and dropped contexts are released."""

from __future__ import annotations

import gc
import warnings

import pytest
import reflop
import torch
from reflop import _shim_green as G
from reflop import _shim_streams as streams
from reflop import session
from reflop._pb import compute_pb2 as cpb
from reflop.errors import ReflopError


@pytest.fixture(scope="module")
def dev(devname):
    return reflop.device(index=127, local=devname)


@pytest.fixture
def sess(dev, monkeypatch):
    s = session.of_device(dev)
    for name in ("record_values", "_upload", "release", "_execute", "_send_frees"):
        s.__dict__.pop(name, None)  # hooks an earlier test left on the shared session
    G.configure(lambda: s, lambda: s, lambda d, **k: 0 if d is None else d)
    monkeypatch.setattr(streams, "on_green", G.switched)
    yield s
    streams._local.__dict__.clear()
    G._active = 0
    for name in ("record_values", "_upload", "release", "_execute", "_send_frees"):
        s.__dict__.pop(name, None)


def _green_worker(sess):
    if sess.gdevice.kind != reflop._pb.graph_pb2.DEVICE_CUDA:
        pytest.skip("needs CUDA")
    if G._info(sess).version < 13010:
        pytest.skip("the CUDA driver or cuda.bindings is older than 13.1")
    if G._info(sess).device.sm_count < 24:
        pytest.skip("these cases split 24 SMs")


def _info(version, sms=48, domains=1):
    return cpb.GreenInfo(version=version, device=cpb.SmPartitionInfo(sm_count=sms, coscheduled_sm_count=8),
                         locality_domains=domains, max_workqueue_concurrency=8)


def test_a_cpu_session_has_no_green_contexts(devname):
    s = session.of_device(reflop.device(index=117, local="cpu"))
    G.configure(lambda: s, lambda: s, lambda d, **k: 0)
    for call in (lambda: G.GreenContext(num_sms=8), G.SMPartition.from_device, G.is_localization_supported):
        with pytest.raises(ReflopError, match="needs a CUDA device"):
            call()


def test_arguments_and_versions_are_checked_as_pytorch_checks_them(sess, monkeypatch):
    monkeypatch.setattr(G, "_need", lambda s, api: None)
    monkeypatch.setattr(G, "_info", lambda s: _info(13020))
    sent = []
    monkeypatch.setattr(G, "_request", lambda s, op, **kw: sent.append(op))
    with pytest.raises(ValueError, match="workqueue_scope must be 'device_ctx' or 'balanced', got 'nope'"):
        G.GreenContext(workqueue_scope="nope")
    with pytest.raises(TypeError, match="sm_partition must be an SMPartition"):
        G.GreenContext(sm_partition=object())
    p = G.SMPartition(G._Resource((), _info(13020).device), 0)
    with pytest.raises(ValueError, match="mutually exclusive"):
        G.GreenContext(num_sms=8, sm_partition=p)
    with pytest.raises(RuntimeError, match="At least one of num_sms"):
        G.GreenContext()
    with pytest.raises(RuntimeError, match="requires workqueue_scope"):
        G.GreenContext(num_sms=8, workqueue_concurrency_limit=2)
    with pytest.raises(ValueError, match="device_id must match"):
        G.GreenContext(sm_partition=p, device_id=1)
    with pytest.raises(RuntimeError, match=r"Invalid number of SMs requested for green context: 49 \(device has 48"):
        G.GreenContext(num_sms=49)
    with pytest.raises(OverflowError):
        G.GreenContext(workqueue_scope="balanced", workqueue_concurrency_limit=-1)
    with pytest.raises(ValueError, match="All sequence options must have the same length"):
        p.split(num_sms=(8, 8), backfill=(False,))
    with pytest.raises(ValueError, match="A split must contain at least one group"):
        p.split(num_sms=())
    with pytest.raises(ValueError, match="num_sms entries must be nonnegative integers"):
        p.split(num_sms=-1)
    with pytest.raises(ValueError, match="backfill entries must be bool"):
        p.split(backfill=1)
    with pytest.raises(ValueError, match="Only the last group"):
        p.split(num_sms=(0, 8), backfill=(True, False))
    with pytest.raises(RuntimeError, match="Locality domains require CUDA driver and cuda.bindings 13.4\\+"):
        p.split(locality_domain_ids=0)
    with pytest.raises(RuntimeError, match="Locality domains require"):
        p.locality_domain_id  # noqa: B018
    assert not sent  # nothing reached the Owner
    assert not G.is_localization_supported() and G.get_num_locality_domains() == 1
    monkeypatch.setattr(G, "_info", lambda s: _info(13040, domains=2))
    with pytest.raises(ValueError, match="valid IDs for device 0 are 0 through 1"):
        p.split(locality_domain_ids=2)
    assert G.get_num_locality_domains() == 2
    monkeypatch.setattr(G, "_info", lambda s: _info(12080))
    with pytest.raises(RuntimeError, match="SM splitting requires CUDA driver and cuda.bindings 13.1\\+"):
        p.split(num_sms=8)
    with pytest.raises(RuntimeError, match="Workqueue configuration requires CUDA driver and cuda.bindings 13.1\\+"):
        G.GreenContext(workqueue_scope="balanced")
    with pytest.raises(RuntimeError, match="Workqueue configuration requires"):
        G.GreenContext.max_workqueue_concurrency()
    monkeypatch.setattr(G, "_info", lambda s: _info(0))
    for call in (lambda: G.GreenContext(num_sms=8), G.SMPartition.from_device):
        with pytest.raises(RuntimeError, match="Green Context requires CUDA driver and cuda.bindings 12.8\\+"):
            call()
    assert not sent


def test_contexts_and_partitions_act_on_the_worker(sess):
    _green_worker(sess)
    total = G._info(sess).device.sm_count
    p = G.SMPartition.from_device()
    assert p.sm_count == total and p.device_id == 0
    (a, b), rest = p.split(num_sms=(8, 16))
    assert (a.sm_count, b.sm_count) == (8, 16)
    assert (rest.sm_count if rest else 0) == total - 24
    c = G.GreenContext(sm_partition=b)
    assert c.sm_count == 16 and c.sm_partition.sm_count == 16
    (x,), _ = c.sm_partition.split(num_sms=8)
    assert G.GreenContext(sm_partition=x).sm_count == 8
    assert G.GreenContext(num_sms=16).sm_count == 16
    assert G.GreenContext.create(num_sms=8).sm_count == 8
    assert G.GreenContext(workqueue_scope="balanced", workqueue_concurrency_limit=2).sm_count == total
    assert G.GreenContext.max_workqueue_concurrency() > 0
    assert [g.sm_count for g in G.GreenContext.split(num_sms=(8, 8))] == [8, 8]
    # What CUDA refuses is PyTorch's RuntimeError.
    with pytest.raises(RuntimeError, match="CUDA error"):
        p.split(num_sms=7, coscheduled_sm_count=3)


def test_ops_on_a_context_stream_run_on_its_worker_stream(sess, dev, monkeypatch):
    _green_worker(sess)
    from reflop_worker import memdebug

    ctx = G.GreenContext(num_sms=8)
    seen = []
    real = torch.cuda.set_stream

    def set_stream(s):
        seen.append(s)
        real(s)

    monkeypatch.setattr(memdebug.torch.cuda, "set_stream", set_stream)
    x = torch.ones(64, 64, device=dev)
    sid = G.GREEN + ctx._id * G.SLOTS + 1
    streams._set_current(sid)
    assert G.active() and "record_values" in vars(sess)
    assert G.current(sess) == (ctx._id, ctx)
    y = x * 2 + 1
    streams._set_current(0)
    assert not G.active() and "record_values" not in vars(sess)
    z = y + 1  # recorded on the session's stream
    assert torch.equal(z.cpu(), torch.full((64, 64), 4.0))
    assert seen and seen[-1] == torch.cuda.current_stream()  # back on the session's stream
    assert any(s != torch.cuda.current_stream() for s in seen)


def test_dropped_contexts_are_released(sess, dev):
    _green_worker(sess)
    ctx = G.GreenContext(num_sms=8)
    n = ctx._id
    assert n in sess.green.contexts and "_send_frees" in vars(sess)
    del ctx
    gc.collect()
    assert n in sess.green.dropped
    t = torch.ones(4, device=dev)
    del t
    (torch.ones(4, device=dev) + 1).cpu()  # frees go out, with the release
    sess.synchronize()
    assert n not in sess.green.contexts and not sess.green.dropped


def test_a_new_worker_gets_the_live_contexts_again(sess, monkeypatch):
    _green_worker(sess)
    a = G.GreenContext(num_sms=8)
    b = G.GreenContext(sm_partition=a.sm_partition)
    sent = []

    def request(s, op, **kw):
        n = kw["green_context"].id
        sent.append((n, kw["wait"]))
        return cpb.SessionRuntimeReply(green_error="CUDA error: no" if n == b._id else "")

    monkeypatch.setattr(G.state, "_request", request)
    with pytest.warns(RuntimeWarning, match=f"could not make green context {b._id} again"):
        G.reapply(sess)
    mine = [x for x in sent if x[0] in (a._id, b._id)]
    assert mine == [(a._id, True), (b._id, True)]  # oldest first (b's SMs name a), each answered
    assert a._id in sess.green.contexts and b._id not in sess.green.contexts and sess.green.info is None
    # Ops on the refused context's streams go untagged: they run on every SM.
    streams._set_current(G.GREEN + b._id * G.SLOTS + 1)
    assert G.current(sess) == (0, None)
    streams._set_current(G.GREEN + a._id * G.SLOTS + 1)
    assert G.current(sess) == (a._id, a)
    streams._set_current(0)
    # A lost session is not a refusal: it reaches the caller.
    from reflop.errors import SessionLostError

    def lost(s, op, **kw):
        raise SessionLostError(cpb.ERROR_SESSION_LOST, "session lost: the worker exited")

    monkeypatch.setattr(G.state, "_request", lost)
    with pytest.raises(SessionLostError):
        G.reapply(sess)
    # Recorded only once the worker made it: nothing was.
    assert a._id not in sess.green.contexts and b._id not in sess.green.contexts


def test_set_context_makes_its_stream_current(monkeypatch):
    ctx = object.__new__(G.GreenContext)
    ctx._id, ctx._parent_stream = 5, None
    current = ["default"]
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: current[0])
    monkeypatch.setattr(torch.cuda, "set_stream", lambda s: current.__setitem__(0, s))
    monkeypatch.setattr(G, "_stream", lambda n, slot: ("green", n, slot))
    ctx.set_context()
    assert current[0] == ("green", 5, G.DEFAULT_SLOT)
    with pytest.raises(RuntimeError, match="set_context called twice"):
        ctx.set_context()
    other = object.__new__(G.GreenContext)
    other._id, other._parent_stream = 6, None
    other.set_context()
    with pytest.raises(RuntimeError, match="expected popped context to be the current ctx"):
        ctx.pop_context()
    other.pop_context()
    ctx.pop_context()  # still set: the refused pop kept its saved stream
    assert current[0] == "default"
    with pytest.raises(RuntimeError, match="pop_context called without matching set_context"):
        ctx.pop_context()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        G._deprecated(lambda self: None)(ctx)
    assert w and issubclass(w[0].category, FutureWarning)


def test_a_context_stays_alive_while_its_stream_is_current(sess):
    _green_worker(sess)
    import weakref

    ctx = G.GreenContext(num_sms=8)
    n, ref = ctx._id, weakref.ref(ctx)
    streams._set_current(G.GREEN + n * G.SLOTS + 1)
    del ctx
    gc.collect()
    assert ref() is not None and G.current(sess)[0] == n  # the thread keeps it
    streams._set_current(0)
    gc.collect()
    assert ref() is None and n in sess.green.dropped


def test_a_rebuilt_stream_keeps_its_context(tmp_path):
    """Under reflop run, current_stream() rebuilds a stream from its id: the
    wrapper names its green context and so keeps it alive."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    (tmp_path / "probe.py").write_text(
        "import torch\n"
        "from reflop import _shim_streams as st\n"
        "st.green_owner = lambda sid: ('owner', sid)\n"
        "sid = st.GREEN + 65\n"
        "s = torch.cuda.Stream(stream_id=sid, device_index=0, device_type=1)\n"
        "assert s._green_context == ('owner', sid)\n"
        "torch.cuda.set_stream(s)\n"
        "assert torch.cuda.current_stream()._green_context == ('owner', sid)\n"
        "assert not hasattr(torch.cuda.Stream(), '_green_context')\n"
        "with torch.cuda.Stream():\n"  # the green stream saved meanwhile keeps its context
        "    assert st._local.saved[-1] == (sid, ('owner', sid))\n"
        "assert torch.cuda.current_stream().stream_id == sid\n"
        "print('ok')\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root / "client/python"), str(root / "server/worker")]),
               REFLOP_NO_KEYCHAIN="1", REFLOP_LOCAL="cpu", CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([sys.executable, "-m", "reflop", "run", sys.executable, str(tmp_path / "probe.py")], env=env,
                       capture_output=True, text=True, timeout=120, cwd=tmp_path)
    assert p.returncode == 0 and "ok" in p.stdout, p.stdout + p.stderr


def test_streams_cycle_through_the_pool(monkeypatch):
    ctx = object.__new__(G.GreenContext)
    ctx._id, ctx._curr_stream_idx = 3, -1
    import threading

    ctx._stream_lock = threading.Lock()

    class Fake:
        def __init__(self, sid):
            self.stream_id = sid

    monkeypatch.setattr(G, "_stream", lambda n, slot: Fake(G.GREEN + n * G.SLOTS + slot))
    ids = [ctx.Stream().stream_id for _ in range(G.POOL + 1)]
    assert ids[0] == G.GREEN + 3 * G.SLOTS + 1 and ids[G.POOL] == ids[0] and len(set(ids)) == G.POOL


def test_the_installed_pytorch_shapes_the_classes(monkeypatch):
    class Old:  # PyTorch 2.10: create(num_sms, device_id=0), the context stack, nothing else
        @staticmethod
        def create(num_sms, device_id=0):
            """old doc"""

        def set_context(self):
            pass

        def pop_context(self):
            pass

    ours = type("GreenContext", (), {k: v for k, v in vars(G.GreenContext).items()
                                     if k not in ("__dict__", "__weakref__")})
    G._like(Old, ours)
    assert not hasattr(ours, "split") and not hasattr(ours, "Stream") and not hasattr(ours, "sm_count")
    assert hasattr(ours, "set_context") and hasattr(ours, "create")
    made = []
    monkeypatch.setattr(G, "GreenContext", lambda **kw: made.append(kw))
    create = G._version_create(Old.create)
    create.__func__(16) if isinstance(create, staticmethod) else create(16)
    assert made == [{"num_sms": 16, "device_id": 0}]
    with pytest.raises(TypeError):
        (create.__func__ if isinstance(create, staticmethod) else create)(1, 2, 3)


def test_a_switch_during_a_flush_keeps_the_execute_hook(sess, dev, monkeypatch):
    """A flush that removes the execute hook and a thread switching onto a
    green stream meanwhile are serialized (the CodeRabbit review of PR #350):
    the switch must not see the hook, then lose it to the flush, or its ops
    would go out untagged."""
    import threading

    from reflop import _shim_memory as M

    monkeypatch.setattr(G, "_active", 1)
    M.update_hooks(sess)
    assert "_execute" in vars(sess)
    x = torch.ones(4, device=dev) + 1  # recorded while the hooks are on
    monkeypatch.setattr(G, "_active", 0)
    real = M.record_wanted
    other = []

    def record_wanted(s):
        wanted = real(s)  # the flush decides first...
        if not other:
            def switch():
                G._active = 1  # another thread switches onto a green stream
                M.update_hooks(s)

            t = threading.Thread(target=switch)
            other.append(t)
            t.start()
            t.join(0.2)  # ...then the switch runs, or blocks on the hooks lock until the flush is done
        return wanted

    monkeypatch.setattr(M, "record_wanted", record_wanted)
    x.cpu()
    other[0].join(5)
    assert "_execute" in vars(sess) and "record_values" in vars(sess)


def test_a_capture_gives_the_frees_hook_back_to_a_green_only_session(dev):
    """A session with green contexts and no memory debugging gets its frees
    hook back after a CUDA graph capture, which replaced it (CodeRabbit's
    review of ec3053e): else dropped contexts were not released."""
    from types import SimpleNamespace

    from reflop import _shim_graphs
    from reflop import _shim_memory as M

    s = session.of_device(dev)
    saved = (s.memdebug, s.green)
    try:
        s.memdebug = None
        s.green = G.Green()
        s.green.contexts.add(1)
        M.update_hooks(s)
        assert "_send_frees" in vars(s)

        def held(keep=None):
            return []

        s.graph_capture = object()  # what Capture.install sets
        s._send_frees = held
        _shim_graphs.Capture.uninstall(SimpleNamespace(sess=s))
        assert "_send_frees" in vars(s) and vars(s)["_send_frees"] is not held
    finally:
        s.__dict__.pop("graph_capture", None)
        s.__dict__.pop("_send_frees", None)
        s.memdebug, s.green = saved
