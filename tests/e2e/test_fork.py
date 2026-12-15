# SPDX-License-Identifier: Apache-2.0
"""A child forked while a session is open cannot use the parent's session
(GH#325).

Before the fix, the child shared the parent's connection: reflop.device()
returned the parent's session, an op on a tensor made before the fork wrote
to the parent's TLS stream (the parent then lost its connection with "bad
record mac") and hung waiting for a reply the parent's reader thread got,
tensors the child dropped queued frees of the parent's handles, and a child
that ended normally closed the parent's session from its exit hook. Each
case runs in a fresh process that forks, with plain `import reflop` and
under `reflop run`; "server" goes through a real reflopd (REFLOP_E2E=1).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

SCRIPT = r"""
import gc, os, signal, sys, traceback, warnings
warnings.simplefilter("ignore", DeprecationWarning)  # fork() in a process with threads
import torch
import reflop
from reflop import session
from reflop.errors import ForkedSessionError
from torch.utils.data import DataLoader, TensorDataset

SHIM, LOCAL = sys.argv[1] == "run", sys.argv[2] == "local"
if SHIM:
    dev = torch.device("cuda")
else:
    dev = reflop.device(local="cpu") if LOCAL else reflop.device(kind="cpu")
x = torch.arange(4.0, device=dev)
z = x * 3
dropped = x + 1
assert z.sum().item() == 18 and dropped.sum().item() == 10
pending = reflop.fetch_async(x * 5)
parent = session.by_index(0)
if SHIM:
    event = torch.cuda.Event(enable_timing=True)
    event.record()


def refuses(call):
    try:
        call()
    except ForkedSessionError:
        return
    raise AssertionError(f"{call} worked in the child")


def in_child(body):
    pid = os.fork()
    if pid == 0:
        signal.alarm(60)  # a child that waits for the parent's reply hangs
        try:
            body()
        except BaseException:
            traceback.print_exc()
            os._exit(3)
        sys.exit(0)  # through the interpreter: its exit hook runs
    _, status = os.waitpid(pid, 0)
    assert status == 0, f"child exited with status {status}"
    # The parent's session and tensors are intact.
    assert z.sum().item() == 18 and x.sum().item() == 6


def inherited():
    global dropped
    assert session.in_bad_fork()
    refuses(lambda: x.sum().item())
    refuses(lambda: z + 1)
    refuses(lambda: z.cpu())
    refuses(parent.synchronize)
    refuses(lambda: parent.conn.call(None))
    fr = getattr(parent.conn, "fr", None)  # through reflopd: the parent's TLS socket
    if fr is not None:
        assert fr.fds and all(os.path.samestat(os.fstat(fd), os.stat(os.devnull)) for fd in fr.fds)
    try:
        assert pending.result().tolist() == [0, 5, 10, 15]  # it arrived before the fork
    except ForkedSessionError:
        pass  # it had not: the parent receives the reply
    del dropped  # must not free the parent's handle
    gc.collect()
    reflop.synchronize()  # the child has no session of its own to wait for
    if SHIM:
        assert torch.cuda._is_in_bad_fork() and not torch.cuda.is_initialized()
        try:
            torch.ones(1, device="cuda")
        except RuntimeError as e:
            assert "forked subprocess" in str(e), e
        else:
            raise AssertionError("the child opened a CUDA session under reflop run")
        # An event the parent recorded, like CUDA's, is the parent's (ADR-160).
        for call in (event.query, event.synchronize, event.record, lambda: event.elapsed_time(event),
                     lambda: torch.cuda.current_stream(), torch.cuda.Stream().query):
            try:
                call()
            except RuntimeError as e:
                assert "forked subprocess" in str(e), e
            else:
                raise AssertionError(f"{call} used the parent's session")


def own_session():
    d = reflop.device(local="cpu") if LOCAL else reflop.device(kind="cpu")
    assert session.by_index(0) is not parent
    y = torch.ones(3, device=d)
    assert (y * 2).sum().item() == 6
    refuses(lambda: x.sum().item())


in_child(inherited)
assert dropped.sum().item() == 10
if not SHIM:
    in_child(own_session)

# A fork-start DataLoader whose workers do CPU work keeps working.
loader = DataLoader(TensorDataset(torch.arange(8.0)), batch_size=2, num_workers=2,
                    multiprocessing_context="fork")
total = sum((b.to(dev) * 2).sum() for (b,) in loader)
assert total.item() == 56
assert pending.result().tolist() == [0, 5, 10, 15]
reflop.synchronize()
print("ok")
"""


@pytest.mark.parametrize("where", ["local", "server"])
@pytest.mark.parametrize("how", ["plain", "run"])
def test_forked_child_cannot_use_the_parents_session(tmp_path, how, where):
    if where == "server" and os.environ.get("REFLOP_E2E") != "1":
        pytest.skip("needs a running reflopd (REFLOP_E2E=1)")
    script = tmp_path / "fork_probe.py"
    script.write_text(SCRIPT)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "client/python"), str(ROOT / "server/worker")]),
               REFLOP_NO_KEYCHAIN="1", CUDA_VISIBLE_DEVICES="")
    env.pop("REFLOP_LOCAL", None)
    if how == "run" and where == "local":
        env["REFLOP_LOCAL"] = "cpu"
    cmd = [sys.executable, str(script), how, where]
    if how == "run":
        cmd = [sys.executable, "-m", "reflop", "run", *cmd]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=240, cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert p.stdout.strip().splitlines()[-1] == "ok", p.stdout + p.stderr
    assert "Exception ignored" not in p.stderr, p.stderr
