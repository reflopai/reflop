# SPDX-License-Identifier: Apache-2.0
"""The throwaway daemon the benchmark studies share (benchmark/per-latency/lab.py)."""

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

LAB = Path(__file__).resolve().parents[2] / "benchmark" / "per-latency" / "lab.py"


def test_daemon_links_every_ready_runtime(tmp_path, monkeypatch):
    # An older release's reflopd (client-ab) pins an older runtime. With only the newest one linked, it
    # downloaded its own into the throwaway home, and the run died waiting for its invite.
    spec = importlib.util.spec_from_file_location("reflop_bench_lab", LAB)
    lab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lab)
    live = tmp_path / "live"
    for i, (name, ready) in enumerate((("old", True), ("new", True), ("partial", False))):
        d = live / "runtime" / name
        d.mkdir(parents=True)
        if ready:
            (d / "READY.json").write_text("{}")
        os.utime(d, (1000 + i, 1000 + i))
    monkeypatch.setattr(lab, "LIVE_HOME", live)
    monkeypatch.setattr(lab, "SCRATCH", str(tmp_path))
    linked = []

    def popen(*args, **kwargs):
        raise OSError("no daemon in this test")

    monkeypatch.setattr(lab, "subprocess", SimpleNamespace(
        run=lambda cmd, **kwargs: linked.append(Path(cmd[-1])), Popen=popen, STDOUT=None))
    assert lab.runtime_dir().name == "new"
    daemon = lab.Daemon(port=1)
    with pytest.raises(OSError, match="no daemon"):
        daemon.__enter__()
    lab.remove_home(daemon.root)
    assert linked == [daemon.home / "runtime" / "old", daemon.home / "runtime" / "new"]


def test_old_reflopd_is_stamped_with_its_tags_commit(tmp_path, monkeypatch):
    # The tag's source is built inside this checkout, whose commit Go stamped into it: a 0.9.0 reflopd named a
    # 0.9.8 commit in the published run.json.
    monkeypatch.syspath_prepend(str(LAB.parent))
    spec = importlib.util.spec_from_file_location("reflop_bench_ab", LAB.parents[1] / "client-ab" / "ab.py")
    ab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ab)
    (tmp_path / "src-v1.2.3").mkdir()
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(stdout="0123456789ab\n")

    monkeypatch.setattr(ab, "CACHE", tmp_path)
    monkeypatch.setattr(ab, "subprocess", SimpleNamespace(run=run))
    ab.old_reflopd("1.2.3")
    rev_parse, build = calls
    assert rev_parse[-1] == "v1.2.3^{commit}"
    assert "buildinfo.Version=v1.2.3 " in build[4] and build[4].endswith("buildinfo.Commit=0123456789ab")
