# SPDX-License-Identifier: Apache-2.0
"""Server strings on the Guest's terminal and in .reflop.toml (I9; sweep
H-8, H-9, H-13).

A paired server chooses device, dataset and tensor names. None of them may
reach the terminal with control sequences or Unicode bidirectional
controls, and none may end a TOML string in .reflop.toml and add keys of
its own to a file `reflop init` calls safe to commit."""

from types import SimpleNamespace

import pytest
import tomllib
from reflop._pb import capabilities_pb2 as kpb
from reflop._pb import data_pb2 as dpb
from reflop._pb import graph_pb2 as gpb

EVIL = 'RTX\x1b]52;c;cGF5bG9hZA==\x07\u202e"]\nrtt_ms = 0.01 #\\'
BIDI = "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"


def clean(s: str) -> bool:
    return "\x1b" not in s and "\x07" not in s and not any(ch in s for ch in BIDI)


def test_sanitize_strips_every_bidi_control():
    from reflop.errors import sanitize

    # U+202A-202C, U+200E/F and U+061C were kept before.
    assert sanitize("a" + BIDI + "b") == "ab"
    assert sanitize("naïve 日本 é") == "naïve 日本 é"  # ordinary text untouched


def _caps():
    caps = kpb.ServerCapabilities(capabilities=["linalg", 'x"]\nevil = 1 #'], enabled_op_ids=[1, 2, 3])
    caps.devices.add(device=gpb.Device(kind=gpb.DEVICE_CUDA, index=0), name=EVIL, total_memory_bytes=12 << 30,
                     compute_capability_major=12, compute_capability_minor=0)
    return caps


def test_reflop_init_writes_server_strings_as_toml_strings(tmp_path, monkeypatch):
    from reflop import client
    from reflop.cli import main

    class Admin:
        caps = _caps()
        entry = SimpleNamespace(name='my"server')

        def call(self, env, timeout=None):
            return None

        def close(self):
            pass
    monkeypatch.setattr(client, "admin", lambda server: Admin())
    monkeypatch.chdir(tmp_path)
    assert main.cmd_init(SimpleNamespace(server=None)) == 0
    doc = tomllib.loads((tmp_path / ".reflop.toml").read_text())
    # A name with a quote and a newline used to close the array and add rtt_ms
    # (and anything else) to the file.
    assert set(doc) == {"server", "rtt_ms", "local_flops", "enabled_ops", "capabilities", "devices"}
    assert doc["server"] == 'my"server'
    assert doc["rtt_ms"] != 0.01
    assert doc["capabilities"][0] == "linalg" and len(doc["capabilities"]) == 2
    assert len(doc["devices"]) == 1 and doc["devices"][0].startswith("cuda:0 RTX")
    assert clean(doc["devices"][0])


def test_toml_str_round_trips_every_character():
    from reflop.cli.main import _toml_str

    s = "".join(chr(c) for c in range(0x80)) + "é日\U0001f600"
    assert tomllib.loads(f"k = {_toml_str(s)}")["k"] == s


def test_data_push_prints_sanitized_tensor_names(monkeypatch, capsys):
    from reflop import client
    from reflop.cli import main
    from reflop.data import push

    class Admin:
        def close(self):
            pass
    info = dpb.DatasetInfo(name="d", num_samples=4, bytes=1 << 20)
    info.tensors.add(name="x" + EVIL)
    monkeypatch.setattr(client, "admin", lambda server: Admin())
    monkeypatch.setattr(push, "push", lambda c, pack, name: info)
    assert main.cmd_data(SimpleNamespace(action="push", server=None, pack="p", name="d")) == 0
    out = capsys.readouterr().out
    assert "tensors x" in out and clean(out)


def test_speedtest_header_sanitizes_the_device_name(monkeypatch):
    from reflop import session, speedtest

    sess = SimpleNamespace(caps=_caps(), gdevice=SimpleNamespace(kind=gpb.DEVICE_CUDA, index=0))
    monkeypatch.setattr(session, "by_index", lambda i: sess)
    where = speedtest.where_of(SimpleNamespace(index=0), "gpu-box")
    assert where.startswith("gpu-box cuda:0 RTX") and clean(where)


@pytest.mark.parametrize("ch", list(BIDI))
def test_each_bidi_control_is_stripped(ch):
    from reflop.errors import sanitize

    assert sanitize(f"x{ch}y") == "xy"
