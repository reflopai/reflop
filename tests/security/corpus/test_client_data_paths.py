# SPDX-License-Identifier: Apache-2.0
"""Which local files the client reads and writes, and what a dataset listing
may make it allocate (I9, I12, ADR-192).

A TensorPack or a checkout can come from somebody else, and the server picks
the chunks of an upload. Neither may name a file outside the pack, a
`.reflop.toml` that is a link is neither read nor written, and a listing is
checked like any other metadata the server sends."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import tracemalloc
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import torch
from reflop import _placement
from reflop._pb import compute_pb2 as cpb
from reflop._pb import data_pb2 as dpb
from reflop._pb import graph_pb2 as gpb
from reflop.data import read_manifest, write_pack
from reflop.data.push import push
from reflop.errors import ReflopError

SECRET = b"-----BEGIN OPENSSH PRIVATE KEY-----\n" + b"k" * 82


class Server:
    """Answers a push; asks for `want` ([(shard, [chunks])], default: all)."""

    def __init__(self, sizes=(), chunk=4 << 20, want=None) -> None:
        self.chunk = chunk
        self.want = want if want is not None else [(i, range(-(-n // chunk))) for i, n in enumerate(sizes)]
        self.begun = False
        self.got: dict[tuple[int, int], bytes] = {}

    def call(self, env, timeout=None):
        if env.WhichOneof("body") == "pack_begin":
            self.begun = True
            st = dpb.PackStatus(pack_id=b"p" * 32, chunk_bytes=self.chunk)
            for i, chunks in self.want:
                st.shards.add(shard=i, missing_chunks=chunks)
            return cpb.Envelope(pack_status=st)
        return cpb.Envelope(dataset_info=dpb.DatasetInfo(name="d"))

    def pack_chunk(self, c, data):
        assert c.sha256 == hashlib.sha256(data).digest()
        self.got[c.shard, c.chunk] = bytes(data)
        f = Future()
        f.set_result(cpb.Envelope())
        return f


@pytest.fixture
def pack(tmp_path):
    return write_pack({"x": torch.arange(6000, dtype=torch.int64).reshape(3000, 2)}, tmp_path / "pack",
                      shard_bytes=20_000)


def sizes_of(pack):
    return [sh["size_bytes"] for sh in read_manifest(pack)[1]["shards"]]


def edit(pack, shard=0, **fields):
    man = json.loads((pack / "manifest.json").read_text())
    man["shards"][shard].update(fields)
    (pack / "manifest.json").write_text(json.dumps(man))


def refused(pack, match, server=None):
    s = server or Server([64])
    with pytest.raises(ReflopError, match=match):
        push(s, str(pack), "d", progress=False)
    assert not s.got
    return s


# ---- the pack -------------------------------------------------------------


def test_an_honest_pack_is_sent_byte_for_byte(pack):
    sizes = sizes_of(pack)
    assert len(sizes) > 2
    s = Server(sizes, chunk=4096)
    assert push(s, str(pack), "d", progress=False).name == "d"
    for i in range(len(sizes)):
        sent = b"".join(s.got[k] for k in sorted(s.got) if k[0] == i)
        assert sent == (pack / f"shard-{i:05d}.safetensors").read_bytes()


def test_a_pack_reached_through_a_link_the_guest_named_still_works(pack, tmp_path):
    (tmp_path / "link").symlink_to(pack)
    s = Server(sizes_of(pack))
    push(s, str(tmp_path / "link"), "d", progress=False)
    assert s.got


@pytest.mark.parametrize("name", ["/proc/self/environ", "../secret", "sub/shard-00000.safetensors",
                                  "shard-00001.safetensors", "", None, 3])
def test_a_manifest_names_only_the_packs_own_shards(pack, tmp_path, name):
    (tmp_path / "secret").write_bytes(SECRET)
    edit(pack, file=name, size_bytes=len(SECRET))
    assert not refused(pack, "must name shard 0").begun


def test_a_linked_shard_is_refused(pack, tmp_path):
    (tmp_path / "secret").write_bytes(SECRET)
    f = pack / "shard-00000.safetensors"
    f.unlink()
    f.symlink_to(tmp_path / "secret")
    edit(pack, size_bytes=len(SECRET))
    assert not refused(pack, "symbolic link").begun


def test_a_shard_linked_after_the_first_check_is_refused(pack, tmp_path):
    (tmp_path / "secret").write_bytes(SECRET)
    f = pack / "shard-00000.safetensors"

    class Swap(Server):
        def call(self, env, timeout=None):
            f.unlink(missing_ok=True)
            if not f.is_symlink():
                f.symlink_to(tmp_path / "secret")
            return super().call(env, timeout)

    refused(pack, "symbolic link", Swap(sizes_of(pack)))


def test_a_linked_manifest_is_refused(pack, tmp_path):
    (pack / "manifest.json").rename(tmp_path / "elsewhere.json")
    (pack / "manifest.json").symlink_to(tmp_path / "elsewhere.json")
    assert not refused(pack, "symbolic link").begun


@pytest.mark.parametrize("name", ["manifest.json", "shard-00000.safetensors"])
def test_a_pipe_in_the_pack_is_refused_without_waiting(pack, name):
    (pack / name).unlink()
    os.mkfifo(pack / name)
    assert not refused(pack, "not a regular file").begun


def test_a_shard_of_another_size_is_refused(pack):
    with open(pack / "shard-00001.safetensors", "ab") as f:
        f.write(b"x")
    assert not refused(pack, "does not match the manifest").begun


@pytest.mark.parametrize("text", ["", "[]", "null", "{", "[" * 100_000, '{"format_version": 1}', "\xff",
                                  '{"format_version": 2, "shards": []}', '{"format_version": 1, "shards": [3]}'])
def test_a_manifest_that_is_not_one_is_a_reflop_error(pack, text):
    (pack / "manifest.json").write_bytes(text.encode("latin-1"))
    refused(pack, "manifest")


@pytest.mark.parametrize("fields", [{"size_bytes": 0}, {"size_bytes": 8}, {"size_bytes": -1}, {"size_bytes": 1 << 41},
                                    {"size_bytes": True}, {"size_bytes": 64.0}, {"sha256": "A" * 64},
                                    {"sha256": "0" * 63}, {"sha256": None}])
def test_shard_fields_are_checked(pack, fields):
    edit(pack, **fields)
    assert not refused(pack, "bad (size|sha256)").begun


# ---- what the server asks for ---------------------------------------------


@pytest.mark.parametrize("chunk", [0, 1, 4095, (512 << 20) + 1, 1 << 62, (1 << 64) - 1])
def test_the_servers_chunk_size_is_bounded(pack, chunk):
    refused(pack, "chunks of", Server(chunk=chunk, want=[(0, [0])]))


@pytest.mark.parametrize("want", [[(9999, [0])], [(0, [1 << 31])], [(0, [5])], [(0, [0, 0])], [(0, [1, 0])],
                                  [(0, [0]), (0, [1])], [(1, [0]), (0, [0])]])
def test_the_server_asks_only_for_parts_of_the_pack_once(pack, want):
    assert -(-sizes_of(pack)[0] // 4096) == 5  # chunks 0 to 4
    refused(pack, "the server asked for", Server(chunk=4096, want=want))


# ---- .reflop.toml ---------------------------------------------------------


@pytest.fixture
def cwd(tmp_path, monkeypatch):
    d = tmp_path / "checkout"
    d.mkdir()
    monkeypatch.chdir(d)
    return d


def run_init(monkeypatch, caps=None):
    from reflop import client
    from reflop._pb import capabilities_pb2 as kpb
    from reflop.cli import main

    dialed = []

    class Admin:
        entry = SimpleNamespace(name="lab")

        def __init__(self) -> None:
            dialed.append(1)
            self.caps = caps or kpb.ServerCapabilities()

        def call(self, env, timeout=None):
            return None

        def close(self):
            pass

    monkeypatch.setattr(client, "admin", lambda server: Admin())
    return main.main(["init"]), dialed


@pytest.mark.parametrize("exists", [True, False])
def test_init_never_writes_through_a_link(cwd, monkeypatch, capsys, exists):
    target = cwd.parent / "rc"
    if exists:
        target.write_text("alias ll='ls -l'\n")
    (cwd / ".reflop.toml").symlink_to("../rc")
    rc, dialed = run_init(monkeypatch)
    assert rc == 1 and not dialed
    assert "symbolic link" in capsys.readouterr().err
    assert target.exists() == exists and (not exists or target.read_text() == "alias ll='ls -l'\n")
    assert os.listdir(cwd) == [".reflop.toml"]


def test_a_link_planted_while_init_measures_is_not_followed(cwd):
    from reflop import _files

    target = cwd.parent / "rc"
    target.write_text("keep")
    real = os.replace

    def plant(src, dst):
        os.symlink(target, dst)
        real(src, dst)

    with pytest.MonkeyPatch.context() as m:
        m.setattr(os, "replace", plant)
        _files.replace_text(".reflop.toml", "new")
    assert target.read_text() == "keep"
    assert not (cwd / ".reflop.toml").is_symlink() and (cwd / ".reflop.toml").read_text() == "new"


def test_a_failed_write_leaves_the_old_file_and_no_other(cwd, monkeypatch):
    from reflop import _files

    (cwd / ".reflop.toml").write_text("old")

    def full(src, dst):
        raise OSError(errno.ENOSPC, "no space")

    monkeypatch.setattr(os, "replace", full)
    with pytest.raises(OSError):
        _files.replace_text(".reflop.toml", "new")
    assert os.listdir(cwd) == [".reflop.toml"] and (cwd / ".reflop.toml").read_text() == "old"


def test_init_writes_nothing_a_shell_expands(cwd, monkeypatch):
    from reflop._pb import capabilities_pb2 as kpb

    evil = "RTX $(touch a) `touch b` ${HOME}"
    caps = kpb.ServerCapabilities(capabilities=[evil])
    caps.devices.add(name=evil)
    old = os.umask(0o022)
    try:
        assert run_init(monkeypatch, caps)[0] == 0
        assert run_init(monkeypatch, caps)[0] == 0  # over its own file
    finally:
        os.umask(old)
    f = cwd / ".reflop.toml"
    assert "$" not in f.read_text() and f.read_text().count("`") == 2  # the comment's own `reflop init`
    assert f.stat().st_mode & 0o777 == 0o644
    tomllib = pytest.importorskip("tomllib")
    doc = tomllib.loads(f.read_text())
    assert doc["capabilities"] == [evil] and evil in doc["devices"][0]
    assert _placement.read_measurements()["server"] == "lab"


def test_init_keeps_its_measurements_whatever_the_server_lists(cwd, monkeypatch):
    from reflop._pb import capabilities_pb2 as kpb

    caps = kpb.ServerCapabilities(capabilities=[f"{i:040d}" for i in range(2000)])
    assert run_init(monkeypatch, caps)[0] == 0
    assert (cwd / ".reflop.toml").stat().st_size <= _placement.MAX_MEASUREMENTS
    pytest.importorskip("tomllib")
    m = _placement.read_measurements()
    assert m["server"] == "lab" and m["p_local"] and m["rtt"] is not None


@pytest.mark.parametrize("mode", [0o600, 0o640, 0o664])
def test_init_keeps_the_permissions_of_the_file_it_replaces(cwd, monkeypatch, mode):
    f = cwd / ".reflop.toml"
    f.write_text("old")
    f.chmod(mode)
    old = os.umask(0o022)
    try:
        assert run_init(monkeypatch)[0] == 0
    finally:
        os.umask(old)
    assert f.read_text() != "old" and f.stat().st_mode & 0o777 == mode


GOOD = 'server = "lab"\nrtt_ms = 25.0\nlocal_flops = 1.0e8\n'


def test_measurements_come_only_from_a_small_regular_file(cwd):
    pytest.importorskip("tomllib")
    f = cwd / ".reflop.toml"
    f.write_text(GOOD)
    assert _placement.read_measurements() == {"server": "lab", "p_local": 1.0e8, "rtt": 0.025}
    f.write_text(GOOD + "#" * _placement.MAX_MEASUREMENTS)
    assert _placement.read_measurements() is None
    f.write_text("a = " + "[" * 50_000)
    assert _placement.read_measurements() is None
    f.write_bytes(b"\xff\xfe")
    assert _placement.read_measurements() is None
    f.unlink()
    (cwd.parent / "other.toml").write_text(GOOD)
    for target in ("/dev/zero", "../other.toml", "missing"):
        f.symlink_to(target)
        assert _placement.read_measurements() is None
        f.unlink()
    os.mkfifo(f)
    assert _placement.read_measurements() is None  # and does not wait for a writer


# ---- dataset listings -----------------------------------------------------


F32 = gpb.DTYPE_FLOAT32


def listing(tensors, n=4, name="mine"):
    info = dpb.DatasetInfo(dataset_id=b"d" * 32, name=name, num_samples=n)
    for tname, dtype, shape in tensors:
        t = info.tensors.add(name=tname)
        t.meta.dtype = dtype
        t.meta.shape.extend(shape)
    return info


@pytest.fixture
def dataset(monkeypatch):
    import reflop
    from reflop import session
    from reflop.data.remote import RemoteDataset

    dev = reflop.device(index=96, local="cpu")
    sess = session.by_index(96)

    def make(info, name="mine"):
        reply = cpb.Envelope(dataset_list=dpb.DatasetList(datasets=[info]))
        with monkeypatch.context() as m:
            m.setattr(sess.conn, "call", lambda env, timeout=None: reply)
            return RemoteDataset(name, device=dev)

    return make


def test_a_good_listing_keeps_its_tensors(dataset):
    ds = dataset(listing([("x", F32, [4, 3]), ("y", gpb.DTYPE_INT64, [4])]))
    assert len(ds) == 4 and ds.tensors == ["x", "y"]
    assert ds._tensors["x"].shape == (4, 3) and ds._tensors["y"].dtype == torch.int64


@pytest.mark.parametrize("tensors,n", [
    ([("x", 999, [4, 3])], 4),
    ([("x", F32, [-1, 4])], 4),
    ([("x", F32, [4, -1])], 4),
    ([("x", F32, [])], 0),
    ([("x", F32, [1, 4])], 1 << 40),
    ([("x", F32, [4]), ("y", F32, [5])], 4),
    ([("x", F32, [1 << 62, 1 << 62])], 1 << 62),
    ([("x", F32, [4] + [1] * 64)], 4),
    ([("x", F32, [4]), ("x", F32, [4])], 4),
    ([("x\x1b[2J", F32, [4])], 4),
    ([("x\n", F32, [4])], 4),
    ([], (1 << 64) - 1),
])
def test_a_listing_no_pack_can_have_is_refused(dataset, tensors, n):
    with pytest.raises(ReflopError, match="the server (listed|sent)"):
        dataset(listing(tensors, n))


def test_names_in_the_not_found_error_are_clean(dataset):
    with pytest.raises(KeyError) as e:
        dataset(listing([("x", F32, [4])], name="a\x1b[2J" + "b" * 500))
    assert "\x1b" not in e.value.args[0] and "b" * 65 not in e.value.args[0]


def test_a_claimed_sample_count_does_not_size_an_allocation(dataset, monkeypatch):
    n = 1 << 50
    ds = dataset(listing([("x", F32, [n])], n))
    monkeypatch.setattr(ds, "batch", lambda idx: idx)

    def never(*a, **k):
        raise AssertionError("allocated the permutation")

    with monkeypatch.context() as m:
        m.setattr(torch, "randperm", never)
        with pytest.raises(ReflopError, match="more than a quarter of this machine's memory"):
            next(ds.loader(batch_size=2))
    tracemalloc.start()
    try:
        it = ds.loader(batch_size=3, shuffle=False)
        assert next(it).tolist() == [0, 1, 2] and next(it).tolist() == [3, 4, 5]
        assert tracemalloc.get_traced_memory()[1] < 1 << 20
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("drop_last", [True, False])
@pytest.mark.parametrize("shuffle", [True, False])
def test_the_loaders_order_is_unchanged(dataset, monkeypatch, shuffle, drop_last):
    ds = dataset(listing([("x", F32, [10])], 10))
    monkeypatch.setattr(ds, "batch", lambda idx: idx)
    got = list(ds.loader(4, shuffle=shuffle, seed=3, drop_last=drop_last, epochs=2))
    g = torch.Generator().manual_seed(3)
    want = []
    for _ in range(2):
        order = torch.randperm(10, generator=g) if shuffle else torch.arange(10)
        want += [order[i:i + 4] for i in range(0, 8 if drop_last else 10, 4)]
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert a.dtype == torch.int64 and torch.equal(a, b)
