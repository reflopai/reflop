# SPDX-License-Identifier: Apache-2.0
"""The client checks what a server sends back (sweep G-4 and H-15).

A read answered inline by an execute (`.cpu()`, `.item()`), a snapshot's
description and a recovered session's tensor list come from the server. A
buggy or malicious one must not choose the size of a Guest allocation,
hand back uninitialized memory as a result, or crash the client with a raw
KeyError, IndexError or torch error: each of these raises ReflopError."""

from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import reflop
import torch
from reflop import session as S
from reflop._pb import compute_pb2 as cpb
from reflop._pb import graph_pb2 as gpb


@pytest.fixture
def sess(monkeypatch):
    monkeypatch.setenv("REFLOP_LOCAL_CHECKPOINT_S", "0")
    dev = reflop.device(local="cpu")
    yield dev, S.current()
    reflop.close()


def tamper(monkeypatch, sess, body: str, change):
    """Pass every reply with this body through change(reply) first."""
    real = sess.conn.request

    def request(env, stream=False):
        fut = real(env, stream)
        if env.WhichOneof("body") != body:
            return fut
        out: Future = Future()

        def done(f):
            if f.exception() is not None:
                out.set_exception(f.exception())
                return
            r = cpb.Envelope()
            r.CopyFrom(f.result())
            change(r)
            out.set_result(r)
        fut.add_done_callback(done)
        return out
    monkeypatch.setattr(sess.conn, "request", request)


def _bad_returns(kind):
    def change(r):
        ret = r.execute_result.returned
        assert len(ret) == 1, "the read should come back inline"
        if kind == "empty data":  # used to return uninitialized memory
            ret[0].data = b""
        elif kind == "server-chosen size":  # used to allocate 4 GiB
            del ret[0].meta.shape[:]
            ret[0].meta.shape.extend([32768, 32768])
            ret[0].data = b""
        elif kind == "short data":
            ret[0].data = ret[0].data[:-1]
        elif kind == "long data":
            ret[0].data += b"\0" * 4
        elif kind == "unknown dtype":
            ret[0].meta.dtype = 999
        elif kind == "negative dim":
            ret[0].meta.shape[0] = -4
        elif kind == "too many dims":
            del ret[0].meta.shape[:]
            ret[0].meta.shape.extend([1] * 65)
            ret[0].data = b"\0" * 4
        elif kind == "missing":
            del ret[:]
        elif kind == "extra":
            ret.add().CopyFrom(ret[0])
    return change


@pytest.mark.parametrize("kind", ["empty data", "server-chosen size", "short data", "long data", "unknown dtype",
                                  "negative dim", "too many dims", "missing", "extra"])
def test_inline_returns_are_checked(sess, monkeypatch, kind):
    dev, s = sess
    x = torch.arange(4, dtype=torch.float32).to(dev)
    tamper(monkeypatch, s, "execute", _bad_returns(kind))
    with pytest.raises(reflop.ReflopError, match="the server"):
        (x * 2).cpu()


def test_honest_inline_returns_still_work(sess, monkeypatch):
    dev, s = sess
    x = torch.arange(4, dtype=torch.float32).to(dev)
    tamper(monkeypatch, s, "execute", lambda r: None)
    assert torch.equal((x * 2).cpu(), torch.arange(4, dtype=torch.float32) * 2)
    assert (x.sum() * 0).item() == 0
    assert (x[:0] * 2).cpu().shape == (0,)  # no elements, no data


# A well-formed result with another dtype or shape than the client recorded
# is refused too: the server computes them with the same rules, so they
# differ only with a bad server or an older reflopd (the user's choice,
# 2026-12-06).
def _other_dtype(r):
    td = r.execute_result.returned[0]
    td.meta.dtype = gpb.DTYPE_INT32  # same size as float32: well formed


def _other_shape(r):
    td = r.execute_result.returned[0]
    del td.meta.shape[:]
    td.meta.shape.extend([2, 2])


@pytest.mark.parametrize("change", [_other_dtype, _other_shape])
def test_inline_result_must_match_the_recorded_meta(sess, monkeypatch, change):
    dev, s = sess
    x = torch.arange(4, dtype=torch.float32).to(dev)
    tamper(monkeypatch, s, "execute", change)
    with pytest.raises(reflop.ReflopError, match="update it"):
        (x * 2).cpu()


def _fetch_as_int(r):
    if r.fetch_chunk.HasField("meta"):
        r.fetch_chunk.meta.dtype = gpb.DTYPE_INT32


@pytest.mark.parametrize("read", ["fetch", "fetch_async"])
def test_fetched_result_must_match_the_recorded_meta(sess, monkeypatch, read):
    dev, s = sess
    y = torch.arange(4, dtype=torch.float32).to(dev) * 2
    reflop.synchronize()  # y is stored under a handle, so the read is a fetch
    real = s.conn.request

    def request(env, stream=False):
        fut = real(env, stream)
        if env.WhichOneof("body") != "fetch":
            return fut
        out: Future = Future()

        def done(f):
            if f.exception() is not None:
                out.set_exception(f.exception())
                return
            frames = []
            for e in f.result():
                c = cpb.Envelope()
                c.CopyFrom(e)
                _fetch_as_int(c)
                frames.append(c)
            out.set_result(frames)
        fut.add_done_callback(done)
        return out
    monkeypatch.setattr(s.conn, "request", request)
    with pytest.raises(reflop.ReflopError, match="update it"):
        reflop.fetch_async(y).result() if read == "fetch_async" else y.cpu()


@pytest.mark.parametrize("kind", ["fewer metas", "more metas", "unknown dtype", "duplicate keys"])
def test_snapshot_description_is_checked(sess, monkeypatch, kind):
    dev, s = sess
    reflop.save("snap", {"a": torch.ones(2).to(dev), "b": torch.zeros(3).to(dev)})

    def change(r):
        d = r.snapshot_description
        if kind == "fewer metas":  # zip() used to drop the last key and leak its handle
            del d.metas[-1]
        elif kind == "more metas":
            d.metas.add().CopyFrom(d.metas[0])
        elif kind == "unknown dtype":
            d.metas[0].dtype = 999
        elif kind == "duplicate keys":
            d.keys[1] = d.keys[0]
    tamper(monkeypatch, s, "describe_snapshot", change)
    with pytest.raises(reflop.ReflopError):
        reflop.load("snap")


def test_recovered_tensor_list_is_checked(sess):
    from reflop.resuming import _Binder

    _, s = sess
    meta = gpb.TensorMeta(dtype=gpb.DTYPE_FLOAT32, shape=[2])
    with pytest.raises(reflop.ReflopError, match="do not match"):
        _Binder(s, SimpleNamespace(handles=[b"\x01" * 16, b"\x02" * 16], metas=[meta]))
    with pytest.raises(reflop.ReflopError, match="unknown dtype"):
        _Binder(s, SimpleNamespace(handles=[b"\x01" * 16], metas=[gpb.TensorMeta(dtype=999, shape=[2])]))
    b = _Binder(s, SimpleNamespace(handles=[b"\x01" * 16], metas=[meta]))
    assert b.restored == {b"\x01" * 16: (torch.float32, (2,))}
