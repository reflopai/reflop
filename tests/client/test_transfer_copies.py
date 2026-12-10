# SPDX-License-Identifier: Apache-2.0
"""Uploads and fetches with fewer host copies (PERFORMANCE.md S4, GH#108).

The bytes on the wire must not change: tensor_bytes gives exactly the
elements, the upload's frames and hash are the same, and a fetched tensor
holds exactly the server's bytes. A fetched tensor is a normal tensor of
its own (writable, resizable, sharing memory with nothing)."""

from __future__ import annotations

import hashlib
import io
import os

import pytest
import torch
from reflop import client as rclient
from reflop import connection as rconn
from reflop import session as rsession
from reflop._pb import compute_pb2 as cpb
from reflop.data import tensorpack
from reflop.errors import ReflopError
from reflop.trace import tensor_meta


def _old_tensor_bytes(t):
    # The implementation before S4, as the reference.
    t = t.detach().contiguous().cpu()
    n = t.numel() * t.element_size()
    if n == 0:
        return b""
    buf = bytearray(n)
    torch.frombuffer(buf, dtype=torch.uint8).copy_(t.as_strided((t.numel(),), (1,)).view(torch.uint8))
    return bytes(buf)


CASES = [
    torch.randn(3, 4),
    torch.randn(4, 3).t(),                       # transposed
    torch.arange(24.0).reshape(2, 3, 4)[:, 1],   # a slice
    torch.arange(12)[::5],                       # a step, size-1 stride kept by reshape
    torch.arange(4.0).expand(3, 4),              # stride 0
    torch.tensor(2.5),                           # 0-dim
    torch.empty(0, 3),                           # empty
    torch.ones(5, dtype=torch.bfloat16),
    torch.zeros(3, dtype=torch.float8_e4m3fn),
    torch.tensor([True, False, True]),
    torch.tensor([1 + 2j, 3 - 4j]),
    torch.randn(2, 3, 4, 5).to(memory_format=torch.channels_last),
]


@pytest.mark.parametrize("t", CASES, ids=lambda t: f"{str(t.dtype)[6:]}{list(t.shape)}")
def test_tensor_bytes_are_the_same(t):
    assert rsession.tensor_bytes(t) == _old_tensor_bytes(t)
    assert tensorpack._tensor_bytes(t) == _old_tensor_bytes(t)


def test_reading_the_bytes_leaves_the_tensor_resizable():
    # x.to(dev) reads x's bytes; x stays an ordinary tensor (a numpy view
    # of its storage would have made it non-resizable).
    x = torch.arange(6.0)
    rsession.tensor_bytes(x)
    tensorpack._tensor_bytes(x)
    x.resize_(12)
    assert x.numel() == 12


@pytest.mark.parametrize("t", CASES, ids=lambda t: f"{str(t.dtype)[6:]}{list(t.shape)}")
@pytest.mark.parametrize("chunks", [1, 3])
def test_a_fetched_tensor_is_the_servers_bytes_in_a_tensor_of_its_own(t, chunks):
    data = rsession.tensor_bytes(t)
    k = max(1, -(-len(data) // chunks)) if data else 1
    parts = [data[i:i + k] for i in range(0, len(data), k)] or [b""]
    meta = tensor_meta(t.contiguous())
    out = rsession._tensor_from_data(None, meta, parts if chunks > 1 else data)
    assert out.dtype == t.dtype and out.shape == t.shape and out.is_contiguous()
    assert rsession.tensor_bytes(out) == data
    if out.numel():
        out.reshape(-1).view(torch.uint8)[0] ^= 0xFF  # writable, and owns its memory
        assert rsession.tensor_bytes(out) != data
        out.resize_(out.numel() * 2)  # resizable, as a tensor from .cpu() is
        assert out.numel() == 2 * t.numel()


def test_a_short_or_long_reply_is_refused():
    t = torch.arange(4, dtype=torch.int32)
    meta = tensor_meta(t)
    data = rsession.tensor_bytes(t)
    for bad in (data[:-1], data + b"\0", [data[:8], data[8:12]], [data, b"\0"]):
        with pytest.raises(ReflopError, match="bytes for a"):
            rsession._tensor_from_data(None, meta, bad)


class _Trickle(io.RawIOBase):
    """A reader that hands out at most 3 bytes per call, like a slow pipe."""

    def __init__(self, data: bytes) -> None:
        self._b = io.BytesIO(data)

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        chunk = self._b.read(min(3, len(b)))
        b[:len(chunk)] = chunk
        return len(chunk)


@pytest.mark.parametrize("size", [0, 10, (64 << 10) - 16, 64 << 10, 3 << 20])
def test_frames_round_trip(size):
    env = cpb.Envelope(request_id=7, upload_tensor=cpb.UploadTensor(handle=b"h" * 16, data=os.urandom(size)))
    out = io.BytesIO()
    rclient.Framer(None, out, lambda: None).write(env)
    wire = out.getvalue()
    body = env.SerializeToString(deterministic=True)
    assert wire == rclient._HDR.pack(len(body)) + body  # the same bytes as one write
    for rfile in (io.BytesIO(wire), _Trickle(wire)):
        got = rclient.Framer(rfile, None, lambda: None).read()
        assert got == env


def test_a_frame_cut_short_raises_eof():
    body = cpb.Envelope(request_id=1).SerializeToString()
    wire = rclient._HDR.pack(len(body) + 5) + body
    with pytest.raises(EOFError):
        rclient.Framer(io.BytesIO(wire), None, lambda: None).read()


class _Recorder(rconn.Connection):
    def __init__(self, chunk_bytes: int) -> None:
        super().__init__(chunk_bytes=chunk_bytes)
        self.sent: list[cpb.Envelope] = []

    def _send(self, env: cpb.Envelope) -> None:
        self.sent.append(env)


@pytest.mark.parametrize("nbytes", [0, 100, rconn._HASH_IN_THREAD - 4, rconn._HASH_IN_THREAD + 4, 3 * (4 << 20)])
def test_upload_frames_carry_the_bytes_and_their_hash(nbytes):
    data = os.urandom(nbytes)
    t = torch.frombuffer(bytearray(data), dtype=torch.uint8) if nbytes else torch.empty(0, dtype=torch.uint8)
    c = _Recorder(chunk_bytes=4 << 20)
    c.upload(b"h" * 16, tensor_meta(t), data)
    ups = [e.upload_tensor for e in c.sent]
    assert b"".join(u.data for u in ups) == data
    assert [u.offset for u in ups] == list(range(0, max(nbytes, 1), 4 << 20))[:len(ups)]
    assert [u.final for u in ups] == [False] * (len(ups) - 1) + [True]
    assert ups[-1].sha256 == hashlib.sha256(data).digest()
    assert all(not u.sha256 for u in ups[:-1]) and ups[0].HasField("meta")


# ---------------------------------------------------------------- GH#182: no copy of an upload's chunks


@pytest.mark.parametrize("t", CASES, ids=lambda t: f"{str(t.dtype)[6:]}{list(t.shape)}")
def test_tensor_view_is_the_tensor_bytes(t):
    view, keep = rsession.tensor_view(t)
    assert view.format == "B" and view.ndim == 1
    assert bytes(view) == _old_tensor_bytes(t)


def test_tensor_view_of_a_contiguous_cpu_tensor_is_its_memory():
    x = torch.arange(1000.0)
    view, keep = rsession.tensor_view(x)
    assert keep is x or keep.data_ptr() == x.data_ptr()
    x[3] = -1.0  # the view reads the tensor's own memory
    assert torch.frombuffer(bytearray(view), dtype=torch.float32)[3] == -1.0


@pytest.mark.parametrize("nbytes", [0, 1, 100, 200, 3 << 20])
@pytest.mark.parametrize("first,final", [(True, False), (False, False), (False, True), (True, True)])
def test_an_upload_frame_is_the_envelope_it_stands_for(nbytes, first, final):
    data = os.urandom(nbytes)
    u = cpb.UploadTensor(handle=b"h" * 16, offset=0 if first else 12 << 20, final=final)
    if first:
        u.meta.CopyFrom(tensor_meta(torch.empty(nbytes, dtype=torch.uint8)))
    if final:
        u.sha256 = hashlib.sha256(data).digest()
    want = cpb.Envelope(request_id=300 + nbytes)
    want.upload_tensor.CopyFrom(u)
    want.upload_tensor.data = data
    out = io.BytesIO()
    rclient.Framer(None, out, lambda: None).write_upload(rconn.upload_frame(want.request_id, u, memoryview(data)),
                                                         memoryview(data))
    wire = out.getvalue()
    assert len(wire) == 4 + want.ByteSize()
    for rfile in (io.BytesIO(wire), _Trickle(wire)):
        got = rclient.Framer(rfile, None, lambda: None).read()
        assert got == want
        assert got.WhichOneof("body") == "upload_tensor"


def test_upload_takes_a_view_and_sends_every_chunk_before_returning():
    data = bytearray(os.urandom(3 * (4 << 20) + 5))
    c = _Recorder(chunk_bytes=4 << 20)
    c.upload(b"h" * 16, tensor_meta(torch.frombuffer(data, dtype=torch.uint8)), memoryview(data))
    data[:] = bytes(len(data))  # changed after upload returned: the frames already hold the old bytes
    ups = [e.upload_tensor for e in c.sent]
    assert len(ups) == 4 and b"".join(u.data for u in ups) != bytes(data)
    assert ups[-1].sha256 == hashlib.sha256(b"".join(u.data for u in ups)).digest()
