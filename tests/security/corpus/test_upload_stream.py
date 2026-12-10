# SPDX-License-Identifier: Apache-2.0
"""Large uploads at the link's speed (GH#182, ADR-121).

A large upload is hashed on a helper thread, and a floating-point one to a
CUDA session goes to the device chunk by chunk. The tensor must hold exactly the uploaded bytes, the digest is
still checked before the handle exists, an upload that does not finish
leaves no helper thread or buffer behind, and integer uploads keep the host
path (their value range is measured there). The worker's channel reads a
large frame straight into one buffer."""

from __future__ import annotations

import hashlib
import socket
import threading

import pytest
import torch
from helpers import call, make_session
from reflop_worker import uploads
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import worker_pb2 as wpb
from reflop_worker.dtypes import TORCH_TO_PB
from reflop_worker.wire import Channel

MiB = 1 << 20
CHUNK = 4 * MiB


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    return request.param


def _handle(i: int) -> bytes:
    return bytes([1]) + i.to_bytes(15, "big")


def _meta(dt, shape):
    from reflop_worker._pb import graph_pb2 as gpb

    return gpb.TensorMeta(dtype=TORCH_TO_PB[dt], shape=list(shape))


def _chunks(data: bytes, step: int):
    return [(off, data[off:off + step]) for off in range(0, len(data), step)] or [(0, b"")]


def _upload(sess, rid, h, dt, shape, data, step=CHUNK, sha=True, until=None):
    """Send data as an upload; returns the last reply (or None while the
    upload is still in progress)."""
    parts = _chunks(data, step)
    out = None
    for i, (off, part) in enumerate(parts):
        if until is not None and i == until:
            return out
        final = i == len(parts) - 1
        up = cpb.UploadTensor(handle=h, offset=off, data=part, final=final)
        if i == 0:
            up.meta.CopyFrom(_meta(dt, shape))
        if final and sha:
            up.sha256 = hashlib.sha256(data).digest() if sha is True else sha
        got = call(sess, cpb.Envelope(request_id=rid, upload_tensor=up))
        out = got[0] if got else None
        if out is not None and out.WhichOneof("body") == "error":
            return out
    return out


def _source(dt, numel, seed=0):
    g = torch.Generator().manual_seed(seed)
    if dt == torch.bool:
        return torch.randint(0, 2, (numel,), generator=g).bool()
    if dt.is_floating_point or dt.is_complex:
        return torch.randn(numel, generator=g, dtype=torch.float64).to(dt) if not dt.is_complex else \
            torch.randn(numel, generator=g, dtype=dt)
    return torch.randint(-100 if dt.is_signed else 0, 100, (numel,), generator=g, dtype=dt)


def _bytes(t: torch.Tensor) -> bytes:
    t = t.detach().contiguous().cpu().reshape(-1)
    return t.view(torch.uint8).numpy().tobytes() if t.numel() else b""


def _helpers_alive() -> int:
    return sum(1 for t in threading.enumerate() if t.name == "reflop-upload-sha256")


DTYPES = [torch.float32, torch.bfloat16, torch.float16, torch.float64, torch.complex64, torch.int64, torch.uint8,
          torch.bool]


@pytest.mark.parametrize("dt", DTYPES, ids=lambda d: str(d)[6:])
@pytest.mark.parametrize("nbytes", [uploads.LARGE - 4, uploads.LARGE + 3 * CHUNK + 6], ids=["small", "large"])
def test_an_upload_holds_exactly_its_bytes(device, dt, nbytes):
    sess = make_session(device)
    item = torch.empty((), dtype=dt).element_size()
    numel = nbytes // item
    src = _source(dt, numel)
    data = _bytes(src)
    out = _upload(sess, 1, _handle(1), dt, (numel,), data)
    assert out.WhichOneof("body") == "uploaded", out
    t = sess.handles.get(_handle(1))
    assert t.device.type == device and t.dtype == dt and tuple(t.shape) == (numel,) and t.is_contiguous()
    assert _bytes(t) == data
    assert sess.uploads == {} and _helpers_alive() == 0


@pytest.mark.parametrize("dt", DTYPES, ids=lambda d: str(d)[6:])
@pytest.mark.parametrize("nbytes", [uploads.LARGE - 4, uploads.LARGE + 3 * CHUNK + 6], ids=["small", "large"])
def test_an_uploaded_tensor_is_alone_on_its_storage(device, dt, nbytes):
    # Regression (G2, 2026-12-10): the device stream returned a reshaped view
    # of its byte buffer, and the host path a reshaped view of the received
    # bytes. A view keeps its base alive, so every uploaded weight had two
    # tensors on its storage and buffer donation (ADR-120) never wrote it:
    # the first optimizer step of a full fine-tuning held a second copy of
    # the weights.
    sess = make_session(device)
    numel = nbytes // torch.empty((), dtype=dt).element_size()
    out = _upload(sess, 1, _handle(1), dt, (numel // 2, 2), _bytes(_source(dt, numel // 2 * 2)))
    assert out.WhichOneof("body") == "uploaded", out
    t = sess.handles.get(_handle(1))
    assert t._base is None
    assert torch._C._storage_Use_Count(t.untyped_storage()._cdata) == 2  # t, and the storage object made here


@pytest.mark.parametrize("step", [3 * MiB + 1, 9 * MiB], ids=["odd", "wider-than-the-session-chunk"])
def test_chunks_of_any_size_land_in_place(device, step):
    # A chunk need not match the session's upload_chunk_bytes.
    sess = make_session(device)
    numel = (uploads.LARGE + 5 * MiB) // 4 + 3
    data = _bytes(_source(torch.float32, numel, seed=1))
    out = _upload(sess, 1, _handle(1), torch.float32, (numel,), data, step=step)
    assert out.WhichOneof("body") == "uploaded", out
    assert _bytes(sess.handles.get(_handle(1))) == data


def test_a_float_upload_to_cuda_goes_to_the_device_chunk_by_chunk():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    sess = make_session("cuda", host_budget=uploads.LARGE)  # less than the upload: no host buffer is reserved
    numel = 2 * uploads.LARGE // 4
    data = _bytes(_source(torch.float32, numel))
    assert _upload(sess, 1, _handle(1), torch.float32, (numel,), data, until=1) is None
    st = sess.uploads[1]
    assert "dev" in st and len(st["buf"]) == 0
    assert _upload(sess, 2, _handle(2), torch.float32, (numel,), data).WhichOneof("body") == "uploaded"
    sess.abort_uploads([1])


def test_an_integer_upload_to_cuda_keeps_the_host_path_and_its_range():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    sess = make_session("cuda")
    numel = 2 * uploads.LARGE // 8
    src = _source(torch.int64, numel)
    assert _upload(sess, 1, _handle(1), torch.int64, (numel,), _bytes(src), until=1) is None
    assert "dev" not in sess.uploads[1] and len(sess.uploads[1]["buf"]) == numel * 8
    sess.abort_uploads([1])
    assert _upload(sess, 2, _handle(2), torch.int64, (numel,), _bytes(src)).WhichOneof("body") == "uploaded"
    t = sess.handles.get(_handle(2))
    assert t._rf_range == (int(src.min()), int(src.max()))


def test_a_wrong_checksum_binds_nothing(device):
    sess = make_session(device)
    numel = 2 * uploads.LARGE // 4
    data = _bytes(_source(torch.float32, numel))
    out = _upload(sess, 1, _handle(1), torch.float32, (numel,), data, sha=b"\0" * 32)
    assert out.WhichOneof("body") == "error" and out.error.code == cpb.ERROR_PROTOCOL
    assert "checksum" in out.error.message
    assert _handle(1) not in sess.handles.t and sess.uploads == {} and _helpers_alive() == 0


def test_an_upload_that_fails_midway_leaves_no_helper_thread(device):
    sess = make_session(device)
    numel = 3 * uploads.LARGE // 4
    data = _bytes(_source(torch.float32, numel))
    assert _upload(sess, 1, _handle(1), torch.float32, (numel,), data, until=2) is None
    assert _helpers_alive() == 1
    bad = cpb.UploadTensor(handle=_handle(1), offset=7, data=b"x")  # out of order
    out = call(sess, cpb.Envelope(request_id=1, upload_tensor=bad))
    assert out[0].WhichOneof("body") == "error" and out[0].error.code == cpb.ERROR_PROTOCOL
    assert sess.uploads == {} and _helpers_alive() == 0


def test_an_aborted_upload_leaves_no_helper_thread(device):
    sess = make_session(device)
    numel = 3 * uploads.LARGE // 4
    data = _bytes(_source(torch.float32, numel))
    assert _upload(sess, 1, _handle(1), torch.float32, (numel,), data, until=2) is None
    sess.abort_uploads([1])
    assert sess.uploads == {} and _helpers_alive() == 0
    # The handle is still free: a new upload of it works.
    assert _upload(sess, 2, _handle(1), torch.float32, (numel,), data).WhichOneof("body") == "uploaded"


def test_an_uploaded_tensor_computes_like_its_source(device):
    # The streamed tensor is a normal device tensor for the executor.
    from helpers import graph, register, tin

    sess = make_session(device)
    numel = 2 * uploads.LARGE // 4
    src = _source(torch.float32, numel)
    assert _upload(sess, 1, _handle(1), torch.float32, (numel,), _bytes(src)).WhichOneof("body") == "uploaded"
    g = graph(sess, [(torch.float32, (numel,))], [("aten.mul.Tensor", [tin(0), tin(0)])],
              [(torch.float32, (numel,))])
    reg = register(sess, g)
    assert reg.WhichOneof("body") == "graph_registered", reg
    ex = cpb.Execute(graph_hash=reg.graph_registered.graph_hash, bindings=[cpb.Binding(handle=_handle(1))],
                     outputs=[cpb.OutputSpec(kind=cpb.OutputSpec.KIND_STORE, handle=_handle(3))])
    out = call(sess, cpb.Envelope(request_id=3, execute=ex))[0]
    assert out.WhichOneof("body") == "execute_result", out
    assert torch.equal(sess.handles.get(_handle(3)).cpu(), src * src)


# ---------------------------------------------------------------- the channel

def _frame(i: int, n: int) -> wpb.WorkerEnvelope:
    up = cpb.UploadTensor(handle=_handle(i), offset=i, data=bytes([i % 251]) * n)
    return wpb.WorkerEnvelope(client=cpb.Envelope(request_id=i, upload_tensor=up))


@pytest.mark.parametrize("pieces", [1, 7, 4096], ids=["whole", "seven", "small-writes"])
def test_the_channel_reads_large_and_small_frames_in_order(pieces):
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    sizes = [10, 3 * MiB + 5, 1, MiB, MiB - 1, 64, 5 * MiB, 0, 2]
    msgs = [_frame(i, n) for i, n in enumerate(sizes)]
    wire = b"".join(len(m.SerializeToString()).to_bytes(4, "big") + m.SerializeToString() for m in msgs)

    def write():
        step = max(1, -(-len(wire) // pieces))
        try:
            for off in range(0, len(wire), step):
                b.sendall(wire[off:off + step])
        except OSError:
            pass  # the reader failed and closed its end
        b.close()

    w = threading.Thread(target=write)
    w.start()
    a.settimeout(60)
    try:
        ch = Channel(a, 64 << 20)
        got = [ch.recv() for _ in msgs]
        with pytest.raises(EOFError):
            ch.recv()
    finally:
        a.close()
        w.join()
    assert [m.client.request_id for m in got] == [m.client.request_id for m in msgs]
    assert got == msgs


def test_the_channel_raises_on_a_large_frame_cut_short():
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    body = _frame(1, 2 * MiB).SerializeToString()

    def write():
        b.sendall(len(body).to_bytes(4, "big") + body[:MiB])
        b.close()

    w = threading.Thread(target=write)
    w.start()
    a.settimeout(60)
    try:
        with pytest.raises(EOFError):
            Channel(a, 64 << 20).recv()
    finally:
        a.close()
        w.join()
