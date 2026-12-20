# SPDX-License-Identifier: Apache-2.0
"""A Guest frame of exactly max_frame_bytes reaches the worker wrapped in a
WorkerEnvelope a few bytes larger. The worker reads that much over its
limit, as reflopd writes it (ADR-181); it used to refuse the frame and die,
ending the Guest's own session. Frames past the slack are still refused."""
from __future__ import annotations

import socket
import struct
import threading

import pytest
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import worker_pb2 as wpb
from reflop_worker.wire import Channel
from reflop_worker.wire_generated import ProtocolError

MAX = 1 << 20


def _client_frame_of(size: int) -> cpb.Envelope:
    env = cpb.Envelope(request_id=7, upload_tensor=cpb.UploadTensor(handle=b"h" * 16, data=b""))
    env.upload_tensor.data = b"x" * (size - env.ByteSize() - 4)
    while env.ByteSize() < size:  # the length prefix of data grows with it
        env.upload_tensor.data += b"x"
    while env.ByteSize() > size:
        env.upload_tensor.data = env.upload_tensor.data[:-1]
    assert env.ByteSize() == size
    return env


def _send(raw: bytes, declared: int | None = None) -> wpb.WorkerEnvelope:
    """Send raw as one frame; with declared, only a header declaring that
    length (the worker refuses it before reading on)."""
    a, b = socket.socketpair()
    data = struct.pack(">I", declared) if declared is not None else struct.pack(">I", len(raw)) + raw
    def send() -> None:
        try:
            b.sendall(data)
        except OSError:
            pass  # the worker refused the frame and closed its end

    t = threading.Thread(target=send, daemon=True)
    t.start()
    try:
        a.settimeout(30)
        return Channel(a, MAX).recv()
    finally:
        a.close()  # unblocks a sender whose frame was refused unread
        t.join(timeout=30)
        b.close()


def test_a_max_size_guest_frame_reaches_the_worker():
    env = _client_frame_of(MAX)
    raw = wpb.WorkerEnvelope(client=env).SerializeToString()
    assert len(raw) > MAX
    assert _send(raw).client == env


def test_frames_past_the_slack_are_refused():
    with pytest.raises(ProtocolError, match="exceeds limit"):
        _send(b"", declared=MAX + Channel.RECV_SLACK + 1)
