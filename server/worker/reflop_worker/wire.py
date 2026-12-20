# SPDX-License-Identifier: Apache-2.0
"""Framing on the inherited control socket: uint32 BE length + protobuf."""

from __future__ import annotations

import socket
import struct
import threading

from google.protobuf.message import Message

from . import wire_generated
from ._pb import worker_pb2

_HDR = struct.Struct(">I")
# Frames of at least this size (upload chunks) are read straight into their
# own buffer (Channel._read_frame); smaller ones go through the shared one.
_DIRECT = 1 << 20


# One class for every frame error: the generated checks raise it.
ProtocolError = wire_generated.ProtocolError


def _check(msg: Message, unknown: bool, enums: bool) -> None:
    """The generated check of msg's type (wire_generated.py, ADR-117): it
    reads only message and enum fields, each by a literal attribute (I2),
    so a frame's tensor data is never copied into Python."""
    f = wire_generated.CHECKS.get(type(msg))
    if f is None:
        raise ProtocolError(f"no frame check for {msg.DESCRIPTOR.full_name}")
    f(msg, unknown, enums)


def check_frame(msg: Message) -> None:
    """Invariant I11 for a decoded frame: no unknown field and no undeclared
    enum value anywhere in the tree, in one pass."""
    _check(msg, True, True)


def check_no_unknown(msg: Message) -> None:
    """Reject unknown fields anywhere in the tree (invariant I11)."""
    _check(msg, True, False)


def check_enums(msg: Message) -> None:
    """Reject enum values not declared in their enum (open proto3 enums).
    An unset enum field reads as its default, which proto3 requires to be
    declared, so the checks read every enum field."""
    _check(msg, False, True)


class Channel:
    """Blocking framed channel. Reads happen on the request thread only;
    writes are serialized by a lock, because the snapshot writer thread
    answers from the background (ADR-029)."""

    # reflopd wraps a Guest's frame (up to max_frame_bytes) in a
    # WorkerEnvelope with its own request id, a few bytes more; it allows
    # itself this much over the limit (server.go, MaxFrame), so the worker
    # reads that much too. Frames the worker sends stay within max_frame.
    RECV_SLACK = 1 << 20

    def __init__(self, sock: socket.socket, max_frame: int) -> None:
        self.sock = sock
        self.max_frame = max_frame
        self._buf = bytearray()
        self._wlock = threading.Lock()

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(max(1 << 20, n - len(self._buf)))
            if not chunk:
                raise EOFError("control socket closed")
            self._buf += chunk
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _read_frame(self, n: int) -> bytearray:
        """A large frame read straight into one buffer of its size: the
        bytes already buffered, then recv_into the rest (no growing buffer,
        no slice and no bytes copy; GH#182)."""
        buf = bytearray(n)
        view = memoryview(buf)
        try:
            got = min(len(self._buf), n)
            view[:got] = self._buf[:got]
            del self._buf[:got]
            while got < n:
                k = self.sock.recv_into(view[got:])
                if not k:
                    raise EOFError("control socket closed")
                got += k
        finally:
            view.release()
        return buf

    def recv(self) -> worker_pb2.WorkerEnvelope:
        (n,) = _HDR.unpack(self._read_exact(4))
        if n > self.max_frame + self.RECV_SLACK:
            raise ProtocolError(f"frame of {n} bytes exceeds limit {self.max_frame + self.RECV_SLACK}")
        msg = worker_pb2.WorkerEnvelope()
        msg.ParseFromString(self._read_frame(n) if n >= _DIRECT else self._read_exact(n))
        check_frame(msg)
        return msg

    def send(self, msg: Message) -> None:
        data = msg.SerializeToString(deterministic=True)
        if len(data) > self.max_frame:
            raise ProtocolError(f"outgoing frame of {len(data)} bytes exceeds limit")
        with self._wlock:
            self.sock.sendall(_HDR.pack(len(data)) + data)
