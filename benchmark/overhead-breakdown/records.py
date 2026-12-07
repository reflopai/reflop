# SPDX-License-Identifier: Apache-2.0
"""Recorded sessions (direct.py writes them, replay.py reads them): records of 1 byte kind, uint32 big-endian
length, payload. Kind F is a frame as the worker receives it (a serialized WorkerEnvelope); kind M a marker:
init:<WorkerInit hex>, start:<read every N>:<steps per window>:<windows>, split, end."""

from __future__ import annotations

import struct
import threading

HDR = struct.Struct(">I")


class Recorder:
    """Frames and markers, as records: 1 byte kind (F or M), uint32 length, payload."""

    def __init__(self, path: str) -> None:
        self.f = open(path, "wb")
        self.lock = threading.Lock()

    def frame(self, data: bytes) -> None:
        with self.lock:
            self.f.write(b"F" + HDR.pack(len(data)) + data)

    def mark(self, name: str) -> None:
        b = name.encode()
        with self.lock:
            self.f.write(b"M" + HDR.pack(len(b)) + b)

    def close(self) -> None:
        self.f.close()


def read_records(path: str):
    with open(path, "rb") as f:
        data = f.read()
    i = 0
    while i < len(data):
        kind = data[i:i + 1]
        (n,) = HDR.unpack_from(data, i + 1)
        yield kind, data[i + 5:i + 5 + n]
        i += 5 + n
