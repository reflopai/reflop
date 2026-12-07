# SPDX-License-Identifier: Apache-2.0
"""The Guest client talking to a worker process directly: no reflopd, no TLS, no sandbox.

DirectConnection starts the worker the way reflopd does (worker_main.py with the reflopd runtime's Python, a control
socket on fd 3 and an fd-passing socket on fd 4, a WorkerInit with reflopd's default limits and numerics and CUDA
graphs on), then relays the client's requests to it as WorkerEnvelope frames, as reflopd's relay does. What is left
out compared with a session through reflopd: TLS on both ends, reflopd's own work (authentication, the frame
checks it makes, the relay goroutines, accounting) and the sandbox (Landlock, seccomp, namespaces, cgroup).

With record=<path>, every frame the worker receives is also written to a file, with window markers, for
replay.py to feed to an in-process worker.
"""

from __future__ import annotations

import os
import secrets
import socket
import struct
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "per-latency"))

import lab  # noqa: E402

sys.path.insert(0, str(lab.WORKER_SRC))

from records import Recorder  # noqa: E402
from reflop._pb import compute_pb2 as cpb  # noqa: E402
from reflop.connection import Connection, default_limits  # noqa: E402
from reflop.errors import SessionLostError  # noqa: E402

HDR = struct.Struct(">I")   # frame header on the worker's control socket
CLIENT_TAG = b"\x12"   # WorkerEnvelope field 2 (client), wire type 2


def varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def read_varint(buf: bytes, i: int) -> tuple[int, int]:
    shift = n = 0
    while True:
        b = buf[i]
        i += 1
        n |= (b & 0x7F) << shift
        if not b & 0x80:
            return n, i
        shift += 7


def worker_init(seed: int | None = None):
    from reflop_worker._pb import capabilities_pb2 as kpb
    from reflop_worker._pb import graph_pb2 as gpb
    from reflop_worker._pb import worker_pb2 as wpb

    init = wpb.WorkerInit(session_id=os.urandom(16), seed=secrets.randbits(63) if seed is None else seed,
                          cuda_graphs=True, host_memory_budget_bytes=32 << 30)
    if os.environ.get("LAB_DEVICE") == "cpu":       # wiring tests without the GPU
        init.device.kind = gpb.DEVICE_CPU
    else:
        init.device.kind = gpb.DEVICE_CUDA
        init.device.index = 0
    init.limits.CopyFrom(default_limits(kpb))   # reflopd's defaults (config.Defaults) are the same values
    init.numerics.tf32_matmul = False             # reflopd's default numerics
    init.numerics.tf32_cudnn = True
    return init


class DirectConnection(Connection):
    def __init__(self, record: str | None = None, prof_path: str | None = None, env: dict | None = None) -> None:
        super().__init__()
        from reflop_worker._pb import worker_pb2 as wpb

        self._wpb = wpb
        mine, theirs = socket.socketpair()
        fd_mine, fd_theirs = socket.socketpair()
        wenv = {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/"),
                "PYTHONPATH": str(lab.WORKER_SRC), **(env or {})}
        if prof_path:
            wenv["LAB_WORKER_PROF"] = prof_path
        for k in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH"):
            if k in os.environ:
                wenv[k] = os.environ[k]
        # The worker expects its sockets on fds 3 and 4 when it starts (as reflopd's ExtraFiles put them there):
        # bash moves them before exec (dash takes only one-digit fds), so Python's own early files never sit on 3 or 4.
        c, f = theirs.fileno(), fd_theirs.fileno()
        self.proc = subprocess.Popen(["/bin/bash", "-c", f'exec "$0" "$@" 3<&{c} 4<&{f} {c}<&- {f}<&-',
                                      str(lab.runtime_python()), str(HERE / "worker_main.py")],
                                     pass_fds=(c, f), env=wenv, start_new_session=True)
        theirs.close()
        fd_theirs.close()
        self.sock, self._fdpass = mine, fd_mine
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 << 20)
        self._wlock = threading.Lock()
        self._buf = bytearray()
        self.rec = Recorder(record) if record else None
        self.init = worker_init()
        self.max_response_bytes = int(self.init.limits.max_fetch_bytes)
        self._write_worker(wpb.WorkerEnvelope(init=self.init).SerializeToString())
        first = wpb.WorkerEnvelope.FromString(self._read_frame())
        if first.WhichOneof("body") != "ready":
            raise RuntimeError(f"worker failed to start: {first}")
        self.ready = first.ready
        self.session_id = self.init.session_id
        self.gdevice = self.init.device
        self.numerics = self.ready.numerics
        self.worker_pid = self.proc.pid
        threading.Thread(target=self._read_loop, daemon=True).start()

    def capabilities(self):
        from reflop._pb import capabilities_pb2 as kpb

        c = kpb.ServerCapabilities(protocol_versions=[1], opset_versions=[1],
                                   enabled_op_ids=self.ready.enabled_op_ids, capabilities=self.ready.capabilities)
        c.devices.add().ParseFromString(self.ready.devices[0].SerializeToString())
        c.limits.ParseFromString(self.init.limits.SerializeToString())
        c.numerics.ParseFromString(self.ready.numerics.SerializeToString())
        return c

    # -------------------------------------------------------------- wire

    def _write_worker(self, payload: bytes) -> None:
        with self._wlock:
            self.sock.sendall(HDR.pack(len(payload)) + payload)

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(max(1 << 20, n - len(self._buf)))
            if not chunk:
                raise EOFError("worker closed its socket")
            self._buf += chunk
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _read_frame(self) -> bytes:
        (n,) = HDR.unpack(self._read_exact(4))
        return self._read_exact(n)

    def _read_loop(self) -> None:
        try:
            while True:
                frame = self._read_frame()
                if frame[:1] == CLIENT_TAG:
                    n, i = read_varint(frame, 1)
                    self._deliver(cpb.Envelope.FromString(frame[i:i + n]))
                else:
                    w = self._wpb.WorkerEnvelope.FromString(frame)
                    if w.WhichOneof("body") == "fatal":
                        raise EOFError(f"worker fatal: {w.fatal.message}")
        except Exception as e:  # noqa: BLE001
            if not self.closed:
                self.closed = True
                self._fail_all(SessionLostError(cpb.ERROR_SESSION_LOST, f"worker connection ended: {e}"))

    def _send(self, env: cpb.Envelope) -> None:
        if self.closed:
            raise SessionLostError(cpb.ERROR_SESSION_LOST, "connection is closed")
        data = env.SerializeToString()
        frame = CLIENT_TAG + varint(len(data)) + data
        self._write_worker(frame)
        if self.rec is not None:
            self.rec.frame(frame)

    def mark(self, name: str) -> None:
        if self.rec is not None:
            self.rec.mark(name)

    def close(self, keep_checkpoint: bool = False) -> None:
        self.closed = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()
        self._fdpass.close()
        try:
            self.proc.wait(30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(10)
        if self.rec is not None:
            self.rec.close()
