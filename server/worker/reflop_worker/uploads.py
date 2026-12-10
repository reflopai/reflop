# SPDX-License-Identifier: Apache-2.0
"""Receiving a large upload at the link's speed (GH#182, ADR-121).

An upload arrives as chunks (the session's upload_chunk_bytes, 4 MiB by
default) on the worker's one request thread. Two things used to run there
after every chunk had been received: the SHA-256 of every byte, and, for a
CUDA session, one pageable copy of the whole tensor to the device after the
last chunk. Here:

- Hasher: the SHA-256 of a large upload runs on a helper thread (hashlib
  releases the GIL), fed the chunks in order, so it overlaps receiving the
  next ones. The digest is still checked before the tensor gets a handle.
- DeviceStream: a floating-point upload to a CUDA session is copied to its
  device memory chunk by chunk as it arrives, so no copy of the whole
  tensor waits for the last chunk and no host buffer of the tensor's size
  is held. Integer and bool uploads keep the host buffer: their
  value range is measured on the host (validators.measure) and bools are
  canonicalized there.
"""

from __future__ import annotations

import hashlib
import queue
import threading
import warnings

import torch

# Uploads of at least this many bytes are hashed on a helper thread and, when
# they qualify, streamed to the device. Smaller ones fit in one or two chunks
# and gain nothing from either.
LARGE = 8 << 20

# Chunks a helper thread may hold before the request thread waits for it: a
# bound on the bytes kept alive for hashing (8 x 4 MiB by default).
_HASH_QUEUE = 8


class Hasher:
    """The SHA-256 of an upload's bytes, fed in order; on a helper thread
    when the upload is large."""

    def __init__(self, nbytes: int) -> None:
        self._h = hashlib.sha256()
        self._q: queue.Queue | None = None
        self._t: threading.Thread | None = None
        self._failed = False
        if nbytes >= LARGE:
            self._q = queue.Queue(maxsize=_HASH_QUEUE)
            self._t = threading.Thread(target=self._run, name="reflop-upload-sha256", daemon=True)
            self._t.start()

    def _run(self) -> None:
        q = self._q
        try:
            while True:
                b = q.get()
                if b is None:
                    return
                self._h.update(b)
        except BaseException:  # noqa: BLE001 - reported by digest()
            self._failed = True
            while q.get() is not None:  # drain, so the request thread never blocks on a full queue
                pass

    def update(self, data: bytes) -> None:
        if self._q is None:
            self._h.update(data)
        else:
            self._q.put(data)

    def _stop(self) -> None:
        if self._q is not None:
            self._q.put(None)
            self._t.join()
            self._q = self._t = None

    def digest(self) -> bytes:
        self._stop()
        if self._failed:
            raise RuntimeError("upload hash failed")
        return self._h.digest()

    def close(self) -> None:
        """End the helper thread of an upload that will not finish."""
        self._stop()


def _host_bytes(data: bytes) -> torch.Tensor:
    # torch.frombuffer warns that a bytes object is not writable; it is only
    # read here (copied to the device).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return torch.frombuffer(data, dtype=torch.uint8)


class DeviceStream:
    """The device memory of one upload, written chunk by chunk.

    Each chunk is copied from the bytes just read off the frame, while they
    are still in the CPU's cache: a pageable copy, which the driver stages
    itself and finishes before returning, as the one copy of the whole
    tensor it replaces did. Not through pinned staging buffers filled with
    Tensor.copy_: that host copy runs on PyTorch's intra-op thread pool,
    whose threads then spin (about 15 CPU seconds per GiB measured)."""

    def __init__(self, device: torch.device, dt: torch.dtype, shape: tuple) -> None:
        # The tensor is made with its own dtype and shape, and written
        # through a byte view that dies with this object. A view returned
        # as the tensor (of a byte buffer, say) would keep its base alive:
        # two tensors on one storage, so buffer donation (ADR-120) would
        # never write it.
        self.t = torch.empty(shape, dtype=dt, device=device)
        self.dev = self.t.view(-1).view(torch.uint8)

    def write(self, off: int, data: bytes) -> None:
        if data:
            self.dev[off:off + len(data)].copy_(_host_bytes(data))

    def finish(self) -> torch.Tensor:
        t, self.t, self.dev = self.t, None, None
        return t


def streams_to_device(device: torch.device, dt: torch.dtype, nbytes: int) -> bool:
    """Whether an upload goes to the device chunk by chunk (DeviceStream)."""
    return (device.type == "cuda" and nbytes >= LARGE and (dt.is_floating_point or dt.is_complex))
