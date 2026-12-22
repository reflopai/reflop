# SPDX-License-Identifier: Apache-2.0
"""Upload a TensorPack: chunked, verified per chunk, resumable."""

from __future__ import annotations

import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .._files import open_regular
from .._pb import compute_pb2 as cpb
from .._pb import data_pb2 as dpb
from ..errors import ReflopError
from .tensorpack import read_manifest, shard_name

WINDOW = 16
# Chunks read and hashed ahead of the one being sent, on one helper thread:
# file reads and hashlib release the GIL, so this overlaps the socket writes
# (GH#206). Each holds one chunk in memory.
AHEAD = 2


# upload_chunk_bytes in reflopd.toml is from 4 KiB to half of max_frame_bytes,
# which is at most 1 GiB (config.go).
MIN_CHUNK, MAX_CHUNK = 4 << 10, 512 << 20


def _open_shard(pack: str, i: int, size: int):
    """Shard i of the pack, if it is a regular file of the manifest's size."""
    f = open_regular(Path(pack) / shard_name(i))
    if os.fstat(f.fileno()).st_size != size:
        f.close()
        raise ReflopError(f"{Path(pack) / shard_name(i)} does not match the manifest; rebuild the pack")
    return f


def _wanted(st: dpb.PackStatus, sizes: list[int]) -> list[tuple[int, int]]:
    """The (shard, chunk) pairs the server still needs. Each must be a part of
    the pack, named once and in order, as reflopd lists them (ADR-192)."""
    chunk = st.chunk_bytes
    if not MIN_CHUNK <= chunk <= MAX_CHUNK:
        raise ReflopError(f"the server asked for chunks of {chunk} bytes")
    todo = []
    last_shard = -1
    for s in st.shards:
        if not last_shard < s.shard < len(sizes):
            raise ReflopError("the server asked for a shard the pack does not have, or for one twice")
        last_shard = s.shard
        n = -(-sizes[s.shard] // chunk)
        last = -1
        for c in s.missing_chunks:
            if not last < c < n:
                raise ReflopError(f"the server asked for a chunk shard {s.shard} does not have, or for one twice")
            last = c
            todo.append((s.shard, c))
    return todo


def push(conn, pack: str, name: str, progress=True) -> dpb.DatasetInfo:
    raw, man = read_manifest(pack)
    sizes = [sh["size_bytes"] for sh in man["shards"]]
    for i, size in enumerate(sizes):
        _open_shard(pack, i, size).close()
    st = conn.call(cpb.Envelope(pack_begin=dpb.PackBegin(name=name, manifest=raw)), timeout=120).pack_status
    todo = _wanted(st, sizes)
    chunk = int(st.chunk_bytes)
    total = len(todo)

    def load(i: int) -> tuple[bytes, bytes]:
        shard, c = todo[i]
        with _open_shard(pack, shard, sizes[shard]) as f:
            f.seek(c * chunk)
            data = f.read(min(chunk, sizes[shard] - c * chunk))
        return data, hashlib.sha256(data).digest()

    inflight = []
    done = 0
    with ThreadPoolExecutor(1, thread_name_prefix="reflop-push") as ex:
        ahead = [ex.submit(load, i) for i in range(min(AHEAD, total))]
        for i, (shard, c) in enumerate(todo):
            data, digest = ahead.pop(0).result()
            if i + AHEAD < total:
                ahead.append(ex.submit(load, i + AHEAD))
            inflight.append(conn.pack_chunk(
                dpb.PackChunk(pack_id=st.pack_id, shard=shard, chunk=c, sha256=digest), data))
            del data
            if len(inflight) >= WINDOW:
                inflight.pop(0).result()
                done += 1
                if progress:
                    sys.stderr.write(f"\rreflop: uploading {done}/{total} chunks")
    for fut in inflight:
        fut.result()
        done += 1
    if progress and total:
        sys.stderr.write(f"\rreflop: uploaded {total} chunks{' ' * 10}\n")
    return conn.call(cpb.Envelope(pack_commit=dpb.PackCommit(pack_id=st.pack_id)), timeout=600).dataset_info
