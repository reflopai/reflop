# SPDX-License-Identifier: Apache-2.0
"""Build TensorPacks on the client.

Decoding (images, audio, text tokenization) happens here, on the Guest's
machine; the server only ever sees tensors (non-goal N7).

    mypack/
      manifest.json
      shard-00000.safetensors
      ...
"""

from __future__ import annotations

import ctypes
import hashlib
import importlib
import json
import os
import re
import struct
from collections.abc import Iterable, Mapping
from pathlib import Path

import torch

from .._files import open_regular
from ..errors import ReflopError

NAME_RE = re.compile(r"^[a-z0-9_]{1,64}$")
DTYPES = {torch.bool: ("bool", "BOOL"), torch.uint8: ("uint8", "U8"), torch.int8: ("int8", "I8"),
          torch.int16: ("int16", "I16"), torch.int32: ("int32", "I32"), torch.int64: ("int64", "I64"),
          torch.float16: ("float16", "F16"), torch.bfloat16: ("bfloat16", "BF16"),
          torch.float32: ("float32", "F32"), torch.float64: ("float64", "F64")}
MANIFEST_TO_DTYPE = {v[0]: k for k, v in DTYPES.items()}
SHA256_RE = re.compile(r"[0-9a-f]{64}")
# reflopd's max_manifest_bytes (1 MiB by default) can be at most this.
MAX_MANIFEST = 512 << 20
MAX_SHARDS = 100000
MAX_SHARD_BYTES = 1 << 40


def _tensor_bytes(t: torch.Tensor) -> bytes:
    t = t.detach().contiguous().cpu()
    if t.numel() == 0:
        return b""
    # One copy, into the bytes (S4). Not .numpy(): that would make the
    # storage of the caller's tensor non-resizable.
    return ctypes.string_at(t.data_ptr(), t.numel() * t.element_size())


def _write_shard(path: Path, tensors: dict[str, torch.Tensor]) -> tuple[str, int]:
    hdr, off, blobs = {}, 0, []
    for name in sorted(tensors):
        t = tensors[name]
        b = _tensor_bytes(t)
        hdr[name] = {"dtype": DTYPES[t.dtype][1], "shape": list(t.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    sha = hashlib.sha256()
    with open(path, "wb") as f:
        for part in (struct.pack("<Q", len(h)), h, *blobs):
            f.write(part)
            sha.update(part)
    return sha.hexdigest(), 8 + len(h) + off


def write_pack(tensors: Mapping[str, torch.Tensor], out: str | os.PathLike, shard_bytes: int = 256 << 20) -> Path:
    """Write full tensors (sample axis first) as a TensorPack."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = list(tensors)
    if not names:
        raise ValueError("no tensors")
    n = None
    for k, t in tensors.items():
        if not NAME_RE.match(k):
            raise ValueError(f"tensor name {k!r} must match [a-z0-9_]{{1,64}}")
        if t.dtype not in DTYPES:
            raise ValueError(f"tensor {k!r}: dtype {t.dtype} is not supported in TensorPacks")
        if t.dim() == 0:
            raise ValueError(f"tensor {k!r} needs a sample axis")
        if n is None:
            n = t.shape[0]
        elif t.shape[0] != n:
            raise ValueError("all tensors must have the same number of samples")
    row = sum(t[0].numel() * t.element_size() for t in tensors.values()) if n else 1
    per_shard = max(1, shard_bytes // max(row, 1))
    shards = []
    for i, start in enumerate(range(0, max(n, 1), per_shard)):
        end = min(start + per_shard, n)
        part = {k: t[start:end] for k, t in tensors.items()}
        fn = shard_name(i)
        sha, size = _write_shard(out / fn, part)
        shards.append({"file": fn, "sha256": sha, "size_bytes": size, "num_samples": end - start})
    manifest = {"format_version": 1, "num_samples": n,
                "tensors": [{"name": k, "dtype": DTYPES[t.dtype][0], "shape": list(t.shape)} for k, t in tensors.items()],
                "shards": shards}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return out


def _collect(samples: Iterable) -> dict[str, torch.Tensor]:
    cols: dict[str, list] = {}
    for s in samples:
        if isinstance(s, Mapping):
            items = s.items()
        elif isinstance(s, (tuple, list)):
            items = ((("x", "y")[i] if len(s) == 2 else f"t{i}", v) for i, v in enumerate(s))
        else:
            items = (("x", s),)
        for k, v in items:
            if not isinstance(v, torch.Tensor):
                v = torch.tensor(v)
            cols.setdefault(k, []).append(v)
    return {k: torch.stack(v) for k, v in cols.items()}


def build(source: str, out: str, shard_bytes: int = 256 << 20) -> Path:
    """Run `module:function` locally and write its result as a TensorPack.

    The function may return a dict of full tensors, or an iterable of
    samples (dicts, (x, y) pairs, or tensors), e.g. a torchvision dataset.
    """
    mod, _, fn = source.partition(":")
    if not fn:
        raise ValueError("--from takes module:function")
    import sys

    if "" not in sys.path:
        sys.path.insert(0, "")
    obj = getattr(importlib.import_module(mod), fn)()
    tensors = dict(obj) if isinstance(obj, Mapping) else _collect(obj)
    return write_pack(tensors, out, shard_bytes)


def shard_name(i: int) -> str:
    """The file name of shard i: the only one a manifest may give it."""
    return f"shard-{i:05d}.safetensors"


def _check_manifest(man) -> None:
    """The parts of reflopd's manifest check (store/manifest.go) that decide
    which local bytes a push reads; reflopd checks the rest."""
    if not isinstance(man, dict) or man.get("format_version") != 1:
        raise ReflopError("not a TensorPack manifest of format_version 1")
    shards = man.get("shards")
    if not isinstance(shards, list) or not 1 <= len(shards) <= MAX_SHARDS:
        raise ReflopError(f"the manifest must list 1 to {MAX_SHARDS} shards")
    for i, sh in enumerate(shards):
        if not isinstance(sh, dict) or sh.get("file") != shard_name(i):
            raise ReflopError(f"the manifest must name shard {i} {shard_name(i)}")
        size = sh.get("size_bytes")
        if type(size) is not int or not 8 < size <= MAX_SHARD_BYTES:
            raise ReflopError(f"the manifest gives shard {i} a bad size")
        if not isinstance(sh.get("sha256"), str) or not SHA256_RE.fullmatch(sh["sha256"]):
            raise ReflopError(f"the manifest gives shard {i} a bad sha256")


def read_manifest(pack: str | os.PathLike) -> tuple[bytes, dict]:
    """The bytes and the content of a pack's manifest.json. Raises ReflopError
    for one that names a file other than the pack's own shards, or that is
    not a regular file (ADR-192)."""
    p = Path(pack) / "manifest.json"
    with open_regular(p) as f:
        raw = f.read(MAX_MANIFEST + 1)
    if len(raw) > MAX_MANIFEST:
        raise ReflopError(f"{p} is larger than {MAX_MANIFEST} bytes")
    try:
        man = json.loads(raw)
    except (ValueError, RecursionError) as e:
        raise ReflopError(f"{p} is not JSON: {type(e).__name__}") from None
    try:
        _check_manifest(man)
    except ReflopError as e:
        raise ReflopError(f"{p}: {e}") from None
    return raw, man
