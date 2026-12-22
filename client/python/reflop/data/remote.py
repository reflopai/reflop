# SPDX-License-Identifier: Apache-2.0
"""Server-resident datasets: per training step only batch indices cross the
wire (PLAN.md §10.1, §16.2)."""

from __future__ import annotations

import os

import torch

from .. import session as _session
from .._pb import compute_pb2 as cpb
from .._pb import data_pb2 as dpb
from ..connection import server_meta
from ..errors import ReflopError, sanitize
from .tensorpack import NAME_RE

# Of this machine's memory, what a shuffled epoch's index permutation may take.
SHUFFLE_MEMORY_SHARE = 4


def _host_memory() -> int:
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def _metas(info: dpb.DatasetInfo) -> dict[str, torch.Tensor]:
    """A meta tensor for each tensor the server lists in a dataset. Raises
    ReflopError for a listing no TensorPack can have (ADR-192)."""
    out: dict[str, torch.Tensor] = {}
    for t in info.tensors:
        if not NAME_RE.fullmatch(t.name) or t.name in out:
            raise ReflopError("the server listed a dataset with a bad or repeated tensor name")
        dt, shape, _ = server_meta(t.meta)
        if not shape or shape[0] != info.num_samples:
            raise ReflopError(f"the server listed a dataset of {info.num_samples} samples whose tensor {t.name!r} "
                              f"has the shape {list(shape)}")
        try:
            out[t.name] = torch.empty(shape, dtype=dt, device="meta")
        except RuntimeError:  # more elements than PyTorch can count
            raise ReflopError(f"the server listed a dataset whose tensor {t.name!r} is too large") from None
    if not out:
        raise ReflopError("the server listed a dataset without tensors")
    return out


class RemoteDataset:
    def __init__(self, name: str, device=None) -> None:
        self.sess = _session.current() if device is None else _session.of_device(device)
        lst = self.sess.conn.call(cpb.Envelope(list_datasets=dpb.ListDatasets()), timeout=60).dataset_list
        found = [d for d in lst.datasets if d.name == name]
        if not found:
            names = ", ".join(sanitize(d.name, 64) for d in lst.datasets) or "none"
            raise KeyError(f"no dataset named {name!r} on the server (have: {names}); push it with `reflop data push`")
        self.info = found[0]
        self.name = name
        self.id = self.info.dataset_id
        self.num_samples = int(self.info.num_samples)
        self._tensors = {k: self._handle_tensor(k, meta) for k, meta in _metas(self.info).items()}

    def _handle_tensor(self, name: str, meta: torch.Tensor):
        from ..tensor import RemoteTensor, Storage

        v = self.sess.dataset_value(self.id, name, meta)
        st = Storage(self.sess, meta, None)
        st.value = v  # datasets are inputs only; never written, never outputs
        t = RemoteTensor(meta, st)
        t._rf_dataset = True
        return t

    def __len__(self) -> int:
        return self.num_samples

    @property
    def tensors(self) -> list[str]:
        return list(self._tensors)

    def batch(self, indices) -> dict[str, torch.Tensor]:
        """Gather rows on the server. `indices` is a CPU (or reflop) int tensor."""
        from ..natives import op
        from ..tensor import RemoteTensor, Storage

        if not isinstance(indices, torch.Tensor):
            indices = torch.as_tensor(indices, dtype=torch.int64)
        if indices.dtype not in (torch.int32, torch.int64):
            indices = indices.to(torch.int64)
        if not isinstance(indices, RemoteTensor) and indices.dim() > 0:
            # One shared input for every gather: the indices cross the wire once.
            v = self.sess.cpu_value(indices)
            st = Storage(self.sess, v.meta, None)
            st.value = v
            indices = RemoteTensor(v.meta, st)
        g = op("dataset_gather")
        return {k: g(t, indices) for k, t in self._tensors.items()}

    def loader(self, batch_size: int, shuffle: bool = True, seed: int = 0, drop_last: bool = True, epochs: int = 1):
        """Yield batches (dicts of RemoteTensors). Index permutations are made
        on the client and sent inline: ~8 bytes per sample per step."""
        g = torch.Generator().manual_seed(seed)
        n = self.num_samples
        if shuffle and 8 * n > _host_memory() // SHUFFLE_MEMORY_SHARE:
            # n is the server's word until a batch arrives (ADR-192).
            raise ReflopError(f"shuffling {n} samples takes {8 * n / 2**30:.1f} GiB of indices, more than a quarter of "
                              "this machine's memory; use shuffle=False, or draw indices yourself with batch()")
        for _epoch in range(epochs):
            order = torch.randperm(n, generator=g) if shuffle else None
            stop = n - (n % batch_size) if drop_last else n
            for i in range(0, stop, batch_size):
                yield self.batch(torch.arange(i, min(i + batch_size, n)) if order is None else order[i:i + batch_size])
