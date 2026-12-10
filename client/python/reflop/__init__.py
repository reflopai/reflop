# SPDX-License-Identifier: Apache-2.0
"""reFLOP client: use a remote GPU as a calculator.

    import reflop
    dev = reflop.device()
    model.to(dev)

Your program runs on this machine. Only tensor math (as operator graphs)
and tensor data go to the server.
"""

from .api import (
    checkpoint_state,
    checkpoint_tag,
    close,
    delete_snapshot,
    device,
    fetch,
    fetch_async,
    load,
    numerics,
    placement,
    recover,
    resume,
    save,
    seed,
    snapshots,
    stats,
    step_boundary,
    synchronize,
    trace_syncs,
    usage,
)
from .capture import CaptureError, capture, gcapture
from .errors import OutOfMemoryError, ReflopError, ReflopRemoteError, SessionLostError
from .trace import UnsupportedOperatorError

__version__ = "0.8.0"

# Before any backward of the process can run (#38); see register_early.
from .device import register_early as _register_early  # noqa: E402

_register_early()

from ._tied import install as _install_tied  # noqa: E402

_install_tied()

from ._syncs import start_from_env as _trace_syncs_from_env  # noqa: E402

_trace_syncs_from_env()

__all__ = [
    "device", "numerics", "capture", "gcapture", "CaptureError", "fetch", "placement", "seed", "step_boundary", "synchronize", "fetch_async", "close", "stats", "usage",
    "trace_syncs", "save", "load", "snapshots", "delete_snapshot", "checkpoint_tag", "checkpoint_state", "recover", "resume",
    "ReflopError", "ReflopRemoteError", "OutOfMemoryError", "SessionLostError", "UnsupportedOperatorError",
    "dataset", "__version__",
]


def dataset(name: str, *, device=None):
    """A server-resident dataset uploaded with `reflop data push`."""
    from .data.remote import RemoteDataset

    return RemoteDataset(name, device=device)
