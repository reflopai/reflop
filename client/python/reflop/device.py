# SPDX-License-Identifier: Apache-2.0
"""The `reflop` PyTorch device.

PyTorch's PrivateUse1 dispatch key is renamed to "reflop" and set up as a
Python backend, so `torch.device("reflop")`, `model.to("reflop")`,
`torch.randn(..., device="reflop")` and `torch.autocast("reflop")` work.
No CUDA is needed on the client: tensors on this device are RemoteTensor
wrappers whose data lives on the server.
"""

from __future__ import annotations

import re
import threading

import torch

from .errors import ReflopError

BACKEND = "reflop"
_lock = threading.Lock()
_registered = False

# The oldest PyTorch the client works with: the Python backend setup below
# (`_setup_privateuseone_for_python_backend`) first appears in 2.10 (GH#337).
# Keep pyproject.toml's `torch>=` and the docs in step (test_torch_floor.py).
MIN_TORCH = (2, 10)


def torch_version() -> tuple[int, int]:
    """(major, minor) of the imported PyTorch; "2.10.0a0+git…" is (2, 10)."""
    m = re.match(r"(\d+)\.(\d+)", torch.__version__)
    if m is None:
        raise ReflopError(f"cannot read the PyTorch version {torch.__version__!r}")
    return int(m[1]), int(m[2])


def torch_supported() -> bool:
    return torch_version() >= MIN_TORCH


def _check_torch() -> None:
    if not torch_supported():
        need = ".".join(map(str, MIN_TORCH))
        raise ReflopError(
            f"reflop needs PyTorch {need} or newer; this is torch {torch.__version__}. "
            f'Upgrade it, e.g. `uv add "torch>={need}"` or `pip install -U "torch>={need}"`'
        )


class _BackendModule:
    """Module registered as `torch.reflop` (what PyTorch expects of a backend)."""

    @staticmethod
    def is_available() -> bool:
        from . import session

        return session.has_default()

    @staticmethod
    def device_count() -> int:
        from . import session

        return session.device_count()

    @staticmethod
    def current_device() -> int:
        return 0

    @staticmethod
    def get_amp_supported_dtype() -> list[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @staticmethod
    def _is_in_bad_fork() -> bool:
        return False

    @staticmethod
    def manual_seed(seed: int) -> None:
        # torch.manual_seed(n) also seeds the server session, so client code
        # that seeds for reproducibility keeps working.
        from . import session

        session.seed_if_open(seed)

    manual_seed_all = manual_seed

    @staticmethod
    def synchronize(device=None) -> None:
        from . import session

        session.synchronize()

    @staticmethod
    def is_initialized() -> bool:
        from . import session

        return session.has_default()


def register() -> None:
    """Register the backend once per process (idempotent)."""
    global _registered
    with _lock:
        if _registered:
            return
        _check_torch()
        name = torch._C._get_privateuse1_backend_name()
        if name not in ("privateuseone", BACKEND):
            raise RuntimeError(
                f"PrivateUse1 is already used by the '{name}' backend in this process; "
                "reflop cannot share it"
            )
        if name == "privateuseone":
            from torch.utils.backend_registration import _setup_privateuseone_for_python_backend

            _setup_privateuseone_for_python_backend(BACKEND, backend_module=_BackendModule())
        from . import (
            autocast,
            tensor,  # noqa: F401  registers factory kernels
        )

        tensor.register_backend_kernels()
        autocast.register()
        from . import _torch_compat

        _torch_compat.install()
        _registered = True


def _another_accelerator() -> bool:
    """Whether PyTorch sees a device of another accelerator (CUDA, MPS, ...),
    without initializing CUDA (NVML counts the visible GPUs in about 10 ms;
    torch.cuda.is_available() takes about 80)."""
    acc = torch.accelerator.current_accelerator(check_available=False)
    if acc is None:
        return False
    if acc.type == "cuda" and torch.version.hip is None:
        try:
            n = torch.cuda._device_count_nvml()
        except Exception:  # noqa: BLE001 - a private API; fall back to the full check
            n = -1
        if n >= 0:
            return n > 0
    if acc.type == "mps":
        return torch.backends.mps.is_available()
    return torch.accelerator.is_available()


def register_early() -> None:
    """Register at `import reflop` when no other accelerator has a device.

    PyTorch's autograd engine sizes its per-device queues once, at the first
    backward of the process, by the largest device count it sees. Without
    another accelerator that is 0 until this device is registered, so a CPU
    backward before `reflop.device()` left no queue for reflop:0 and every
    later reflop backward failed an internal assert (#38). With another
    accelerator its count already covers reflop:0, and registering would make
    reflop PyTorch's accelerator and break local CUDA backward (GH#55), so
    that waits for `reflop.device()` as before. A PrivateUse1 backend that is
    not reflop is left alone here; `reflop.device()` reports it. So is a
    PyTorch older than MIN_TORCH: the import succeeds, so `reflop doctor`
    and `reflop update` still run, and `reflop.device()` says which PyTorch
    it needs (GH#337)."""
    if _registered or torch._C._get_privateuse1_backend_name() not in ("privateuseone", BACKEND):
        return
    if not torch_supported():
        return
    if not _another_accelerator():
        register()


def torch_device(index: int = 0) -> torch.device:
    register()
    return torch.device(BACKEND, index)
