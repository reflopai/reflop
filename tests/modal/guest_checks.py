# SPDX-License-Identifier: Apache-2.0
"""Guest-side checks that are about sessions and errors, not numerics.

Runs in the throwaway client venv against the paired reflopd, one check per
invocation, and prints one JSON object per case on stdout:

  python guest_checks.py errors      # refusals and failures leave the session usable
  python guest_checks.py fallback    # "auto" placement runs an unsupported op on the client CPU
  python guest_checks.py reopen      # open, compute, close, five times
  python guest_checks.py connect     # one session, prints where it ran
  python guest_checks.py hold --seconds N --ready FILE
                                     # keeps a session busy; reports how it ended
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
import warnings

import reflop
import torch


def emit(case: str, status: str, detail: str, **data) -> None:
    print(json.dumps({"id": case, "status": status, "detail": detail[:2000], **data}, default=str), flush=True)


def usable(dev) -> str | None:
    """None if the session still computes correctly, else what went wrong."""
    try:
        a = torch.arange(6.0).reshape(2, 3)
        got = (a.to(dev) @ a.t().to(dev)).cpu()
        return None if torch.equal(got, a @ a.t()) else f"wrong result {got.tolist()}"
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


def expect_raise(case: str, dev, fn, want: tuple[type, ...], note: str = "") -> None:
    t = time.time()
    try:
        r = fn()
        if isinstance(r, torch.Tensor):
            r = r.cpu()
        reflop.synchronize()
        emit(case, "fail", f"no error raised{note}; got {r!r}"[:500])
        return
    except want as e:
        err = f"{type(e).__name__}: {e}"
        ok = True
    except Exception as e:  # noqa: BLE001
        err = f"unexpected {type(e).__name__}: {e}"
        ok = False
    after = usable(dev)
    if after:
        emit(case, "fail", f"{err}; session unusable afterwards: {after}", seconds=round(time.time() - t, 2))
    else:
        emit(case, "pass" if ok else "fail", f"{err}; session still usable", seconds=round(time.time() - t, 2))


def check_errors(_args) -> None:
    dev = reflop.device(allow_local_fallback=False)
    x = torch.arange(10.0).to(dev)
    i = torch.arange(10).to(dev)
    expect_raise("unsupported_op_no_fallback", dev, lambda: torch.gcd(i, i),  # gcd: not in the opset
                 (reflop.UnsupportedOperatorError,))
    expect_raise("index_out_of_bounds", dev, lambda: x[torch.tensor([3, 100]).to(dev)],
                 (reflop.ReflopRemoteError, IndexError, reflop.ReflopError))
    expect_raise("gather_out_of_bounds", dev, lambda: x.gather(0, torch.tensor([-50]).to(dev)),
                 (reflop.ReflopRemoteError, IndexError, reflop.ReflopError))
    expect_raise("embedding_out_of_bounds", dev,
                 lambda: torch.nn.functional.embedding(torch.tensor([0, 9]).to(dev), torch.ones(4, 2).to(dev)),
                 (reflop.ReflopRemoteError, IndexError, reflop.ReflopError))
    # Far more than any GPU has: must be refused (quota, rail or CUDA OOM), never crash the worker.
    expect_raise("oversized_allocation", dev, lambda: torch.empty(1 << 40, device=dev).fill_(1).sum(),
                 (reflop.OutOfMemoryError, reflop.ReflopRemoteError, reflop.ReflopError))
    # A real CUDA OOM: allocations that pass validation but exceed free memory together.
    def grow():
        held = []
        for _ in range(4096):
            held.append(torch.ones(1 << 28, device=dev))   # 1 GiB each
            held[-1].sum().item()
        return None
    expect_raise("cuda_oom_by_growth", dev, grow, (reflop.OutOfMemoryError, reflop.ReflopRemoteError),
                 note=" after 4 TiB of allocations")
    # A CPU generator on a reflop op is refused as PyTorch refuses it on CUDA;
    # torch.Generator(device=dev) is the session's own (ADR-171).
    expect_raise("cpu_generator_on_device", dev, lambda: torch.randn(2, device=dev, generator=torch.Generator()),
                 (RuntimeError,))
    expect_raise("unsupported_dtype_complex32", dev, lambda: torch.zeros(4, dtype=torch.complex32).to(dev),
                 (reflop.ReflopError, TypeError, RuntimeError, NotImplementedError))
    expect_raise("binary_cross_entropy_out_of_range", dev,
                 lambda: torch.nn.functional.binary_cross_entropy(torch.full((3,), 2.0).to(dev),
                                                                  torch.ones(3).to(dev)),
                 (reflop.ReflopRemoteError, reflop.ReflopError, RuntimeError))
    with reflop.placement("remote"):
        expect_raise("placement_remote_refuses", dev, lambda: torch.gcd(i, i),
                     (reflop.UnsupportedOperatorError,))
    try:
        reflop.close()
        emit("close_after_errors", "pass", "reflop.close() after the errors")
    except Exception as e:  # noqa: BLE001
        emit("close_after_errors", "fail", f"{type(e).__name__}: {e}")


def check_fallback(_args) -> None:
    dev = reflop.device()
    x, y = torch.arange(50), torch.full((50,), 12)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        got = torch.gcd(x.to(dev), y.to(dev)).cpu()
    warned = any("client CPU" in str(m.message) for m in w)
    want = torch.gcd(x, y)
    ok = torch.equal(got, want) and warned
    emit("auto_placement_fallback", "pass" if ok else "fail",
         f"gcd ran on the client CPU, warned={warned}, equal={torch.equal(got, want)}")
    reflop.close()


def check_reopen(args) -> None:
    times = []
    for i in range(args.times):
        t = time.time()
        try:
            dev = reflop.device()
            bad = usable(dev)
            reflop.close()
        except Exception as e:  # noqa: BLE001
            bad = f"{type(e).__name__}: {e}"
        times.append(round(time.time() - t, 2))
        if bad:
            emit("reopen_sessions", "fail", f"round {i}: {bad}", seconds=times)
            return
    emit("reopen_sessions", "pass", f"{args.times} open/compute/close rounds", seconds=times)


def check_connect(_args) -> None:
    t = time.time()
    try:
        dev = reflop.device(allow_local_fallback=False)
    except reflop.ReflopError as e:
        # Refused (quota, revoked key): the driver decides whether a refusal was expected.
        emit("connect", "fail", f"refused: {type(e).__name__}: {e}", seconds=round(time.time() - t, 2))
        return
    bad = usable(dev)
    reflop.synchronize()
    u = reflop.usage()
    reflop.close()
    emit("connect", "fail" if bad else "pass", bad or f"by_device {u.get('by_device')}",
         seconds=round(time.time() - t, 2))


def check_hold(args) -> None:
    """Keep a session alive and busy; end with how it stopped (deadline, or the error that ended it)."""
    dev = reflop.device(allow_local_fallback=False)
    w = torch.randn(256, 256).to(dev)
    acc = torch.zeros(256, 256).to(dev)
    acc.add_(w @ w).sum().item()
    with open(args.ready, "w") as f:
        f.write("ready")
    n, t0 = 0, time.time()
    errors: list[str] = []
    while time.time() - t0 < args.seconds:
        try:
            acc.add_(w @ w)
            acc.sum().item()
            n += 1
            if errors:   # the old tensors answered again after an error: record it, the driver decides
                emit("hold", "recovered", f"ops succeeded after {errors}", ops=n, error_type="",
                     errors=errors, seconds=round(time.time() - t0, 1))
                return
        except Exception as e:  # noqa: BLE001
            errors.append(f"{type(e).__name__}: {str(e)[:200]}")
            # Keep going until the session is reported lost, so a restart shows what the Guest finally sees.
            if isinstance(e, reflop.SessionLostError) or not isinstance(e, reflop.ReflopError) or len(errors) > 60:
                emit("hold", "ended", errors[-1], ops=n, error_type=type(e).__name__, errors=errors[-8:],
                     n_errors=len(errors), seconds=round(time.time() - t0, 1))
                return
            time.sleep(2)
            continue
        time.sleep(args.interval)
    emit("hold", "deadline", "session alive until the deadline", ops=n, seconds=round(time.time() - t0, 1))
    reflop.close()


def check_multi(_args) -> None:
    """Sessions on two GPUs of one reflopd from one process (servers "gpu0" and "gpu1")."""
    a = torch.randn(512, 512)
    want = a @ a
    try:
        d0 = reflop.device(0, server="gpu0", allow_local_fallback=False)
        d1 = reflop.device(1, server="gpu1", allow_local_fallback=False)
        r0 = (a.to(d0) @ a.to(d0)).cpu()
        r1 = (a.to(d1) @ a.to(d1)).cpu()
        ok = torch.allclose(r0, want, rtol=1e-3, atol=1e-2) and torch.allclose(r1, want, rtol=1e-3, atol=1e-2)
        # Each card has its own pairing and identity, so each server reports only its own card.
        by = {name: reflop.usage(name).get("by_device") or {} for name in ("gpu0", "gpu1")}
        cards = all(any(k.startswith(f"cuda:{i} ") for k in by[f"gpu{i}"]) for i in (0, 1))
        emit("two_gpus_one_process", "pass" if ok and cards else "fail",
             f"results match CPU: {ok}; by_device per server {by}")
    except Exception as e:  # noqa: BLE001
        emit("two_gpus_one_process", "fail", f"{type(e).__name__}: {e}")
        return
    try:
        x = a.to(d0) * 2
        y = x.to(d1) + 1
        got = y.cpu()
        emit("transfer_between_gpus", "pass" if torch.allclose(got, a * 2 + 1) else "fail",
             f"gpu0 -> gpu1 tensor .to(): equal={torch.allclose(got, a * 2 + 1)}")
    except Exception as e:  # noqa: BLE001
        emit("transfer_between_gpus", "xfail" if isinstance(e, reflop.ReflopError) else "fail",
             f"{type(e).__name__}: {e}", category="unsupported" if isinstance(e, reflop.ReflopError) else "reflop")
    reflop.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("check", choices=["errors", "fallback", "reopen", "connect", "hold", "multi"])
    p.add_argument("--times", type=int, default=5)
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--interval", type=float, default=0.5)
    p.add_argument("--ready", default="/dev/null")
    a = p.parse_args()
    globals()[f"check_{a.check}"](a)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        emit("crash", "fail", f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
        sys.exit(1)
