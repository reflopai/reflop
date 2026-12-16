# SPDX-License-Identifier: Apache-2.0
"""Child program for `reflop run` tests. Usage: run_probe.py <mode> [args]"""

import io
import json
import os
import signal
import sys
import time


def main():
    mode = sys.argv[1]
    if mode == "env":
        print(json.dumps({k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "PYTHONFAULTHANDLER", "REFLOP_DEBUG")}))
    elif mode == "exit":
        sys.exit(int(sys.argv[2]))
    elif mode == "signal":
        sig = getattr(signal, sys.argv[2])
        if sig not in (signal.SIGKILL, signal.SIGSTOP):
            signal.signal(sig, signal.SIG_DFL)
        os.kill(os.getpid(), sig)
        time.sleep(5)
    elif mode == "segv":
        import ctypes

        ctypes.string_at(0)
    elif mode == "sigterm":
        def h(*_):
            print("child got SIGTERM", flush=True)
            sys.exit(7)

        signal.signal(signal.SIGTERM, h)
        print("ready", flush=True)
        time.sleep(60)
    elif mode == "sigint":
        print("ready", flush=True)
        try:
            time.sleep(60)
        except KeyboardInterrupt:
            import traceback

            traceback.print_exc()
            print("child saw KeyboardInterrupt", flush=True)
            sys.exit(130)
    elif mode == "sleep":
        print(f"ready pid={os.getpid()}", flush=True)
        t = time.time()
        while time.time() - t < float(sys.argv[2]):
            time.sleep(0.1)
        print("done", flush=True)
    elif mode == "cuda_api":
        import torch

        res = {}
        probes = {
            "is_available": lambda: torch.cuda.is_available(),
            "device_count": lambda: torch.cuda.device_count(),
            "current_device": lambda: torch.cuda.current_device(),
            "get_device_name": lambda: torch.cuda.get_device_name(0),
            "set_device": lambda: torch.cuda.set_device(0),
            "default_device": lambda: _default_device(torch),
            "invalid_device": lambda: _invalid_device(torch),
            "manual_seed": lambda: torch.cuda.manual_seed(0),
            "manual_seed_all": lambda: torch.cuda.manual_seed_all(0),
            "synchronize": lambda: torch.cuda.synchronize(),
            "tensor_cuda": lambda: str(torch.ones(2).cuda().device),
            "to_cuda": lambda: str(torch.ones(2).to("cuda").device),
            "device_kw": lambda: str(torch.zeros(2, device="cuda").device),
            "device_obj": lambda: str(torch.zeros(2, device=torch.device("cuda:0")).device),
            "module_cuda": lambda: str(next(torch.nn.Linear(2, 2).cuda().parameters()).device),
            "is_cuda": lambda: torch.ones(2).cuda().is_cuda,
            "memory_allocated": lambda: torch.cuda.memory_allocated(),
            "max_memory_allocated": lambda: torch.cuda.max_memory_allocated(),
            "empty_cache": lambda: torch.cuda.empty_cache(),
            "get_device_properties": lambda: str(torch.cuda.get_device_properties(0))[:60],
            "checkpoint_placement": lambda: _load_cuda_checkpoint(torch),
            "dataloader_pinning": lambda: next(iter(torch.utils.data.DataLoader([torch.ones(1)], pin_memory=True))),
            "compile": lambda: _compile(torch),
            "rng_state": lambda: torch.cuda.get_rng_state(),
            "stream": lambda: str(torch.cuda.Stream()),
            "event_timing": lambda: _event_timing(torch),
            "amp_autocast_cuda_fp16": lambda: _autocast(torch, torch.float16),
            "amp_autocast_cuda_bf16": lambda: _autocast(torch, torch.bfloat16),
            "grad_scaler_cuda": lambda: str(torch.amp.GradScaler("cuda").get_scale()),
            "pin_memory": lambda: torch.ones(2).pin_memory().is_pinned(),
            "non_blocking": lambda: str(torch.ones(2).to("cuda", non_blocking=True).device),
            "cuda_graph": lambda: _cuda_graph(torch),
            "adam_step": lambda: _adam_step(torch),
            "legacy_tensor_type": lambda: str(torch.cuda.FloatTensor([1, 2]).device),
            "nvtx": lambda: torch.cuda.nvtx.range_push("probe") == torch.cuda.nvtx.range_pop(),
            "sync_debug_mode": lambda: _sync_debug_mode(torch),
            "cudnn_version": lambda: torch.backends.cudnn.version(),
            "comm_broadcast": lambda: _comm_broadcast(torch),
            "private_device_count": lambda: torch._C._cuda_getDeviceCount(),
            "allocator_backend": lambda: torch.cuda.get_allocator_backend(),
        }
        for k, f in probes.items():
            try:
                res[k] = {"ok": True, "value": repr(f())[:80]}
            except Exception as e:  # noqa: BLE001
                res[k] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:100]}"}
        print(json.dumps(res))


def _load_cuda_checkpoint(torch):
    checkpoint = io.BytesIO()
    torch.save(torch.ones(1), checkpoint)
    checkpoint.seek(0)
    return torch.load(checkpoint, map_location="cuda", weights_only=True)


def _compile(torch):
    m = torch.nn.Linear(2, 2).cuda()
    x = torch.ones(1, 2, device="cuda")
    return bool(torch.allclose(torch.compile(m)(x).cpu(), m(x).cpu()))


def _default_device(torch):
    old = torch.get_default_device()
    try:
        torch.set_default_device("cuda")
        return str(torch.ones(1).device)
    finally:
        torch.set_default_device(old)


def _invalid_device(torch):
    from reflop import ReflopError

    try:
        torch.empty(1, device="cuda:1")
    except ReflopError:
        return "rejected"
    raise AssertionError("cuda:1 was accepted")


def _event_timing(torch):
    side = torch.cuda.Stream()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    x = torch.randn(256, 256, device="cuda")
    with torch.cuda.stream(side):
        start.record()
        y = x @ x
        end.record()
    torch.cuda.current_stream().wait_stream(side)
    end.synchronize()
    return start.elapsed_time(end) > 0 and torch.allclose(y.cpu(), x.cpu() @ x.cpu(), atol=1e-3)


def _cuda_graph(torch):
    x = torch.ones(4, device="cuda")
    w = torch.zeros(4, device="cuda")
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = x * 2 + w
        w.add_(1)
    before = w.sum().item()
    x.fill_(3)
    g.replay()
    g.replay()
    return before == 0 and y.cpu().tolist() == [7.0] * 4 and w.sum().item() == 8


def _adam_step(torch):
    m = torch.nn.Linear(4, 2).cuda()
    with torch.no_grad():
        m.weight.fill_(1.0)
    opt = torch.optim.Adam(m.parameters(), lr=0.1)
    m(torch.ones(3, 4, device="cuda")).sum().backward()
    opt.step()
    # Adam's first step moves each weight by lr against its gradient's sign.
    return torch.allclose(m.weight.cpu(), torch.full((2, 4), 0.9), atol=1e-5)


def _comm_broadcast(torch):
    from torch.cuda import comm

    return str(comm.broadcast(torch.ones(2), [0])[0].device)


def _sync_debug_mode(torch):
    x = torch.ones(2, device="cuda")
    torch.cuda.set_sync_debug_mode("error")
    try:
        x.sum().item()
    except RuntimeError as e:
        return str(e)
    finally:
        torch.cuda.set_sync_debug_mode(0)
    raise AssertionError(".item() did not report a synchronization")


def _autocast(torch, dt):
    m = torch.nn.Linear(4, 4).cuda()
    with torch.autocast("cuda", dtype=dt):
        return str(m(torch.ones(1, 4).cuda()).dtype)


if __name__ == "__main__":
    main()
