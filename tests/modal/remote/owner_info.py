# SPDX-License-Identifier: Apache-2.0
"""Facts about the Owner container, printed as one JSON object.

Runs inside the Modal Sandbox as the `owner` user with the image's Python. It
only reads: kernel, sandbox features (Landlock, seccomp, user namespaces,
cgroups), the GPU through nvidia-smi and through the runtime's own PyTorch,
and reflopd's version, doctor and GPU list.
"""

from __future__ import annotations

import ctypes
import glob
import json
import os
import platform
import subprocess

REFLOP_HOME = os.environ.get("REFLOP_HOME", "/home/owner/reflop")


def run(*cmd: str, timeout: float = 120) -> dict:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"rc": p.returncode, "out": p.stdout[-8000:], "err": p.stderr[-4000:]}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"rc": None, "out": "", "err": repr(e)}


def landlock_abi() -> int | str:
    libc = ctypes.CDLL(None, use_errno=True)
    nr = {"x86_64": 444, "aarch64": 444}.get(platform.machine(), 444)
    r = libc.syscall(nr, None, 0, 1)        # LANDLOCK_CREATE_RULESET_VERSION
    if r < 0:
        return f"unavailable (errno {os.strerror(ctypes.get_errno())})"
    return r


def status_field(name: str) -> str | None:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(name + ":"):
                return line.split(":", 1)[1].strip()
    return None


def torch_info() -> dict:
    py = sorted(glob.glob(f"{REFLOP_HOME}/runtime/*/python/bin/python3"))
    if not py:
        return {"error": "no runtime installed"}
    code = r"""
import json, torch
d = {"torch": torch.__version__, "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    d.update(device=p.name, capability=".".join(map(str, torch.cuda.get_device_capability(0))),
             total_memory_gib=round(p.total_memory / 2**30, 2), bf16=torch.cuda.is_bf16_supported(),
             cudnn=torch.backends.cudnn.version(), arch_list=torch.cuda.get_arch_list())
print(json.dumps(d))
"""
    r = run(py[0], "-c", code, timeout=300)
    try:
        return {"python": py[0], **json.loads(r["out"].strip().splitlines()[-1])}
    except (ValueError, IndexError):
        return {"python": py[0], "error": r}


def main() -> None:
    info = {
        "uname": platform.uname()._asdict(),
        "proc_version": open("/proc/version").read().strip(),
        "uid": os.getuid(),
        "landlock_abi": landlock_abi(),
        "seccomp_mode": status_field("Seccomp"),
        "no_new_privs": status_field("NoNewPrivs"),
        "userns": run("unshare", "--user", "--map-root-user", "true"),
        "cgroup": open("/proc/self/cgroup").read().strip(),
        "cgroup_fs": run("stat", "-f", "-c", "%T", "/sys/fs/cgroup")["out"].strip(),
        "cgroup_controllers": run("cat", "/sys/fs/cgroup/cgroup.controllers")["out"].strip(),
        "nproc": os.cpu_count(),
        "mem_total": status_field("VmRSS"),
        "nvidia_smi": run("nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap,uuid",
                          "--format=csv,noheader"),
        "reflopd_version": run("reflopd", "version")["out"].strip(),
        "runtime_list": run("reflopd", "runtime", "list")["out"].strip(),
        "gpu_list": run("reflopd", "gpu", "list"),
        "doctor": run("reflopd", "doctor"),
        "torch": torch_info(),
    }
    with open("/proc/meminfo") as f:
        info["mem_total"] = f.readline().split(":", 1)[1].strip()
    print(json.dumps(info))


if __name__ == "__main__":
    main()
