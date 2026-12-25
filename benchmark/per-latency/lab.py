# SPDX-License-Identifier: Apache-2.0
"""Shared plumbing for the per-latency sweep and the overhead breakdown.

Everything runs on this machine, against a throwaway reflopd started from this checkout's bin/reflopd (never
the Owner's live daemon):

  Daemon        a throwaway reflopd home whose runtime is hard-linked from the installed one, a throwaway client
                home paired with it (alias "lab"), started and stopped by the benchmark
  Proxy         delay_proxy.py between the Guest and that daemon, adding a fixed round-trip time
  guest_env()   the environment a Guest child needs to reach the daemon (directly or through the proxy)
  runtime_python()  the Python of the reflopd runtime: the same CPython and PyTorch the worker runs, used for
                the native baselines so both sides run the same PyTorch build
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
REPO = BENCH.parent
LIVE = BENCH / "live"                       # workloads.py lives here (shared with the live suite)
WORKER_SRC = REPO / "server" / "worker"
GUEST_PY = BENCH / ".venv" / "bin" / "python"
REFLOPD = Path(os.environ.get("LAB_REFLOPD", REPO / "bin" / "reflopd"))
LIVE_HOME = Path("~/.local/share/reflop").expanduser()
SCRATCH = Path(os.environ.get("LAB_SCRATCH") or tempfile.gettempdir())
ALIAS = "lab"
INVITE = re.compile(r"\b(reflop1-[a-z0-9]+)\b")


# ----------------------------------------------------------------------------- machine facts

def runtime_dirs() -> list[Path]:
    """The installed reflopd runtimes marked ready, oldest first."""
    root = LIVE_HOME / "runtime"
    ready = sorted((p for p in root.iterdir() if (p / "READY.json").exists()), key=lambda p: p.stat().st_mtime)
    if not ready:
        raise SystemExit(f"no ready reflopd runtime under {root}; run `reflopd up` once first")
    return ready


def runtime_dir() -> Path:
    """The newest ready runtime: the one this checkout's reflopd pins."""
    return runtime_dirs()[-1]


def runtime_python() -> Path:
    return runtime_dir() / "python" / "bin" / "python3"


def gpu_apps() -> list[str]:
    """Compute processes on the GPU right now (name and MiB)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def require_idle_gpu(force: bool = False) -> None:
    apps = gpu_apps()
    if apps and not force:
        raise SystemExit("the GPU is busy; stop these first or pass --force:\n  " + "\n  ".join(apps))


def machine_info() -> dict:
    """Versions and hardware; nothing that names the host, its user or its addresses."""
    info: dict = {"cpus": os.cpu_count()}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
        info["gpu"], info["driver"], info["gpu_memory"] = [s.strip() for s in q.split(",")]
    except (OSError, IndexError, subprocess.TimeoutExpired):
        pass
    with contextlib.suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        info["commit"] = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                                        capture_output=True, text=True).stdout.strip()
        info["dirty"] = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "client",
                                             "server", "pkg"], capture_output=True, text=True).stdout.strip())
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        info["reflopd"] = subprocess.run([str(REFLOPD), "version"], capture_output=True, text=True,
                                         timeout=30).stdout.split()[1]
    info["runtime"] = runtime_dir().name
    info["loadavg"] = os.getloadavg()
    return info


# ----------------------------------------------------------------------------- processes

def proc_cpu(pid: int) -> float:
    """CPU seconds one process has run, all threads (from schedstat: nanoseconds, not clock ticks)."""
    total = 0
    for task in Path(f"/proc/{pid}/task").glob("*"):
        with contextlib.suppress(OSError, ValueError, IndexError):
            total += int((task / "schedstat").read_text().split()[0])
    return total / 1e9


def descendants(pid: int) -> list[int]:
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        for task in Path(f"/proc/{p}/task").glob("*"):
            with contextlib.suppress(OSError):
                for c in (task / "children").read_text().split():
                    out.append(int(c))
                    todo.append(int(c))
    return out


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_port(port: int, timeout: float = 60) -> None:
    end = time.time() + timeout
    while time.time() < end:
        with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", port), timeout=1):
            return
        time.sleep(0.1)
    raise RuntimeError(f"nothing listens on 127.0.0.1:{port}")


def stop(p: subprocess.Popen, timeout: float = 20) -> None:
    """Stop a child started with start_new_session=True, and everything in its process group."""
    if p.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(p.pid, signal.SIGTERM)
    try:
        p.wait(timeout)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)
        p.wait(10)


def exit_on_sigterm() -> None:
    """Turn SIGTERM into SystemExit, so a stopped run still stops its daemon and removes the throwaway homes."""
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))


def remove_home(path: Path) -> None:
    """Delete a throwaway home. Its runtime files are hard links to the live runtime: only directories get a
    write bit (a file's mode is shared with the live copy)."""
    for d, dirs, _files in os.walk(path):
        for n in dirs:
            with contextlib.suppress(OSError):
                os.chmod(os.path.join(d, n), 0o700)
    with contextlib.suppress(OSError):
        os.chmod(path, 0o700)
    shutil.rmtree(path, ignore_errors=True)


# ----------------------------------------------------------------------------- the throwaway daemon

class Daemon:
    """A throwaway reflopd on 127.0.0.1:<port> with a client home paired to it.

    with Daemon() as d:
        env = d.guest_env()            # straight to the daemon
        env = d.guest_env(proxy_port)  # through a Proxy
    """

    def __init__(self, port: int | None = None, keep: bool = False) -> None:
        self.port = port or free_port()
        self.keep = keep
        self.root = Path(tempfile.mkdtemp(prefix="reflop-lab-", dir=SCRATCH))
        self.home = self.root / "home"
        self.client = self.root / "client"
        self.log = self.root / "reflopd.log"
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> Daemon:
        live = os.path.realpath(LIVE_HOME)
        if os.path.realpath(self.home).startswith(live):
            raise RuntimeError("refusing to use the live reflopd home")
        (self.home / "runtime").mkdir(parents=True)
        self.client.mkdir()
        # All of them: an older release's reflopd (../client-ab) pins an older runtime, and would download it.
        for rt in runtime_dirs():
            subprocess.run(["cp", "-al", str(rt), str(self.home / "runtime" / rt.name)], check=True)
        env = dict(os.environ, REFLOP_HOME=str(self.home))
        self.proc = subprocess.Popen([str(REFLOPD), "up", "--foreground", "--no-service", "--listen",
                                      f"127.0.0.1:{self.port}"], stdout=open(self.log, "w"),
                                     stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            invite = self._wait_invite()
            wait_port(self.port)
            r = subprocess.run([str(GUEST_PY.parent / "reflop"), "pair", invite, "--name", ALIAS],
                               env=self._client_env(), capture_output=True, text=True, timeout=120)
            if r.returncode != 0:
                raise RuntimeError(f"pairing failed: {r.stdout}{r.stderr}")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _wait_invite(self, timeout: float = 240) -> str:
        end = time.time() + timeout
        while time.time() < end:
            m = INVITE.search(self.log.read_text())
            if m:
                return m.group(1)
            if self.proc.poll() is not None:
                raise RuntimeError(f"reflopd exited: {self.log.read_text()[-2000:]}")
            time.sleep(0.5)
        raise RuntimeError("reflopd printed no invite")

    def _client_env(self) -> dict:
        env = dict(os.environ)
        env.update(REFLOP_CLIENT_HOME=str(self.client), REFLOP_NO_KEYCHAIN="1", REFLOP_SERVER=ALIAS,
                   PYTHONUNBUFFERED="1")
        return env

    def guest_env(self, port: int | None = None) -> dict:
        """Environment for a Guest child; port: reach the daemon through a proxy listening there."""
        self.point_at(port or self.port)
        env = self._client_env()
        env["LAB_DAEMON_PID"] = str(self.proc.pid)
        return env

    def point_at(self, port: int) -> None:
        """Rewrite the pairing's address (the TLS pin is the server key, not the address)."""
        p = self.client / "servers.json"
        d = json.loads(p.read_text())
        for group in ("servers", "gpu_pairings"):
            for e in d.get(group, {}).values():
                e["addresses"] = [f"127.0.0.1:{port}"]
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=2))
        os.chmod(tmp, 0o600)
        os.replace(tmp, p)

    def __exit__(self, *exc) -> None:
        if self.proc is not None:
            stop(self.proc)
        if not self.keep:
            remove_home(self.root)


class Proxy:
    """delay_proxy.py on a free port in front of 127.0.0.1:<target>, adding rtt_ms of round trip (and, with
    mbit, capping the bandwidth each way).

    control=True: the proxy also listens on self.control_port, and set() (or set_link() from another process)
    changes the link of open connections. bdp_window=True: the proxy's queue also holds the bytes in flight, so
    a long round trip does not cap the rate (delay_proxy.py --bdp-window)."""

    def __init__(self, target: int, rtt_ms: float, mbit: float = 0.0, control: bool = False,
                 bdp_window: bool = False) -> None:
        self.target, self.rtt_ms, self.mbit = target, rtt_ms, mbit
        self.port = free_port()
        self.control_port = free_port() if control else 0
        self.bdp_window = bdp_window
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> Proxy:
        cmd = [sys.executable, "-I", str(HERE / "delay_proxy.py"), "--listen", str(self.port), "--target",
               str(self.target), "--rtt-ms", str(self.rtt_ms), "--mbit", str(self.mbit)]
        if self.control_port:
            cmd += ["--control", str(self.control_port)]
        if self.bdp_window:
            cmd += ["--bdp-window"]
        self.proc = subprocess.Popen(cmd, start_new_session=True)
        wait_port(self.port)
        if self.control_port:
            wait_port(self.control_port)
        return self

    def set(self, rtt_ms: float, mbit: float) -> None:
        set_link(self.control_port, rtt_ms, mbit)
        self.rtt_ms, self.mbit = rtt_ms, mbit

    def __exit__(self, *exc) -> None:
        stop(self.proc)


def set_link(control_port: int, rtt_ms: float, mbit: float) -> None:
    """Change a running delay_proxy.py's link (started with --control); returns once it is set."""
    with socket.create_connection(("127.0.0.1", control_port), timeout=10) as s, s.makefile("rw") as f:
        f.write(f"{rtt_ms} {mbit}\n")
        f.flush()
        answer = f.readline().strip()
    if answer != "ok":
        raise RuntimeError(f"delay_proxy refused the link {rtt_ms} ms, {mbit} Mbit/s: {answer!r}")


def json_lines(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            with contextlib.suppress(json.JSONDecodeError):
                out.append(json.loads(line))
    return out


def run_child(cmd: list[str], env: dict | None, log: Path, timeout: float) -> list[dict]:
    """Run a child that prints JSON lines; keep its whole output in log; return the JSON lines."""
    t = time.time()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, cwd=str(HERE))
    with open(log, "a") as f:
        f.write(f"$ {' '.join(map(str, cmd))}  ({time.time() - t:.1f}s, exit {r.returncode})\n{r.stdout}\n{r.stderr}\n")
    rows = json_lines(r.stdout)
    if r.returncode != 0:
        print(f"  child exited {r.returncode}: {r.stderr.strip().splitlines()[-1:] or ''}", flush=True)
    return rows
