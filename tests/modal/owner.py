# SPDX-License-Identifier: Apache-2.0
"""The Owner side: one Modal Sandbox running reflopd, driven through `Sandbox.exec`.

Every command runs as the unprivileged `owner` user with REFLOP_HOME set, so
the daemon, its runtime and its state stay under /home/owner/reflop in the
Sandbox's own filesystem and vanish with it.
"""

from __future__ import annotations

import json
import re
import shlex
import time

import modal
from image import OWNER_HOME, REFLOP_HOME

PORT = 7460
LOG = "/tmp/reflopd.log"
INVITE_RE = re.compile(r"reflop1-[a-z2-7]+")


class Owner:
    def __init__(self, sb: modal.Sandbox, weak_isolation: bool):
        self.sb = sb
        self.weak = weak_isolation
        self.daemon = None
        self.tunnel: tuple[str, int] | None = None

    def sh(self, cmd: str, timeout: int = 300) -> dict:
        """Run a shell command as `owner`; never raises on a non-zero exit."""
        t = time.time()
        p = self.sb.exec("runuser", "-u", "owner", "--", "env", f"HOME={OWNER_HOME}", f"REFLOP_HOME={REFLOP_HOME}",
                         "REFLOP_NO_SCOPE=1", "REFLOP_NO_KEYCHAIN=1", "bash", "-c", cmd, timeout=timeout)
        rc = p.wait()
        return {"cmd": cmd, "rc": rc, "out": p.stdout.read(), "err": p.stderr.read(),
                "seconds": round(time.time() - t, 2)}

    def info(self) -> dict:
        r = self.sh("python3 /opt/reflop-modal/owner_info.py", timeout=600)
        try:
            return json.loads(r["out"].strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"error": r}

    def up_flags(self) -> str:
        return "--accept-weak-isolation" if self.weak else ""

    def start(self, wait: int = 600, extra: str = "") -> dict:
        """`reflopd up --foreground` in the background; returns once it listens (or failed)."""
        cmd = (f"reflopd up --foreground --no-service {self.up_flags()} {extra} --listen 0.0.0.0:{PORT} "
               f">>{LOG} 2>&1")
        self.sh(f"echo '=== start {time.strftime('%H:%M:%S')}' >> {LOG}")
        self.daemon = self.sb.exec("runuser", "-u", "owner", "--", "env", f"HOME={OWNER_HOME}",
                                   f"REFLOP_HOME={REFLOP_HOME}", "REFLOP_NO_SCOPE=1", "bash", "-c", cmd)
        t = time.time()
        while time.time() - t < wait:
            log = self.log()
            tail = log.rsplit("=== start", 1)[-1]
            if re.search(rf"listening on \S+:{PORT} ", tail):
                return {"ok": True, "seconds": round(time.time() - t, 1), "log": tail[-6000:]}
            if self.daemon.poll() is not None:
                return {"ok": False, "seconds": round(time.time() - t, 1), "rc": self.daemon.returncode,
                        "log": tail[-6000:]}
            time.sleep(2)
        return {"ok": False, "seconds": wait, "log": self.log()[-6000:], "error": "timeout"}

    def stop(self) -> dict:
        r = self.sh("reflopd stop", timeout=120)
        if self.daemon is not None:
            t = time.time()
            while self.daemon.poll() is None and time.time() - t < 60:
                time.sleep(1)
            r["daemon_exited"] = self.daemon.poll() is not None
        return r

    def log(self) -> str:
        p = self.sb.exec("cat", LOG, timeout=60)
        p.wait()
        return p.stdout.read()

    def address(self) -> str:
        if self.tunnel is None:
            t = self.sb.tunnels(timeout=120)[PORT]
            self.tunnel = t.tcp_socket
        return f"{self.tunnel[0]}:{self.tunnel[1]}"

    def invite(self, name: str, expires: str = "2h", address: str | None = None) -> tuple[str | None, dict]:
        r = self.sh(f"reflopd invite --name {shlex.quote(name)} --address {shlex.quote(address or self.address())} "
                    f"--expires {expires}")
        m = INVITE_RE.search(r["out"] + r["err"])
        return (m.group(0) if m else None), r

    def status(self) -> dict:
        r = self.sh("reflopd status --json")
        try:
            return json.loads(r["out"])
        except ValueError:
            return {"error": r}
