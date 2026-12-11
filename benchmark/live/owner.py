# SPDX-License-Identifier: Apache-2.0
"""The Owner machine: reflopd commands, worker kills and native CUDA runs.

Guards (agreed with the human):
  * anything that pauses or restarts Guest work first waits until no *other* identity (not `guest`,
    not `e2e-*`) has a live session, and is skipped if that does not happen in time;
  * kills only target our own sessions or e2e-* identities; a worker is found by its session's full id, and in
    local mode only through E2E_OWNER_CGROUP (never the live reflopd's cgroup);
  * with E2E_LOCAL=1 the Guest side must use a throwaway client home whose pairings are all with the throwaway
    daemon (check_local_guest), so Guest load never reaches a live reflopd on this machine;
  * files run on the Owner go to a private directory made by `mktemp -d`, removed when the suite ends;
  * the Owner's pause state, auto-yield mode and checkpoint setting are saved before the first change
    (save_initial_state) and put back exactly in a `finally`, and only where they differ; quotas are
    cleared and e2e-* identities unpaired. `python -m live.owner cleanup` does all of it idempotently.
    A setting that cannot be read (auto-yield on reflopd <= 0.6.2) is never changed.

Configuration (nothing touches an Owner unless one of these is set):
  E2E_OWNER_SSH=<host>   drive the Owner over `ssh <host>` (an ~/.ssh/config alias works)
  E2E_LOCAL=1            the Owner is a throwaway reflopd on this machine, whose home is E2E_OWNER_HOME;
                         refused for the default home (~/.local/share/reflop), so a live daemon is never touched
  E2E_OWNER_BIN          with E2E_LOCAL=1, the directory of the reflopd to run (default: this checkout's bin/)
  E2E_OWNER_CGROUP       the delegated cgroup of the reflopd under test (default: the reflopd.service unit's; none
                         with E2E_LOCAL=1, so the cases that crash a worker through its cgroup skip)
  E2E_GUEST_IDENTITY     the default Guest's identity name on the Owner (default "guest")
  E2E_NO_OWNER=1         never touch the Owner (Owner suites skip)
"""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import re
import shlex
import subprocess
import sys
import time

from live.harness import LOGS, PREFIX, REPO, Skip

HOST = os.environ.get("E2E_OWNER_SSH", "")
LOCAL = os.environ.get("E2E_LOCAL") == "1"
OURS = (os.environ.get("E2E_GUEST_IDENTITY", "guest"),)   # the default Guest's identity on the Owner
# The worker cgroups: the user unit's by default. Local mode has no default: the live reflopd on this machine runs
# in that unit, and a throwaway daemon started by hand runs in no cgroup of its own.
_CG_DEFAULT = "" if LOCAL else "/sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/app.slice/reflopd.service"
PRE = ('export PATH="$HOME/.local/bin:$PATH" XDG_RUNTIME_DIR="/run/user/$(id -u)"; '
       f'CG="${{E2E_OWNER_CGROUP:-{_CG_DEFAULT}}}"; RH="${{REFLOP_HOME:-$HOME/.local/share/reflop}}"; ')
SESSION_ID = re.compile(r"[0-9a-f]{32}")   # a session's full id (16 bytes), which names its worker's cgroup leaf
STATE_FILE = LOGS / "owner_initial_state.json"
LOG = LOGS / "owner_commands.log"
NOT_RESTORED = "NOT RESTORED:"   # what restore() says about a setting it did not put back

_avail: bool | None = None


def guest_of(identity: str) -> str:
    """The Guest an identity belongs to: alice for alice@gpu-<uuid> or alice@gpu0 (one identity per GPU since reflopd 0.2.10)."""
    return identity.split("@", 1)[0]


def is_ours(identity: str) -> bool:
    """The default Guest's or a throwaway e2e-* identity, on any GPU."""
    g = guest_of(identity)
    return g in OURS or g.startswith(PREFIX + "-")


def local_home() -> str:
    """E2E_LOCAL's Owner home. Refuses the default reflopd home: local mode is for a throwaway daemon only."""
    home = os.environ.get("E2E_OWNER_HOME", "")
    default = os.path.realpath(os.path.expanduser("~/.local/share/reflop"))
    if not home or os.path.realpath(os.path.expanduser(home)) == default:
        raise RuntimeError("E2E_LOCAL=1 needs E2E_OWNER_HOME set to a throwaway reflopd home (not "
                           "~/.local/share/reflop); see benchmark/README.md")
    return os.path.realpath(os.path.expanduser(home))


def default_client_home() -> str:
    """The client home `reflop` uses without REFLOP_CLIENT_HOME (reflop.config.config_dir)."""
    base = os.environ.get("XDG_CONFIG_HOME")
    return os.path.realpath(os.path.join(base, "reflop") if base else os.path.expanduser("~/.config/reflop"))


def check_local_guest() -> None:
    """With E2E_LOCAL=1, refuse unless the Guest side talks only to the throwaway daemon: REFLOP_CLIENT_HOME must be
    set to a home other than the default one, and every pairing in it must pin the throwaway daemon's key. Otherwise
    a forgotten variable sends Guest suites (a14's GPU hog, a08's snapshot deletes, b04's soak) to whatever the
    default pairing is, which on the Owner's workstation can be the live reflopd. Raises RuntimeError."""
    if not LOCAL:
        return
    home = os.environ.get("REFLOP_CLIENT_HOME", "")
    if not home or os.path.realpath(os.path.expanduser(home)) == default_client_home():
        raise RuntimeError("E2E_LOCAL=1 needs REFLOP_CLIENT_HOME set to a throwaway client home paired with the "
                           "throwaway daemon (not the default one); see benchmark/README.md")
    from reflop.config import ClientConfig

    cfg = ClientConfig.load()
    try:
        selected = cfg.get(None).name
    except RuntimeError as e:
        raise RuntimeError(f"E2E_LOCAL=1: no pairing to test in REFLOP_CLIENT_HOME={home}: {e}") from None
    try:
        r = subprocess.run(_argv("reflopd status --json"), capture_output=True, text=True, timeout=30,
                           stdin=subprocess.DEVNULL)
        fp = json.loads(r.stdout)["fingerprint"] if r.returncode == 0 else ""
    except (subprocess.TimeoutExpired, ValueError, KeyError, TypeError):
        fp = ""
    if not re.fullmatch(r"[0-9a-f]{64}", fp or ""):
        raise RuntimeError(f"E2E_LOCAL=1: cannot read the key of the throwaway daemon in {local_home()} "
                           "(`reflopd status --json`); start it first")
    other = sorted(n for n, e in cfg.servers.items() if e.fingerprint.lower() != fp)
    if other:
        raise RuntimeError(f"E2E_LOCAL=1: pairings in REFLOP_CLIENT_HOME={home} that are not the throwaway daemon "
                           f"(key {fp[:16]}…): {', '.join(other)}" + (" (the one under test)" if selected in other
                                                                     else ""))


def _argv(cmd: str) -> list[str]:
    if LOCAL:
        # This checkout's reflopd (make build), not an installed one, when there is one.
        bindir = os.environ.get("E2E_OWNER_BIN") or str(REPO / "bin")
        path = f'export PATH={shlex.quote(bindir)}:"$PATH"; ' if os.path.exists(os.path.join(bindir, "reflopd")) else ""
        return ["bash", "-c", f"export REFLOP_HOME={shlex.quote(local_home())}; " + PRE + path + cmd]
    if not HOST:
        raise Skip("no Owner configured (set E2E_OWNER_SSH, or E2E_LOCAL=1 with E2E_OWNER_HOME)")
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15", HOST, PRE + cmd]


def where() -> str:
    return f"local reflopd ({os.environ.get('E2E_OWNER_HOME')})" if LOCAL else f"ssh {HOST or '(none)'}"


def _log(cmd: str, r: subprocess.CompletedProcess | None, dt: float):
    with open(LOG, "a") as f:
        f.write(f"--- {time.strftime('%H:%M:%S')} ({dt:.2f}s) $ {cmd}\n")
        if r is not None:
            f.write(f"rc={r.returncode}\n{r.stdout}{r.stderr}\n")


def run(cmd: str, timeout: float = 120, check: bool = False) -> subprocess.CompletedProcess:
    if os.environ.get("E2E_NO_OWNER") == "1":
        raise Skip("E2E_NO_OWNER=1")
    t = time.time()
    try:
        r = subprocess.run(_argv(cmd), capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        _log(cmd, None, time.time() - t)
        raise
    _log(cmd, r, time.time() - t)
    if check and r.returncode != 0:
        raise RuntimeError(f"owner: `{cmd}` exited {r.returncode}: {(r.stdout + r.stderr)[-800:]}")
    return r


def available() -> bool:
    global _avail
    if os.environ.get("E2E_NO_OWNER") == "1" or not (LOCAL or HOST):
        return False
    if _avail is None:
        try:
            _avail = run("reflopd version", timeout=30).returncode == 0
        except Exception:  # noqa: BLE001
            _avail = False
    return _avail


def need():
    if not available():
        raise Skip(f"no Owner access ({where()})")


def reflopd(*args, timeout=120, check=False) -> subprocess.CompletedProcess:
    return run("reflopd " + " ".join(shlex.quote(str(a)) for a in args), timeout=timeout, check=check)


def out(*args, **kw) -> str:
    r = reflopd(*args, **kw)
    return r.stdout + r.stderr


# ----------------------------------------------------------------------------- status parsing

def status_text() -> str:
    return out("status")


def sessions() -> list[dict]:
    """Parse the session table of `reflopd status`."""
    txt = status_text()
    lines = txt.splitlines()
    hdr = next((i for i, l in enumerate(lines) if l.startswith("SESSION")), None)
    if hdr is None:
        return []
    h = lines[hdr]
    cols = [(m.group(0), m.start()) for m in re.finditer(r"\S+", h)]
    rows = []
    for l in lines[hdr + 1:]:
        if not l.strip():
            break
        row = {}
        for j, (name, start) in enumerate(cols):
            end = cols[j + 1][1] if j + 1 < len(cols) else None
            row[name.lower()] = l[start:end].strip() if end else l[start:].strip()
        rows.append(row)
    return rows


def foreign_sessions() -> list[dict]:
    return [s for s in sessions() if not is_ours(s.get("identity", ""))]


def wait_quiet(max_wait: float = 600, poll: float = 15) -> None:
    """Wait until no other identity has a session; Skip if that does not happen in max_wait."""
    need()
    end = time.time() + max_wait
    while True:
        fs = foreign_sessions()
        if not fs:
            return
        if time.time() > end:
            raise Skip("other Guests are using the server: " + ", ".join(sorted({s['identity'] for s in fs})))
        print(f"owner: waiting for other Guests' sessions to end: {[s['identity'] for s in fs]}", file=sys.stderr,
              flush=True)
        time.sleep(poll)


def our_sessions(identity: str | None = None) -> list[dict]:
    return [s for s in sessions() if guest_of(s.get("identity", "")) == (identity or OURS[0])]


# ----------------------------------------------------------------------------- controls

def pause(now: bool = False) -> str:
    return out("pause", *(["--now"] if now else []), timeout=180)


def resume() -> str:
    return out("resume", timeout=180)


@contextlib.contextmanager
def paused(now: bool = False, quiet_wait: float = 600):
    wait_quiet(quiet_wait)
    try:
        yield pause(now)
    finally:
        resume()


def say(msg: str) -> str:
    return out("say", msg)


def kill(target: str) -> str:
    check_target(target)
    return out("kill", target, timeout=60)


def check_target(target: str):
    """Only our own identities, or a session id prefix (8 characters at least) that belongs to one of them."""
    if is_ours(target):
        return
    if len(target) < 8:
        raise RuntimeError(f"refusing to act on {target!r}: not one of our identities, and too short for a session id")
    ss = [s for s in sessions() if s.get("session", "").startswith(target[:8])]
    if not ss or any(not is_ours(s.get("identity", "")) for s in ss):
        raise RuntimeError(f"refusing to act on {target!r}: not one of our sessions")


def _session_id(session_hex: str) -> str:
    """The full session id, or RuntimeError: a worker's cgroup leaf is named by it, so anything shorter or empty
    could name another session's worker, or every worker."""
    sid = session_hex.strip().lower()
    if not SESSION_ID.fullmatch(sid):
        raise RuntimeError(f"refusing worker access for {session_hex!r}: not a full session id")
    return sid


def kill_worker(session_hex: str, sig: str = "KILL") -> str:
    """Kill the worker process of one of our sessions (a crash, as far as reflopd can tell)."""
    sid = _session_id(session_hex)
    check_target(sid)
    if not re.fullmatch(r"[A-Z0-9]+", sig):
        raise RuntimeError(f"bad signal {sig!r}")
    r = run(f'[ -n "$CG" ] || {{ echo "no worker cgroup"; exit 0; }}; '
            f'P=$(cat "$CG"/workers/{sid}/cgroup.procs 2>/dev/null); echo "pids: $P"; '
            f'[ -n "$P" ] && kill -{sig} $P; echo rc=$?')
    return r.stdout + r.stderr


def worker_pids(session_hex: str) -> list[int]:
    """The worker processes of one session; none when no worker cgroup is known (local mode by default)."""
    sid = _session_id(session_hex)
    r = run(f'[ -n "$CG" ] && cat "$CG"/workers/{sid}/cgroup.procs 2>/dev/null')
    return [int(x) for x in r.stdout.split()]


def paused_state() -> bool:
    """Whether sharing is paused (`reflopd pause`); not auto-yield, which comes and goes on its own."""
    return bool(json.loads(reflopd("status", "--json", check=True).stdout)["paused"])


def checkpoints_state() -> dict:
    """on, and the disk interval (None when the output has none we know): `reflopd checkpoints` prints
    "checkpoints on: one every 1m0s kept in RAM, written to disk every 30m0s", "checkpoints off (when on: ...)", or
    with RAM checkpoints off "checkpoints on: one every 30m0s, written to disk (RAM checkpoints off)"."""
    t = out("checkpoints")
    st = re.search(r"^checkpoints (on|off)\b", t, re.M)
    m = (re.search(r"written to disk every (\S+?)\)?$", t, re.M)
         or re.search(r"one every (\S+?), written to disk \(RAM checkpoints off\)", t))
    return {"on": bool(st) and st.group(1) == "on", "interval": m.group(1) if m else None, "text": t.strip()}


def checkpoints(on: bool, interval: str | None = None) -> str:
    args = ["checkpoints", "on" if on else "off"]
    if on and interval:
        args += ["--interval", interval]
    return out(*args)


def yield_mode(mode: str) -> str:
    """mode: 'auto', 'auto-suspend' or 'off'."""
    args = {"auto": ["--auto"], "auto-suspend": ["--auto", "--suspend"], "off": ["--off"]}[mode]
    r = reflopd("yield", *args, check=True)
    return r.stdout + r.stderr


def yield_state() -> str | None:
    """'off', 'auto' or 'auto-suspend'; None when this reflopd cannot say (before `reflopd yield` showed it)."""
    r = reflopd("yield")
    m = re.match(r"auto-yield (on|off)( \(suspending)?", r.stdout.strip()) if r.returncode == 0 else None
    if not m:
        return None
    return "off" if m.group(1) == "off" else "auto-suspend" if m.group(2) else "auto"


def need_yield_state() -> str:
    """The Owner's auto-yield mode, or Skip: the suite never changes a setting it cannot put back."""
    y = yield_state()
    if y is None:
        raise Skip("this reflopd cannot show its auto-yield mode (`reflopd yield`), so the suite will not change it")
    return y


def quota_set(name: str, **kw) -> str:
    check_target(name)
    args = ["quota", "set", name]
    for k, v in kw.items():
        args += ["--" + k.replace("_", "-"), str(v)]
    return out(*args)


def quota_clear(name: str) -> str:
    check_target(name)
    return out("quota", "clear", name)


def invite(name: str, expires: str = "2h") -> str:
    if not name.startswith(PREFIX + "-"):
        raise RuntimeError("test identities must start with e2e-")
    t = out("invite", "--name", name, "--expires", expires)
    m = re.search(r"reflop1-[A-Za-z0-9_\-.~+=/]+", t)
    if not m:
        raise RuntimeError(f"no invite code in: {t[-600:]}")
    return m.group(0)


def users() -> str:
    return out("users")


def _identity_gpus(name: str) -> list[str]:
    """--gpu values for the GPUs `name` is paired with (reflopd >= 0.2.10 scopes invites to a GPU); [""] for a
    host-wide pairing. `reflopd users` shows gpu0 since ADR-101 and the GPU's UUID before; --gpu takes both."""
    gpus = [m.group(1) or "" for m in re.finditer(rf"^{re.escape(name)}\s+(gpu\d+|gpu-[0-9a-f-]+)?", users(), re.M)]
    return gpus or [""]


def unpair(name: str) -> str:
    if not name.startswith(PREFIX + "-"):
        raise RuntimeError("refusing to unpair a non-test identity")
    res = []
    for gpu in _identity_gpus(name):
        res.append(out("unpair", name, *(["--gpu", gpu] if gpu else []), "--yes", timeout=120))
    return "\n".join(res)


def usage_json(name: str | None = None) -> dict:
    t = reflopd("usage", *([name] if name else []), "--json").stdout
    return json.loads(t)


def guest_usage(identity: str | None = None) -> dict:
    """Usage of one identity: `identity` as stored or as reflopd shows it (alice@gpu0), else the default Guest's
    (whichever GPU it is paired with). Since ADR-101 `usage --json` keys identities by id and gives each one's stored
    name; reflopd resolves the shown form, so a given identity is passed to it (GH#220)."""
    if identity:
        hits = list(usage_json(identity)["identities"].values())
    else:
        hits = [v for k, v in usage_json()["identities"].items() if guest_of(v.get("name") or k) == OURS[0]]
    if len(hits) != 1:
        raise RuntimeError(f"{len(hits)} usage entries for {identity or OURS[0]}: {sorted(v.get('name') for v in hits)}")
    return hits[0]


def audit(name: str | None = None, since: str = "1h", limit: int = 500) -> str:
    args = ["audit", "--since", since, "--limit", str(limit)]
    if name:
        args += ["--name", name]
    return out(*args, timeout=60)


# ----------------------------------------------------------------------------- native runs on the Owner

def runtime_python() -> str:
    r = run('ls -d "$RH"/runtime/cu*/python/bin/python3 2>/dev/null | head -1')
    p = r.stdout.strip()
    if not p:
        raise Skip("no CUDA runtime python on the Owner")
    return p


_remote_dir: str | None = None


def remote_dir() -> str:
    """A private directory on the Owner for files the suite runs there, outside the sandbox. `mktemp -d` makes a new
    one (mode 0700, a random name) once per process, so no other local user can have made it first or change what
    runs from it; it is removed when the process exits."""
    global _remote_dir
    if _remote_dir is None:
        r = run('d=$(mktemp -d "${TMPDIR:-/tmp}/reflop-e2e.XXXXXXXX") && [ -O "$d" ] && [ ! -L "$d" ] && echo "$d"')
        d = r.stdout.strip()
        if r.returncode or not re.fullmatch(r"/[\w./-]*/reflop-e2e\.[A-Za-z0-9]{8}", d):
            raise RuntimeError(f"owner: cannot make a private directory: {(r.stdout + r.stderr)[-300:]}")
        _remote_dir = d
        atexit.register(_remove_remote_dir)
    return _remote_dir


def _remove_remote_dir():
    global _remote_dir
    if _remote_dir:
        with contextlib.suppress(Exception):
            run(f"rm -rf {shlex.quote(_remote_dir)}", timeout=60)
        _remote_dir = None


def push(local: str) -> str:
    """Copy a file into remote_dir() on the Owner; returns its path there."""
    d = remote_dir()
    if LOCAL:
        r = subprocess.run(["cp", local, d + "/"], capture_output=True, text=True, timeout=120)
    else:
        r = subprocess.run(["scp", "-q", "-o", "BatchMode=yes", local, f"{HOST}:{d}/"], capture_output=True,
                           text=True, timeout=120)
    if r.returncode:
        raise RuntimeError(f"copy to the Owner failed: {r.stderr}")
    return f"{d}/{os.path.basename(local)}"


def popen(cmd: str) -> subprocess.Popen:
    """Start a long Owner command; its stdout/stderr come back through ssh."""
    return subprocess.Popen(_argv(cmd), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, stdin=subprocess.DEVNULL)


# ----------------------------------------------------------------------------- state save / restore

def save_initial_state():
    """Record the Owner's settings before the suite changes any. run_full.sh saves once per run, before the first
    suite; a suite run on its own (no E2E_RUN_ID) saves afresh, so an earlier ad-hoc run's state is never used."""
    if not available() or (STATE_FILE.exists() and os.environ.get("E2E_RUN_ID")):
        return
    st = {"paused": paused_state(), "yield": yield_state(), "checkpoints": checkpoints_state(), "users": users(),
          "time": time.time()}
    STATE_FILE.write_text(json.dumps(st, indent=1))


def initial_state() -> dict | None:
    return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else None


def restore_pause(want: bool) -> list[str]:
    if paused_state() == want:
        return []
    r = reflopd("pause" if want else "resume", timeout=180, check=True)
    return [r.stdout]


def restore_yield(want: str | None) -> list[str]:
    """Back to `want`; None (unknown) is left alone, and so is a reflopd that cannot show its mode."""
    if want is None:
        return []
    cur = yield_state()
    if cur is None or cur == want:
        return []
    return [yield_mode(want)]


def restore_checkpoints(want: dict) -> list[str]:
    """Back to `want`'s on/off and disk interval. `checkpoints off` takes no interval, so an interval is set with
    `on --interval`; while checkpoints are off that would turn them on, which this never does: it warns instead."""
    cur = checkpoints_state()
    iv = want.get("interval")
    fix_iv = iv is not None and cur["interval"] != iv
    log = []
    if fix_iv and (cur["on"] or want["on"]):
        log.append(out("checkpoints", "on", "--interval", iv, check=True))
        cur["on"] = True
    elif fix_iv:
        log.append(f"NOT RESTORED: checkpoints are off and their disk interval is {cur['interval']}, not {iv}; to put it "
                   f"back: reflopd checkpoints on --interval {iv} && reflopd checkpoints off")
    if cur["on"] != want["on"]:
        log.append(out("checkpoints", "on" if want["on"] else "off", check=True))
    if iv is None and cur["interval"] is not None:
        log.append("NOT RESTORED: the checkpoint interval before the suite is unknown; it is now " + cur["interval"])
    return log


def restore(what: tuple[str, ...] = ("paused", "yield", "checkpoints"), st: dict | None = None) -> list[str]:
    """Put back the settings named in `what`, from `st` or the saved state; each is tried even when another fails.
    A failure, or no saved state, is a NOT_RESTORED line, never a guess."""
    st = st or initial_state()
    if st is None:
        return ["NOT RESTORED: no saved Owner state (" + str(STATE_FILE) + "): pause, auto-yield and checkpoints left as "
                "they are"]
    fns = {"paused": lambda: restore_pause(st["paused"]), "yield": lambda: restore_yield(st.get("yield")),
           "checkpoints": lambda: restore_checkpoints(st["checkpoints"])}
    log = []
    for k in what:
        if k not in st:
            log.append(f"NOT RESTORED: no saved {k} state (saved by an older harness); left as it is")
            continue
        try:
            log += fns[k]()
        except Exception as e:  # noqa: BLE001
            log.append(f"NOT RESTORED: could not restore {k}: {e}")
    return log


def cleanup(verbose=True) -> bool:
    """Undo everything this suite may have changed on the Owner. Idempotent. False when something was not restored."""
    if not available():
        return True
    log = restore()
    u = users()
    for name in sorted(set(re.findall(rf"^({PREFIX}-[a-z0-9_-]+)\s", u, re.M))):
        with contextlib.suppress(Exception):
            log.append(quota_clear(name))
        with contextlib.suppress(Exception):
            log.append(unpair(name))
    if verbose:
        print("owner cleanup:\n" + "\n".join(x.strip() for x in log if x and x.strip()), flush=True)
    return not any(x.startswith(NOT_RESTORED) for x in log)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "cleanup":
        sys.exit(0 if cleanup() else 1)
    elif cmd == "save-state":
        save_initial_state()
    elif cmd == "check-local":
        try:
            check_local_guest()
        except RuntimeError as e:
            print(e, file=sys.stderr)
            sys.exit(1)
    elif cmd == "status":
        print(status_text())
        print(json.dumps(sessions(), indent=1))
    else:
        print(out(*sys.argv[1:]))
