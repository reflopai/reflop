# SPDX-License-Identifier: Apache-2.0
"""reFLOP GPU compatibility and integration tests on Modal GPUs.

One Modal Sandbox per GPU type, one at a time. In each, reflopd is installed
by the release's own install.sh (in the image) and serves the GPU; this
workstation is the Guest, with reflop from PyPI in a throwaway venv, connected
through a Modal TCP tunnel. See tests/modal/README.md.

  python tests/modal/modal_compat.py preflight
  python tests/modal/modal_compat.py estimate --gpus T4,L4,A100-40GB,H100,B200
  python tests/modal/modal_compat.py run --gpus T4 [--stages ...] [--run-id ID]
  python tests/modal/modal_compat.py report --run-id ID
  python tests/modal/modal_compat.py ledger
  python tests/modal/modal_compat.py cleanup
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from budget import GPU_RATES, BudgetExceeded, Ledger, Resources, image_build_bound  # noqa: E402

DEFAULT_VERSION = "0.9.8"
RESULTS = HERE / "results"
STAGES = ["info", "selftest", "reference", "daemon", "pytest", "guest", "lifecycle", "diag", "loop", "multigpu", "bench", "fuzzcase"]
PYTEST_SETS = {
    # CI's order (pytest tests): tests/client before tests/e2e, whose test_models imports spikes/ modules
    # that stay patched in for later client tests.
    "full": "tests/client tests/conformance tests/e2e tests/security/corpus",
    # The tests that exercise the GPU path: conformance and e2e run on REFLOP_TEST_DEVICE, the corpus files
    # cover the CUDA-only rails (graphs, fused RNN, SDPA, linalg memory, donation, kernel bounds).
    "cuda": "tests/conformance tests/e2e " + " ".join(f"tests/security/corpus/{f}.py" for f in (
        "test_cuda_graphs", "test_rnn_stack_cuda", "test_rnn_sequence_cuda", "test_rnn_bidir_cuda",
        "test_sdpa_cuda", "test_sdpa_layouts", "test_linalg_memory_cuda", "test_donation", "test_kernel_bounds",
        "test_rewrites", "test_meta_parity", "test_corpus")),
    # make test-cuda's second half: the graph and sequence fuzzers, each case run on CUDA.
    "fuzz": "tests/security/fuzz",
    # reflop.sdpa only: the kernel rule, the fused kernels and the attention rewrites.
    "sdpa": " ".join(f"tests/security/corpus/{f}.py" for f in (
        "test_sdpa_native", "test_sdpa_cuda", "test_sdpa_layouts", "test_rewrites")),
}
PYTEST_DIRS = PYTEST_SETS["full"]
PYTEST_PARTS = 0  # --pytest-parts: run the selection as this many parallel processes (remote/pytest_split.py)
FIT_BUDGET = False
GUEST_REPEAT = 1
CPU, MEM_GIB = 4, 32  # --cpu overrides CPU (the bench stage is sensitive to Guest-side CPU)
# Hard limit per Sandbox; Modal terminates it at this age whatever the driver does.
SANDBOX_TIMEOUT = 75 * 60
PYTEST_TIMEOUT = 40 * 60
PYTEST_TIMEOUT_MAX = PYTEST_TIMEOUT
FUZZ_SEEDS = ""
FUZZ_CASES = ""
FUZZ_BISECT = False
LOOP_MINUTES = (3.0, 1.5)              # --loop-minutes: the loop stage's two phases
REFLOPD_BINARY: Path | None = None     # --reflopd-binary: a local build instead of the release's
SOURCE: dict | None = None             # --source: {"ref", "commit"}; reflopd, tests and client from that commit


def src_commit() -> str | None:
    return SOURCE["commit"] if SOURCE else None


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Results:
    """Cases and raw artifacts of one GPU, flushed to disk after every case."""

    def __init__(self, run_dir: Path, gpu: str, version: str):
        self.dir = run_dir / gpu.replace(":", "x")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.data = {"gpu": gpu, "version": version, "started": now(), "cases": [], "facts": {}, "stages": {}}

    def case(self, stage: str, cid: str, status: str, detail: str = "", category: str | None = None, **extra):
        if category is None:
            category = {"pass": "", "fail": "reflop", "xfail": "unsupported", "skip": "hardware",
                        "blocked": "prerequisite"}.get(status, "")
        self.data["cases"].append({"stage": stage, "id": cid, "status": status, "category": category,
                                   "detail": str(detail)[:4000], **extra})
        mark = {"pass": "ok", "fail": "FAIL", "xfail": "xfail", "skip": "skip", "blocked": "BLOCKED"}[status]
        log(f"  {mark:7} {stage}/{cid}: {str(detail)[:160]}")
        self.save()

    def artifact(self, name: str, content: str | bytes) -> Path:
        p = self.dir / name
        p.write_bytes(content if isinstance(content, bytes) else content.encode())
        return p

    def save(self) -> None:
        (self.dir / "result.json").write_text(json.dumps(self.data, indent=1, default=str))


# --------------------------------------------------------------------------- preflight and estimates
def preflight(version: str) -> dict:
    checks = {}

    def run(cmd):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            return p.returncode, (p.stdout + p.stderr).strip()
        except (OSError, subprocess.TimeoutExpired) as e:
            return -1, str(e)

    checks["modal_cli"] = run([sys.executable, "-m", "modal", "--version"])
    checks["modal_profile"] = run([sys.executable, "-m", "modal", "profile", "current"])
    checks["uv"] = run(["uv", "--version"])
    checks["git_tag"] = run(["git", "-C", str(HERE.parents[1]), "rev-parse", f"v{version}^{{commit}}"])
    checks["pypi"] = run(["curl", "-fsS", f"https://pypi.org/pypi/reflop/{version}/json", "-o", "/dev/null"])
    checks["release"] = run(["curl", "-fsSI", "-o", "/dev/null",
                             f"https://github.com/reflopai/reflop/releases/download/v{version}/checksums.txt.sig"])
    L = Ledger()
    out = {k: {"ok": v[0] == 0, "out": v[1][-300:]} for k, v in checks.items()}
    out["budget"] = {"ok": L.remaining() > 1, "committed": L.committed(), "remaining": L.remaining(),
                     "ceiling": L.ceiling}
    return out


def gpu_resources(gpu: str) -> Resources:
    return Resources(gpu=gpu, cpu=CPU, mem_gib=MEM_GIB, egress_gib=1.0)


def estimate(gpus: list[str], minutes: float) -> dict:
    rows = []
    for g in gpus:
        r = gpu_resources(g)
        rows.append({"gpu": g, "hourly": round(r.hourly(), 3), "expected": round(r.hourly() * minutes / 60, 2),
                     "worst_case": r.worst_case(SANDBOX_TIMEOUT)})
    L = Ledger()
    return {"rows": rows, "expected_total": round(sum(r["expected"] for r in rows), 2),
            "largest_worst_case": max(r["worst_case"] for r in rows), "remaining": L.remaining(),
            "image_build_worst_case": image_build_bound(30)}


# --------------------------------------------------------------------------- the per-GPU run
def b64file(owner, path: str) -> bytes | None:
    r = owner.sh(f"base64 -w0 {path}", timeout=300)
    if r["rc"] != 0:
        return None
    return base64.b64decode(r["out"])


def smi_fields(info: dict) -> dict:
    out = ((info.get("nvidia_smi") or {}).get("out") or "").strip().splitlines()
    keys = ("name", "driver", "memory", "compute_cap", "uuid")
    return dict(zip(keys, [x.strip() for x in out[0].split(",")])) if out else {}


def stage_info(owner, R: Results) -> dict:
    info = owner.info()
    R.artifact("owner_info.json", json.dumps(info, indent=1))
    R.data["facts"]["owner_info"] = info
    rt, smi = info.get("torch") or {}, smi_fields(info)
    if rt.get("cuda_available"):
        R.case("info", "runtime_torch_sees_gpu", "pass",
               f"{rt.get('device')} cc {rt.get('capability')}, {rt.get('total_memory_gib')} GiB, torch "
               f"{rt.get('torch')}, driver {smi.get('driver', '?')}, bf16 {rt.get('bf16')}, arch list "
               f"{rt.get('arch_list')}")
    else:
        R.case("info", "runtime_torch_sees_gpu", "fail", json.dumps(rt)[:1500])
    iso = {k: info.get(k) for k in ("landlock_abi", "seccomp_mode", "no_new_privs", "cgroup_fs",
                                    "cgroup_controllers")}
    iso["kernel"] = (info.get("uname") or {}).get("release")
    iso["userns"] = (info.get("userns") or {}).get("rc") == 0
    full = isinstance(info.get("landlock_abi"), int)
    R.case("info", "kernel_isolation_features", "pass" if full else "skip", json.dumps(iso),
           category="" if full else "modal")
    return info


def stage_selftest(owner, R: Results) -> None:
    r = owner.sh("reflopd doctor", timeout=300)
    R.artifact("doctor.txt", r["out"] + r["err"])
    R.data["facts"]["doctor_rc"] = r["rc"]
    r = owner.sh("reflopd gpu list", timeout=120)
    R.artifact("gpu_list.txt", r["out"] + r["err"])
    R.case("selftest", "gpu_list", "pass" if r["rc"] == 0 and "GPU" in (r["out"] + r["err"]).upper() else "fail",
           (r["out"] + r["err"])[-800:])
    r = owner.sh("reflopd selftest --security --accept-weak-isolation", timeout=900)
    R.artifact("selftest.txt", r["out"] + r["err"])
    R.case("selftest", "selftest_security", "pass" if r["rc"] == 0 else "fail", (r["out"] + r["err"])[-1500:],
           seconds=r["seconds"])


def stage_reference(owner, R: Results) -> Path | None:
    from image import REMOTE_DIR, TESTENV
    r = owner.sh(f"cd /tmp && {TESTENV}/bin/python {REMOTE_DIR}/workloads.py reference --out /tmp/ref.pt",
                 timeout=1200)
    R.artifact("reference.txt", r["out"] + r["err"])
    data = b64file(owner, "/tmp/ref.pt") if r["rc"] == 0 else None
    if data is None:
        R.case("reference", "native_reference", "fail", (r["out"] + r["err"])[-1500:], category="harness")
        return None
    p = R.artifact("reference.pt", data)
    R.case("reference", "native_reference", "pass", r["out"].strip().splitlines()[-1][:600], seconds=r["seconds"])
    return p


def stage_daemon(owner, R: Results) -> bool:
    st = owner.start(wait=600)
    R.artifact("reflopd_start.log", st.get("log", ""))
    variant = next((ln for ln in st.get("log", "").splitlines() if ln.startswith("runtime:")), "")
    device = [ln for ln in st.get("log", "").splitlines() if "operators, capabilities" in ln]
    R.data["facts"]["daemon"] = {"runtime": variant, "devices": device}
    R.case("daemon", "reflopd_up", "pass" if st["ok"] else "fail",
           f"{variant}; {' | '.join(d.split('reflopd: ')[-1][20:] for d in device)}"[:1500] if st["ok"]
           else st.get("log", "")[-1500:], seconds=st["seconds"])
    if st["ok"]:
        caps = " ".join(device)
        R.case("daemon", "gpu_device_served", "pass" if "device cuda" in caps else "fail", caps[-800:])
    return st["ok"]


def pair_in_container(owner, R: Results, st: str, name: str, home: str) -> bool:
    """Pair a client inside the container (the source tree's) with reflopd over loopback: no tunnel."""
    from image import SRC, TESTENV
    code, ir = owner.invite(name, address="127.0.0.1:7460")
    if not code:
        R.case(st, "pair_in_container", "fail", ir["out"] + ir["err"], category="harness")
        return False
    pr = owner.sh(f"cd {SRC} && REFLOP_CLIENT_HOME={home} PYTHONPATH=client/python {TESTENV}/bin/python -m reflop "
                  f"pair {code} --name {name}", timeout=180)
    if pr["rc"] != 0:
        R.case(st, "pair_in_container", "fail", pr["out"] + pr["err"], category="harness")
        return False
    return True


def stage_pytest(owner, R: Results) -> None:
    from image import REMOTE_DIR, SRC, TESTENV
    home = "/home/owner/e2e-client"
    if not pair_in_container(owner, R, "pytest", "e2e", home):
        return
    seeds = f"REFLOP_FUZZ_SEED={FUZZ_SEEDS} " if FUZZ_SEEDS else ""
    run = (f"{TESTENV}/bin/python {REMOTE_DIR}/pytest_split.py --out /tmp/pytest --parts {PYTEST_PARTS}" if PYTEST_PARTS
           else f"{TESTENV}/bin/python -m pytest -q -rs -p no:cacheprovider --junitxml=/tmp/pytest.xml")
    cmd = (f"cd {SRC} && {seeds}REFLOP_CLIENT_HOME={home} REFLOP_E2E=1 REFLOP_TEST_DEVICE=cuda REFLOP_FUZZ_DEVICE=cuda "
           f"timeout {PYTEST_TIMEOUT} {run} {PYTEST_DIRS} > /tmp/pytest{'-split' if PYTEST_PARTS else ''}.txt 2>&1; "
           f"echo rc=$?")
    r = owner.sh(cmd, timeout=PYTEST_TIMEOUT + 120)
    # pytest_split.py writes pytest.txt at its end: after a timeout there are only the parts' own logs.
    txt = owner.sh("cat /tmp/pytest.txt || tail -n 50 /tmp/pytest-*.txt; "
                   "test ! -s /tmp/pytest-split.txt || tail -c 2000 /tmp/pytest-split.txt", timeout=120)["out"]
    R.artifact("pytest.txt", txt)
    xml = b64file(owner, "/tmp/pytest.xml")
    rc = r["out"].strip().rsplit("rc=", 1)[-1] if "rc=" in r["out"] else "?"
    if xml is None:
        R.case("pytest", "pytest_suite", "fail", f"rc={rc}; no junit xml; {txt[-1500:]}", category="harness")
        return
    R.artifact("pytest.xml", xml)
    summary = summarize_junit(xml)
    R.data["facts"]["pytest"] = {k: v for k, v in summary.items() if k != "failed_cases"}
    status = "pass" if summary["failed"] == 0 and summary["errors"] == 0 and rc in ("0", "5") else "fail"
    if rc == "124":
        status = "fail"
    R.case("pytest", "pytest_suite", status,
           f"rc={rc}: {summary['passed']} passed, {summary['failed']} failed, {summary['errors']} errors, "
           f"{summary['skipped']} skipped in {summary['time']:.0f}s", seconds=r["seconds"])
    for fc in summary["failed_cases"][:200]:
        R.case("pytest", fc["id"], "fail", fc["message"])
    skipped_server = [s for s in summary["skip_reasons"] if "needs a running reflopd" in s]
    if skipped_server:
        R.case("pytest", "e2e_server_cases_ran", "fail", f"{len(skipped_server)} skipped: needs a running reflopd",
               category="harness")


def summarize_junit(xml: bytes) -> dict:
    root = ET.fromstring(xml)
    out = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0, "time": 0.0, "failed_cases": [],
           "skip_reasons": []}
    for ts in root.iter("testsuite"):
        out["time"] += float(ts.get("time") or 0)
    for tc in root.iter("testcase"):
        tid = f"{tc.get('classname')}::{tc.get('name')}"
        f = tc.find("failure")
        e = tc.find("error")
        s = tc.find("skipped")
        if f is not None or e is not None:
            node = f if f is not None else e
            out["failed" if f is not None else "errors"] += 1
            out["failed_cases"].append({"id": tid, "message": (node.get("message") or "")[:600] + "\n" +
                                        (node.text or "")[-1500:]})
        elif s is not None:
            out["skipped"] += 1
            out["skip_reasons"].append(s.get("message") or "")
        else:
            out["passed"] += 1
    reasons: dict[str, int] = {}
    for m in out["skip_reasons"]:
        reasons[m[:140]] = reasons.get(m[:140], 0) + 1
    out["top_skip_reasons"] = sorted(reasons.items(), key=lambda kv: -kv[1])[:15]
    return out


def json_lines(text: str) -> list[dict]:
    out = []
    for ln in text.splitlines():
        ln = ln.strip()
        if ln.startswith("{") and ln.endswith("}"):
            try:
                out.append(json.loads(ln))
            except ValueError:
                pass
    return out


def pair(owner, g, R: Results, name: str, home: Path, stage: str) -> bool:
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    code, ir = owner.invite(name)
    if not code:
        R.case(stage, f"invite_{name}", "fail", ir["out"] + ir["err"])
        return False
    t = time.time()
    pr = g.reflop("pair", code, "--name", "modal", timeout=180, REFLOP_CLIENT_HOME=home)
    ok = pr["rc"] == 0
    R.case(stage, f"pair_{name}", "pass" if ok else "fail",
           (pr["out"] + pr["err"])[-600:] if not ok else f"paired over the tunnel in {time.time() - t:.1f}s",
           seconds=round(time.time() - t, 2))
    return ok


def guest_check(g, R: Results, stage: str, home: Path, check: str, *args: str, timeout: float = 900,
                **env) -> list[dict]:
    r = g.run([str(g.py), str(HERE / "guest_checks.py"), check, *args], timeout=timeout, REFLOP_CLIENT_HOME=home,
              **env)
    cases = json_lines(r["out"])
    if not cases:
        R.case(stage, check, "fail", f"rc={r['rc']} {r['err'][-1500:]}", category="harness")
    for c in cases:
        c = dict(c)
        R.case(stage, c.pop("id"), c.pop("status"), c.pop("detail"), **c)
    return cases


def run_workloads(g, R: Results, ref: Path | None, home: Path, rep: int) -> bool:
    """One pass of remote/workloads.py over the tunnel; repeats get "#n" case ids."""
    out = R.dir / ("workloads.json" if rep == 0 else f"workloads-{rep}.json")
    args = ["guest", "--out", str(out)] + (["--ref", str(ref)] if ref else [])
    t = time.time()
    r = g.run([str(g.py), str(HERE / "remote" / "workloads.py"), *args], timeout=2400, REFLOP_CLIENT_HOME=home)
    R.artifact(out.with_suffix(".txt").name, r["out"] + r["err"])
    if r["rc"] != 0 or not out.exists():
        R.case("guest", "workloads", "fail", f"rc={r['rc']}: {r['err'][-2000:]}", category="harness")
        return False
    w = json.loads(out.read_text())
    R.data["facts"][f"workloads_seconds{rep or ''}"] = round(time.time() - t, 1)
    for c in w["cases"]:
        st = c["status"]
        cat = None
        if st == "xfail":
            cat = "unsupported"
        elif st == "skip":
            cat = "hardware"
        R.case(f"ops/{c.get('group', '')}", c["id"] + (f"#{rep}" if rep else ""), st, c["detail"], category=cat,
               **{k: v for k, v in c.items() if k in ("seconds", "max_abs_diff")})
    return True


def stage_guest(owner, g, R: Results, ref: Path | None, homes: dict) -> None:
    home = homes["a"]
    if not pair(owner, g, R, "guest-a", home, "guest"):
        return
    # Tunnel round trip, measured at the TCP level: it bounds every remote read.
    import socket
    host, port = owner.tunnel
    rtts = []
    for _ in range(5):
        t = time.time()
        s = socket.create_connection((host, port), timeout=10)
        rtts.append(round((time.time() - t) * 1000, 1))
        s.close()
    R.data["facts"]["tunnel_tcp_connect_ms"] = rtts
    for c in ("connect", "errors", "fallback", "reopen"):
        guest_check(g, R, "guest", home, c)
    for rep in range(GUEST_REPEAT):
        if not run_workloads(g, R, ref, home, rep):
            return
    cli = g.reflop("--server", "modal", "status", timeout=120, REFLOP_CLIENT_HOME=home)
    R.case("guest", "cli_status", "pass" if cli["rc"] == 0 else "fail", (cli["out"] + cli["err"])[-600:])
    cli = g.reflop("usage", "--json", timeout=120, REFLOP_CLIENT_HOME=home)
    R.artifact("guest_usage.json", cli["out"])
    R.case("guest", "cli_usage_json", "pass" if cli["rc"] == 0 else "fail", (cli["out"] + cli["err"])[-600:])
    cli = g.reflop("doctor", timeout=300, REFLOP_CLIENT_HOME=home)
    R.artifact("guest_doctor.txt", cli["out"] + cli["err"])
    R.case("guest", "cli_doctor", "pass" if cli["rc"] == 0 else "fail", (cli["out"] + cli["err"])[-800:])


class Hold:
    """A Guest process holding a busy session in the background."""

    def __init__(self, g, home: Path, seconds: float, tag: str, **env):
        self.env = env
        self.ready = home / f"ready-{tag}"
        self.ready.unlink(missing_ok=True)
        self.result: dict = {}
        cmd = [str(g.py), str(HERE / "guest_checks.py"), "hold", "--seconds", str(seconds), "--ready", str(self.ready)]
        self.thread = threading.Thread(target=self._run, args=(g, cmd, home, seconds), daemon=True)
        self.thread.start()

    def _run(self, g, cmd, home, seconds):
        r = g.run(cmd, timeout=seconds + 240, REFLOP_CLIENT_HOME=home, **self.env)
        found = json_lines(r["out"])
        self.result = found[-1] if found else {"status": "crash", "detail": r["err"][-1500:]}

    def wait_ready(self, timeout: float = 120) -> bool:
        t = time.time()
        while time.time() - t < timeout:
            if self.ready.exists():
                return True
            if not self.thread.is_alive():
                return False
            time.sleep(0.5)
        return False

    def join(self, timeout: float) -> dict:
        self.thread.join(timeout)
        return self.result or {"status": "running", "detail": "still running at the deadline"}


def sessions_of(status: dict) -> list:
    for k in ("sessions", "Sessions"):
        if isinstance(status.get(k), list):
            return status[k]
    return []


def stage_lifecycle(owner, g, R: Results, homes: dict) -> None:
    st = "lifecycle"
    if not pair(owner, g, R, "guest-b", homes["b"], st):
        return
    # Two Guests at once, then the Owner ends one of them.
    a = Hold(g, homes["a"], 90, "a")
    b = Hold(g, homes["b"], 45, "b")
    ready = a.wait_ready() and b.wait_ready()
    status = owner.status()
    R.artifact("status_concurrent.json", json.dumps(status, indent=1))
    # Diagnostics for selftest's socket check: what the live workers hold open (read by root, from outside).
    try:
        fds = owner.sb.exec("bash", "-c", "for p in $(pgrep -f reflop_worker); do echo \"== $p $(tr '\\0' ' ' "
                            "< /proc/$p/cmdline | cut -c1-160)\"; ls -l /proc/$p/fd 2>&1 | sed 1d; "
                            "grep -v '^sl' /proc/$p/net/tcp /proc/$p/net/tcp6 /proc/$p/net/unix 2>&1 | head -40; "
                            "echo \"netns worker=$(readlink /proc/$p/ns/net) reflopd=$(readlink /proc/$(pgrep -xo reflopd)/ns/net)"
                            " userns worker=$(readlink /proc/$p/ns/user) reflopd=$(readlink /proc/$(pgrep -xo reflopd)/ns/user)\"; "
                            "for s in $(ls -l /proc/$p/fd | grep -o 'socket:\\[[0-9]*' | cut -d[ -f2); do "
                            "echo \"socket $s: $(grep -l \" $s \" /proc/$p/net/* 2>/dev/null | tr '\\n' ' ')\"; done; done",
                            timeout=120)
        fds.wait()
        R.artifact("worker_fds.txt", fds.stdout.read() + fds.stderr.read())
    except Exception as e:  # noqa: BLE001 - diagnostics only
        R.artifact("worker_fds.txt", repr(e))
    n = len(sessions_of(status))
    R.case(st, "concurrent_sessions", "pass" if ready and n >= 2 else "fail",
           f"both ready={ready}; reflopd status lists {n} sessions")
    k = owner.sh("reflopd kill guest-a", timeout=120)
    ra, rb = a.join(120), b.join(150)
    killed_ok = ra.get("status") == "ended" and ra.get("error_type") == "SessionLostError"
    R.case(st, "owner_kills_one_guest", "pass" if killed_ok and rb.get("status") == "deadline" else "fail",
           f"kill rc={k['rc']} {k['out'][-200:]}; guest-a: {ra.get('detail')} after {ra.get('ops')} ops; "
           f"guest-b: {rb.get('status')} {rb.get('detail')} ({rb.get('ops')} ops)")
    guest_check(g, R, st, homes["a"], "connect")      # a killed Guest may open a new session

    # Pause queues new work; resume releases it.
    p = owner.sh("reflopd pause", timeout=60)
    box: dict = {}
    th = threading.Thread(target=lambda: box.update(r=g.run([str(g.py), str(HERE / "guest_checks.py"), "connect"],
                                                            timeout=300, REFLOP_CLIENT_HOME=homes["a"])), daemon=True)
    th.start()
    th.join(10)
    queued = th.is_alive()
    rs = owner.sh("reflopd resume", timeout=60)
    th.join(240)
    res = json_lines(box.get("r", {}).get("out", ""))
    done = bool(res) and res[-1].get("status") == "pass"
    R.case(st, "pause_queues_resume_releases", "pass" if queued and done else "fail",
           f"pause rc={p['rc']}, still waiting after 10s={queued}, resume rc={rs['rc']}, then {res[-1:] or box}")

    # Authentication.
    junk = homes["root"] / "home-junk"
    r = g.reflop("pair", "reflop1-" + "a" * 120, "--name", "junk", timeout=120, REFLOP_CLIENT_HOME=junk)
    R.case(st, "garbage_invite_refused", "pass" if r["rc"] not in (0, None) else "fail",
           (r["out"] + r["err"])[-400:])
    code, _ = owner.invite("guest-c")
    hc, hr = homes["root"] / "home-c", homes["root"] / "home-reuse"
    r1 = g.reflop("pair", code or "", "--name", "modal", timeout=180, REFLOP_CLIENT_HOME=hc)
    r2 = g.reflop("pair", code or "", "--name", "modal", timeout=180, REFLOP_CLIENT_HOME=hr)
    R.case(st, "invite_single_use", "pass" if r1["rc"] == 0 and r2["rc"] not in (0, None) else "fail",
           f"first rc={r1['rc']}, second rc={r2['rc']}: {(r2['out'] + r2['err'])[-400:]}")
    code, _ = owner.invite("guest-exp", expires="3s")
    time.sleep(6)
    r = g.reflop("pair", code or "", "--name", "modal", timeout=180, REFLOP_CLIENT_HOME=homes["root"] / "home-exp")
    R.case(st, "expired_invite_refused", "pass" if r["rc"] not in (0, None) else "fail",
           (r["out"] + r["err"])[-400:])
    # A copy of a paired home with every private key (legacy id_ed25519 and the per-pairing gpu-keys/<id>)
    # overwritten by a fresh one the server has never seen: the server must refuse it.
    hw = homes["root"] / "home-wrongkey"
    shutil.copytree(homes["a"], hw, dirs_exist_ok=True)
    replaced = replace_keys(hw)
    R.data["facts"]["wrongkey_files_replaced"] = replaced
    r = g.run([str(g.py), str(HERE / "guest_checks.py"), "connect"], timeout=180, REFLOP_CLIENT_HOME=hw)
    c = json_lines(r["out"])
    R.case(st, "unknown_key_refused", "pass" if c and c[-1]["status"] != "pass" else "fail",
           (c[-1]["detail"] if c else r["err"])[-600:])
    rv = owner.sh("reflopd revoke guest-c", timeout=60)
    r = g.run([str(g.py), str(HERE / "guest_checks.py"), "connect"], timeout=180, REFLOP_CLIENT_HOME=hc)
    c = json_lines(r["out"])
    R.case(st, "revoked_key_refused", "pass" if rv["rc"] == 0 and c and c[-1]["status"] != "pass" else "fail",
           f"revoke rc={rv['rc']}; {(c[-1]['detail'] if c else r['err'])[-600:]}")

    # Daemon restart: the held session is lost, a new one works.
    h = Hold(g, homes["a"], 240, "restart")
    if h.wait_ready():
        s1 = owner.stop()
        s2 = owner.start(wait=600)
        rh = h.join(260)
        lost = rh.get("status") == "ended" and rh.get("error_type") == "SessionLostError"
        R.case(st, "restart_loses_session_cleanly", "pass" if s2["ok"] and lost else "fail",
               f"stop rc={s1['rc']} exited={s1.get('daemon_exited')}; restart ok={s2['ok']} in {s2['seconds']}s; "
               f"held session: {rh.get('status')} {rh.get('detail')}; errors seen: {rh.get('errors')}")
        if s2["ok"]:
            guest_check(g, R, st, homes["a"], "connect")
    else:
        R.case(st, "restart_loses_session_cleanly", "fail", f"hold never ready: {h.join(5)}", category="harness")

    for cmd, name in (("reflopd status --json", "status.json"), ("reflopd usage --json", "owner_usage.json"),
                      ("reflopd audit --limit 400", "audit.txt"), ("reflopd users", "users.txt")):
        r = owner.sh(cmd, timeout=120)
        R.artifact(name, r["out"] + r["err"])
    audit = (R.dir / "audit.txt").read_text()
    R.case(st, "audit_log_records_sessions", "pass" if "guest-a" in audit else "fail",
           f"{len(audit.splitlines())} lines")


def stage_diag(owner, g, R: Results, homes: dict) -> None:
    """scatter_add on this GPU: reflopd's own runtime torch natively, then the same cases through reflop."""
    from image import REMOTE_DIR
    st = "diag"
    py = "$(ls -d $HOME/reflop/runtime/*/python/bin/python3 | head -1)"
    res = {}
    for det in (False, True):
        flag = " --deterministic" if det else ""
        r = owner.sh(f"{py} {REMOTE_DIR}/diag_scatter.py native{flag}", timeout=600)
        res[f"native{'_det' if det else ''}"] = r["out"].strip() or r["err"][-2000:]
    home = homes["root"] / "home-diag"
    if not pair(owner, g, R, "guest-diag", home, st):
        return
    for det in (False, True):
        flag = ["--deterministic"] if det else []
        r = g.run([str(g.py), str(HERE / "remote" / "diag_scatter.py"), "reflop", *flag], timeout=900,
                  REFLOP_CLIENT_HOME=home)
        res[f"reflop{'_det' if det else ''}"] = r["out"].strip() or r["err"][-2000:]
    R.artifact("diag_scatter.json", json.dumps(res, indent=1))
    for k, v in res.items():
        try:
            d = json.loads(v)
        except ValueError:
            R.case(st, k, "fail", v[-1500:], category="harness")
            continue
        bad = {c: [r.get("diff", r.get("error")) for r in runs] for c, runs in d["cases"].items()
               if any(r.get("error") or r["diff"] > 1e-3 for r in runs)}
        R.case(st, k, "fail" if bad else "pass", json.dumps({"info": d["info"], "bad": bad})[:1500])


def stage_loop(owner, R: Results) -> None:
    """The op workloads over and over through reflopd from a client inside the container, against the
    reference stage's native results; every mismatch kept with its values (remote/workloads.py loop, GH#238)."""
    from image import REMOTE_DIR, SRC, TESTENV
    st = "loop"
    if owner.sh("test -s /tmp/ref.pt", timeout=60)["rc"] != 0:
        R.case(st, "stage", "blocked", "no native reference: add the reference stage", category="prerequisite")
        return
    home = "/home/owner/loop-client"
    if not pair_in_container(owner, R, st, "loop", home):
        return
    a, b = LOOP_MINUTES
    r = owner.sh(f"cd /tmp && REFLOP_CLIENT_HOME={home} PYTHONPATH={SRC}/client/python {TESTENV}/bin/python "
                 f"{REMOTE_DIR}/workloads.py loop --ref /tmp/ref.pt --out /tmp/loop.json --minutes {a} "
                 f"--tight-minutes {b}", timeout=int((a + b) * 60) + 600)
    data = owner.sh("cat /tmp/loop.json 2>/dev/null", timeout=120)["out"]
    R.artifact("loop.json", data or (r["out"] + "\n--- stderr\n" + r["err"][-4000:]))
    try:
        d = json.loads(data)
    except ValueError:
        R.case(st, "run", "fail", (r["out"] + r["err"])[-1500:], category="harness")
        return
    summary = {k: v for k, v in d.items() if k != "events"}
    first = [{k: e.get(k) for k in ("id", "phase", "round", "detail")} for e in d["events"][:5]]
    R.case(st, "mismatches", "fail" if d["events"] else "pass",
           json.dumps(summary | {"mismatches": len(d["events"]), "first": first})[:1500], seconds=d["seconds"])


BENCH_ARGS = ("--rtts 0,5,20,50,100 --workloads gpt,unet,resnet18,attn,cnn,lstm,gru,mlp --modes capture "
              "--sync-every 20")


def stage_bench(owner, R: Results, version: str) -> None:
    """benchmark/per-latency inside the Sandbox: Guest, throwaway reflopd and delay proxy on one machine, as in
    the README's RTX 5070 chart. Only the chart's cases (captured, loss read every 20 steps)."""
    from image import BENCH_DIR, REFLOP_HOME, TESTENV
    st = "bench"
    if owner.daemon is not None:
        owner.stop()     # the study starts its own reflopd; the GPU must be idle
    B = "/home/owner/benchrepo"
    setup = owner.sh(
        f"set -e; cd /home/owner; rm -rf {B}; mkdir -p {B}/benchmark {B}/server {B}/bin /home/owner/labscratch "
        f"/home/owner/.local/share; cp -r {BENCH_DIR}/per-latency {BENCH_DIR}/live {B}/benchmark/; "
        f"cp -r /opt/reflop-src/server/worker {B}/server/; ln -sfn {REFLOP_HOME} /home/owner/.local/share/reflop; "
        f"ln -sfn {TESTENV} {B}/benchmark/.venv; "
        # Modal's gVisor has no Landlock: the study's own `reflopd up` needs the same flag the harness passes.
        f"printf '#!/bin/sh\\nif [ \"$1\" = up ]; then shift; exec /usr/local/bin/reflopd up --accept-weak-isolation "
        f"\"$@\"; fi\\nexec /usr/local/bin/reflopd \"$@\"\\n' > {B}/bin/reflopd; chmod +x {B}/bin/reflopd; "
        f"echo PYTHONPATH=$PYTHONPATH; env -u PYTHONPATH {TESTENV}/bin/python -c 'import sys; print(sys.path)'; "
        f"env -u PYTHONPATH {TESTENV}/bin/python -m pip install -q --no-deps reflop=={version} psutil; "
        f"{TESTENV}/bin/python -c 'import reflop; print(reflop.__version__)'", timeout=600)
    if setup["rc"] != 0:
        R.case(st, "setup", "fail", (setup["out"] + setup["err"])[-1500:], category="harness")
        return
    out = "/tmp/bench-out"
    r = owner.sh(f"cd {B}/benchmark/per-latency && LAB_SCRATCH=/home/owner/labscratch timeout 2700 "
                 f"{B}/benchmark/.venv/bin/python run.py {BENCH_ARGS} --force --out {out} > /tmp/bench.txt 2>&1; "
                 f"echo rc=$?", timeout=2900)
    R.artifact("bench.txt", owner.sh("cat /tmp/bench.txt", timeout=120)["out"])
    for name in ("summary.csv", "summary.md", "summary.json", "run.json", "raw.jsonl"):
        data = b64file(owner, f"{out}/{name}")
        if data is not None:
            R.artifact(f"bench_{name}", data)
    rc = r["out"].strip().rsplit("rc=", 1)[-1] if "rc=" in r["out"] else "?"
    summary = b64file(owner, f"{out}/summary.json")
    if rc != "0" or summary is None:
        R.case(st, "per_latency", "fail", f"rc={rc}; see bench.txt", category="harness", seconds=r["seconds"])
        return
    table = json.loads(summary)
    R.data["facts"]["bench"] = table
    for row in table:
        R.case(st, f"{row['workload']}@{row['rtt_target_ms']}ms", "pass",
               f"retained {row['retained_pct']:.0f}% (native {row['native_ms']:.2f} ms, reflop "
               f"{row['reflop_ms']:.2f} ms, measured RTT {row['rtt_measured_ms']:.1f} ms)")


def stage_fuzzcase(owner, R: Results) -> None:
    """Pin down graph-fuzz failures (--fuzz-cases SEED:CASE,...): replay each seed up to the case with
    CUDA_LAUNCH_BLOCKING=1 and without, then the failing case alone (remote/fuzz_case.py)."""
    from image import REMOTE_DIR, SRC, TESTENV
    st = "fuzzcase"
    if not FUZZ_CASES:
        R.case(st, "stage", "skip", "no --fuzz-cases", category="prerequisite")
        return
    if owner.daemon is not None and owner.daemon.poll() is None:
        owner.stop()
    specs = " ".join(FUZZ_CASES.split(","))
    bis = "FUZZCASE_BISECT=1 " if FUZZ_BISECT else ""
    r = owner.sh(f"cd {SRC} && {bis}{TESTENV}/bin/python {REMOTE_DIR}/fuzz_case.py {SRC} /tmp/fuzzcase {specs}",
                 timeout=3600)
    R.artifact("fuzzcase.json", r["out"] + ("\n--- stderr\n" + r["err"][-4000:] if r["err"] else ""))
    ls = owner.sh("ls /tmp/fuzzcase 2>/dev/null", timeout=60)["out"].split()
    for name in ls:
        data = b64file(owner, f"/tmp/fuzzcase/{name}")
        if data is not None:
            R.artifact(f"fuzzcase_{name}", data)
    try:
        res = json.loads(r["out"].strip().splitlines()[-1])
    except (ValueError, IndexError):
        R.case(st, "run", "fail", (r["out"] + r["err"])[-1500:], category="harness")
        return
    for spec, runs in res.items():
        if "needed_case" in runs:
            pair = runs["pair"]
            R.case(st, f"{spec}/bisect", "fail" if pair.get("failed_case") is not None else "pass",
                   json.dumps({"needed_case": runs["needed_case"], "pair_failed_at": pair.get("failed_case"),
                               "ops": [[n["op"] for n in c.get("nodes", [])] for c in pair.get("cases", [])],
                               "steps": runs["steps"]})[:1500])
            continue
        for mode, v in runs.items():
            vs = v if isinstance(v, list) else [v]
            for k, one in enumerate(vs):
                failed = one.get("failed_case")
                name = f"{spec}/{mode}" + (f"#{k}" if isinstance(v, list) else "")
                detail = json.dumps({"failed_case": failed, "findings": one.get("findings"),
                                     "ops": [n["op"] for n in one.get("nodes", [])], "rc": one.get("rc")})
                R.case(st, name, "fail" if failed is not None or "rc" in one else "pass", detail[:1500])


def stage_multigpu(owner, g, R: Results, homes: dict, n_gpus: int) -> None:  # noqa: C901
    """One reflopd serving two cards (OWNER_GUIDE "Sharing multiple GPUs"): per-GPU invites and pairings,
    sessions on both cards from one Guest process, per-GPU quota and revoke."""
    from owner import INVITE_RE
    st = "multigpu"
    if n_gpus < 2:
        R.case(st, "stage", "skip", "needs a Sandbox with two GPUs (e.g. H100:2)", category="prerequisite")
        return
    if owner.daemon is not None and owner.daemon.poll() is None:
        owner.stop()
    s = owner.start(wait=600, extra="--gpu 0 --gpu 1")
    R.artifact("reflopd_start_multigpu.log", s["log"])
    served = re.findall(r"device (cuda:\d) \(([^)]*)\): \d+ operators", s["log"])
    R.case(st, "up_two_gpus", "pass" if s["ok"] and len({d for d, _ in served}) >= 2 else "fail",
           f"ok={s['ok']} in {s['seconds']}s; served {served}" +
           ("" if s["ok"] else "; " + " | ".join(ln.strip() for ln in s["log"].splitlines()
                                                 if "self-test failed" in ln or "Invalid device number" in ln)[:800]))
    if not s["ok"]:
        # 0.8.1: each worker sees only its own card (CUDA_VISIBLE_DEVICES=<uuid>) but is told to open the
        # global slot index, so every card after the first fails. Card 1 alone is slot 0 and should work.
        if owner.daemon is not None and owner.daemon.poll() is None:
            owner.stop()
        one = owner.start(wait=600, extra="--gpu 1")
        R.artifact("reflopd_start_gpu1_alone.log", one["log"])
        R.case(st, "second_card_alone", "pass" if one["ok"] else "fail",
               f"reflopd up --gpu 1: ok={one['ok']}; " + one["log"][-400:])
        return
    gl = owner.sh("reflopd gpu list", timeout=120)
    R.artifact("gpu_list_multigpu.txt", gl["out"] + gl["err"])
    r = owner.sh(f"reflopd invite --name mgx --address {owner.address()}", timeout=60)
    R.case(st, "invite_without_gpu_refused", "pass" if r["rc"] != 0 else "fail", (r["out"] + r["err"])[-400:])
    hm = homes["root"] / "home-multi"
    hm.mkdir(mode=0o700, parents=True, exist_ok=True)
    for i in (0, 1):
        r = owner.sh(f"reflopd invite --name mg --gpu {i} --address {owner.address()} --expires 2h", timeout=60)
        m = INVITE_RE.search(r["out"] + r["err"])
        pr = g.reflop("pair", m.group(0) if m else "", "--name", f"gpu{i}", timeout=180, REFLOP_CLIENT_HOME=hm)
        R.case(st, f"pair_gpu{i}", "pass" if m and pr["rc"] == 0 else "fail",
               (r["out"] + r["err"] + pr["out"] + pr["err"])[-600:])
    stt = g.reflop("status", timeout=180, REFLOP_CLIENT_HOME=hm)
    R.artifact("guest_status_multigpu.txt", stt["out"] + stt["err"])
    R.case(st, "guest_status_both_online", "pass" if stt["out"].count("online") >= 2 else "fail",
           (stt["out"] + stt["err"])[-800:])
    guest_check(g, R, st, hm, "multi", timeout=900)
    # Workloads on the second card, compared with the native reference of cuda:0 (same model of card).
    ref = R.dir / "reference.pt"
    r = g.run([str(g.py), str(HERE / "remote" / "workloads.py"), "guest", *(["--ref", str(ref)] if ref.exists() else []),
               "--out", str(R.dir / "workloads_gpu1.json"), "--kind", "cuda"],
              timeout=2400, REFLOP_CLIENT_HOME=hm, REFLOP_SERVER="gpu1")
    R.artifact("workloads_gpu1.txt", r["out"][-20000:] + r["err"][-20000:])
    try:
        cases = json.loads((R.dir / "workloads_gpu1.json").read_text())["cases"]
        bad = [c["id"] for c in cases if c["status"] == "fail"]
        R.case(st, "workloads_on_gpu1", "pass" if not bad else "fail",
               f"{sum(c['status'] == 'pass' for c in cases)} pass, failed: {bad}")
    except (OSError, ValueError, KeyError) as e:
        R.case(st, "workloads_on_gpu1", "fail", f"{e}; {r['err'][-1500:]}", category="harness")
    # Per-GPU quota: one session on gpu1, the second is refused while the first lives; gpu0 is not limited.
    q = owner.sh("reflopd quota set mg --gpu 1 --max-sessions 1", timeout=60)
    h = Hold(g, hm, 60, "q", REFLOP_SERVER="gpu1")
    if h.wait_ready():
        c1 = guest_check(g, R, st, hm, "connect", REFLOP_SERVER="gpu1", timeout=300)
        c0 = guest_check(g, R, st, hm, "connect", REFLOP_SERVER="gpu0", timeout=300)
        refused = bool(c1) and c1[-1]["status"] != "pass"
        R.case(st, "quota_max_sessions_per_gpu", "pass" if q["rc"] == 0 and refused and c0 and
               c0[-1]["status"] == "pass" else "fail",
               f"quota rc={q['rc']} {q['err'][-200:]}; second gpu1 session: {c1[-1]['detail'][-300:] if c1 else '-'}; "
               f"gpu0: {c0[-1]['status'] if c0 else '-'}")
    else:
        R.case(st, "quota_max_sessions_per_gpu", "fail", f"hold never ready: {h.join(5)}", category="harness")
    h.join(120)
    owner.sh("reflopd quota clear mg --gpu 1", timeout=60)
    # Revoke one GPU's identity: that card refuses, the other still serves.
    rv = owner.sh("reflopd revoke mg --gpu 0", timeout=60)
    c0 = guest_check(g, R, st, hm, "connect", REFLOP_SERVER="gpu0", timeout=300)
    c1 = guest_check(g, R, st, hm, "connect", REFLOP_SERVER="gpu1", timeout=300)
    R.case(st, "revoke_one_gpu", "pass" if rv["rc"] == 0 and c0 and c0[-1]["status"] != "pass" and c1 and
           c1[-1]["status"] == "pass" else "fail",
           f"revoke rc={rv['rc']} {(rv['out'] + rv['err'])[-200:]}; gpu0: {c0[-1]['detail'][-300:] if c0 else '-'}; "
           f"gpu1: {c1[-1]['status'] if c1 else '-'}")
    for cmd, name in (("reflopd status --json", "status_multigpu.json"), ("reflopd users", "users_multigpu.txt"),
                      ("reflopd usage --json", "usage_multigpu.json")):
        r = owner.sh(cmd, timeout=120)
        R.artifact(name, r["out"] + r["err"])


def replace_keys(home: Path) -> list[str]:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    done = []
    for f in [*home.glob("id_ed25519"), *home.glob("gpu-keys/*")]:
        if f.is_file():
            data = Ed25519PrivateKey.generate().private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.OpenSSH, serialization.NoEncryption())
            f.unlink()
            fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            done.append(str(f.relative_to(home)))
    return done


def run_gpu(gpu: str, version: str, stages: list[str], run_dir: Path, g, ledger: Ledger) -> dict:
    import modal
    from image import APP_NAME, owner_image
    from owner import PORT, Owner

    R = Results(run_dir, gpu, version)
    res = gpu_resources(gpu)
    timeout = SANDBOX_TIMEOUT
    if FIT_BUDGET:
        fit = res.seconds_for(ledger.remaining())
        if fit < timeout:
            log(f"{gpu}: Sandbox lifetime cut to {fit / 60:.1f} min to fit ${ledger.remaining():.2f}")
            timeout = fit
        if timeout < 20 * 60:
            R.case("budget", "sandbox", "blocked", f"only {timeout / 60:.1f} min of {gpu} left in the budget",
                   category="budget")
            return R.data
    # The other stages take about 8 minutes (T4 to B200); leave them 10.
    globals()["PYTEST_TIMEOUT"] = min(PYTEST_TIMEOUT_MAX, max(300, timeout - 10 * 60))
    R.data["facts"]["sandbox_timeout_s"] = timeout
    R.data["facts"]["pytest_timeout_s"] = PYTEST_TIMEOUT
    R.data["facts"]["pytest_dirs"] = PYTEST_DIRS
    worst = res.worst_case(timeout)
    try:
        rid = ledger.reserve(f"{run_dir.name} {gpu}", worst, {"gpu": gpu, "timeout_s": timeout,
                                                              "cpu": CPU, "mem_gib": MEM_GIB})
    except BudgetExceeded as e:
        R.case("budget", "sandbox", "blocked", str(e), category="budget")
        return R.data
    app = modal.App.lookup(APP_NAME, create_if_missing=True)
    t0 = time.time()
    sb = None
    try:
        log(f"{gpu}: starting Sandbox (worst case ${worst:.2f}, ${ledger.remaining():.2f} left)")
        try:
            sb = modal.Sandbox.create(app=app, image=owner_image(version, reflopd_binary=REFLOPD_BINARY, source_commit=src_commit()), gpu=gpu, cpu=CPU, memory=MEM_GIB * 1024,
                                      timeout=timeout, unencrypted_ports=[PORT],
                                      tags={"run": run_dir.name, "gpu": gpu})
        except Exception as e:  # noqa: BLE001
            R.case("sandbox", "create", "blocked", f"{type(e).__name__}: {e}", category="modal")
            return R.data
        R.data["facts"]["sandbox_id"] = sb.object_id
        if SOURCE:
            R.data["facts"]["source"] = SOURCE
        R.data["facts"]["sandbox_start_seconds"] = round(time.time() - t0, 1)
        if REFLOPD_BINARY is not None:
            from image import OVERRIDE
            p = sb.exec("bash", "-c", f"install -m 755 {OVERRIDE} /usr/local/bin/reflopd && reflopd version")
            p.wait()
            out = p.stdout.read() + p.stderr.read()
            R.data["facts"]["reflopd_override"] = {"path": str(REFLOPD_BINARY), "version": out.strip()[-300:]}
            R.case("sandbox", "reflopd_override", "pass" if p.returncode == 0 else "fail", out.strip()[-800:],
                   category="harness")
            if p.returncode != 0:
                return R.data
        owner = Owner(sb, weak_isolation=True)
        homes = {"root": g.root / f"homes-{gpu}"}
        homes.update(a=homes["root"] / "home-a", b=homes["root"] / "home-b")
        ref = None
        daemon_ok = False
        for stage in STAGES:
            if stage not in stages:
                continue
            if stage in ("pytest", "guest", "lifecycle", "diag", "loop") and not daemon_ok:
                R.case(stage, "stage", "blocked", "reflopd did not start", category="prerequisite")
                continue
            log(f"{gpu}: stage {stage}")
            ts = time.time()
            try:
                if stage == "info":
                    stage_info(owner, R)
                elif stage == "selftest":
                    stage_selftest(owner, R)
                elif stage == "reference":
                    ref = stage_reference(owner, R)
                elif stage == "daemon":
                    daemon_ok = stage_daemon(owner, R)
                elif stage == "pytest":
                    stage_pytest(owner, R)
                elif stage == "guest":
                    stage_guest(owner, g, R, ref, homes)
                elif stage == "lifecycle":
                    stage_lifecycle(owner, g, R, homes)
                elif stage == "diag":
                    stage_diag(owner, g, R, homes)
                elif stage == "loop":
                    stage_loop(owner, R)
                elif stage == "multigpu":
                    stage_multigpu(owner, g, R, homes, int(gpu.partition(":")[2] or 1))
                elif stage == "bench":
                    stage_bench(owner, R, version)
                elif stage == "fuzzcase":
                    stage_fuzzcase(owner, R)
            except Exception as e:  # noqa: BLE001 - record and move on to the next stage
                import traceback
                R.case(stage, "stage_exception", "fail", f"{type(e).__name__}: {e}\n{traceback.format_exc()[-2000:]}",
                       category="harness")
            R.data["stages"][stage] = round(time.time() - ts, 1)
            R.save()
        if owner.daemon is not None:
            R.artifact("reflopd.log", owner.log())
    finally:
        if sb is not None:
            try:
                sb.terminate()
            except Exception as e:  # noqa: BLE001
                log(f"{gpu}: terminate failed: {e}")
        wall = time.time() - t0
        ledger.settle(rid, res.worst_case(wall), seconds=round(wall, 1))
        R.data["wall_seconds"] = round(wall, 1)
        R.data["cost_upper_bound"] = res.worst_case(wall)
        R.data["ended"] = now()
        R.save()
        log(f"{gpu}: done in {wall / 60:.1f} min, upper bound ${res.worst_case(wall):.2f}; "
            f"${ledger.remaining():.2f} left")
    return R.data


def build_image(version: str, ledger: Ledger) -> None:
    import modal
    from image import APP_NAME, owner_image
    rid = ledger.reserve(f"image build v{version}", image_build_bound(30))
    t = time.time()
    try:
        app = modal.App.lookup(APP_NAME, create_if_missing=True)
        with modal.enable_output():
            owner_image(version, reflopd_binary=REFLOPD_BINARY, source_commit=src_commit()).build(app)
    finally:
        ledger.settle(rid, image_build_bound((time.time() - t) / 60), seconds=round(time.time() - t, 1))


def cmd_run(a) -> None:
    global SANDBOX_TIMEOUT, PYTEST_TIMEOUT, PYTEST_DIRS
    from guest import GuestEnv
    PYTEST_DIRS = a.pytest_args or PYTEST_SETS[a.pytest_set]
    globals()["PYTEST_PARTS"] = a.pytest_parts if not a.pytest_args else 0
    globals()["FIT_BUDGET"] = a.fit_budget
    globals()["GUEST_REPEAT"] = max(1, a.guest_repeat)
    if a.timeout_min:
        SANDBOX_TIMEOUT = int(a.timeout_min * 60)
    if a.cpu:
        globals()["CPU"] = a.cpu
    globals()["FUZZ_SEEDS"] = a.fuzz_seeds or ""
    globals()["FUZZ_CASES"] = a.fuzz_cases or ""
    globals()["FUZZ_BISECT"] = a.fuzz_bisect
    if a.loop_minutes:
        globals()["LOOP_MINUTES"] = tuple(float(x) for x in a.loop_minutes.split(","))
    if a.reflopd_binary and a.source:
        sys.exit("--source builds its own reflopd; drop --reflopd-binary")
    if a.reflopd_binary:
        globals()["REFLOPD_BINARY"] = Path(a.reflopd_binary).resolve()
        if not REFLOPD_BINARY.is_file():
            sys.exit(f"no such file: {REFLOPD_BINARY}")
    wheel = None
    if a.source:
        from image import build_source, commit_of
        commit = commit_of(a.source)
        log(f"building reflopd and the client wheel from {a.source} ({commit[:12]})")
        reflopd, wheel = build_source(a.version, commit)
        globals()["REFLOPD_BINARY"] = reflopd
        globals()["SOURCE"] = {"ref": a.source, "commit": commit, "wheel": wheel.name}
    gpus = a.gpus.split(",")
    unknown = [x for x in gpus if x.partition(":")[0] not in GPU_RATES]
    if unknown:
        sys.exit(f"unknown GPU types {unknown}; known: {sorted(GPU_RATES)}")
    stages = a.stages.split(",") if a.stages else STAGES
    run_id = a.run_id or time.strftime("%Y%m%d-%H%M%S")
    run_dir = RESULTS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    ledger = Ledger()
    meta = {"run_id": run_id, "version": a.version, "gpus": gpus, "stages": stages, "started": now(),
            "preflight": preflight(a.version), "reflopd_binary": str(REFLOPD_BINARY) if REFLOPD_BINARY else None, "source": SOURCE}
    if (run_dir / "run.json").exists():       # a later invocation into the same run adds GPUs
        old = json.loads((run_dir / "run.json").read_text())
        meta.update(started=old["started"], gpus=old["gpus"] + [x for x in gpus if x not in old["gpus"]])
    (run_dir / "run.json").write_text(json.dumps(meta, indent=1))
    log("building the Owner image (cached after the first build)")
    build_image(a.version, ledger)
    g = GuestEnv(a.version, root=Path(a.guest_dir) if a.guest_dir else None, keep=a.keep_guest, wheel=wheel,
                 commit=src_commit())
    log(f"Guest venv: {g.create()}")
    try:
        for gpu in gpus:
            run_gpu(gpu, a.version, stages, run_dir, g, ledger)
    finally:
        g.remove()
        meta["ended"] = now()
        meta["ledger"] = {"committed": ledger.committed(), "remaining": ledger.remaining()}
        (run_dir / "run.json").write_text(json.dumps(meta, indent=1))
    write_report(run_dir)
    log(f"report: {run_dir / 'REPORT.md'}")


# --------------------------------------------------------------------------- report
def write_report(run_dir: Path) -> Path:
    meta = json.loads((run_dir / "run.json").read_text())
    gpus = [json.loads(p.read_text()) for p in sorted(run_dir.glob("*/result.json"))]
    lines = [f"# reFLOP {meta['version']} on Modal GPUs: run {meta['run_id']}", "",
             f"Started {meta['started']}, ended {meta.get('ended', '?')}. Stages: {', '.join(meta['stages'])}.", "",
             *([f"Source: `{meta['source']['ref']}` at `{meta['source']['commit'][:12]}` (reflopd, in-container "
                f"tests and Guest client built from it; not a release).", ""] if meta.get("source") else []),
             "| GPU | device | cc | driver | pass | fail | xfail | skip | blocked | minutes | cost bound |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in gpus:
        info = d["facts"].get("owner_info") or {}
        rt, smi = info.get("torch") or {}, smi_fields(info)
        cnt = {k: sum(c["status"] == k for c in d["cases"]) for k in ("pass", "fail", "xfail", "skip", "blocked")}
        lines.append(f"| {d['gpu']} | {rt.get('device', '?')} | {rt.get('capability', '?')} | "
                     f"{smi.get('driver', '?')} | {cnt['pass']} | {cnt['fail']} | {cnt['xfail']} | "
                     f"{cnt['skip']} | {cnt['blocked']} | {d.get('wall_seconds', 0) / 60:.1f} | "
                     f"${d.get('cost_upper_bound', 0):.2f} |")
    for d in gpus:
        lines += ["", f"## {d['gpu']}", ""]
        f = d["facts"]
        if f.get("pytest"):
            p = f["pytest"]
            lines.append(f"- pytest ({f.get('pytest_dirs', PYTEST_DIRS)}): {p['passed']} passed, {p['failed']} failed, "
                         f"{p['errors']} "
                         f"errors, {p['skipped']} skipped, {p['time']:.0f} s")
        if f.get("daemon"):
            lines.append(f"- reflopd: {f['daemon'].get('runtime')}")
        if f.get("tunnel_tcp_connect_ms"):
            lines.append(f"- tunnel TCP connect ms: {f['tunnel_tcp_connect_ms']}")
        lines.append(f"- stage seconds: {d.get('stages')}")
        lines += ["", "| stage | case | status | category | detail |", "|---|---|---|---|---|"]
        for c in d["cases"]:
            if c["status"] == "pass" and c["stage"].startswith("ops/"):
                continue
            det = c["detail"].replace("|", "\\|").replace("\n", " ")[:300]
            lines.append(f"| {c['stage']} | {c['id']} | {c['status']} | {c['category']} | {det} |")
        passed_ops = [c["id"] for c in d["cases"] if c["status"] == "pass" and c["stage"].startswith("ops/")]
        if passed_ops:
            lines += ["", f"Workloads matching native CUDA ({len(passed_ops)}): {', '.join(passed_ops)}"]
    p = run_dir / "REPORT.md"
    p.write_text("\n".join(lines) + "\n")
    return p


def cmd_cleanup(_a) -> None:
    import modal
    from image import APP_NAME
    try:
        app = modal.App.lookup(APP_NAME)
    except Exception as e:  # noqa: BLE001
        print(f"no app {APP_NAME}: {e}")
        return
    n = 0
    for sb in modal.Sandbox.list(app_id=app.app_id):
        if sb.poll() is None:
            sb.terminate()
            n += 1
    print(f"terminated {n} running Sandboxes of {APP_NAME}")
    left = [sb.object_id for sb in modal.Sandbox.list(app_id=app.app_id) if sb.poll() is None]
    print(f"still running: {left}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("preflight")
    sp.add_argument("--version", default=DEFAULT_VERSION)
    se = sub.add_parser("estimate")
    se.add_argument("--gpus", default="T4,L4,A100-40GB,H100,B200")
    se.add_argument("--minutes", type=float, default=40)
    sr = sub.add_parser("run")
    sr.add_argument("--gpus", required=True, help="comma-separated Modal GPU types, run one after another")
    sr.add_argument("--version", default=DEFAULT_VERSION)
    sr.add_argument("--stages", help=f"subset of {','.join(STAGES)}")
    sr.add_argument("--run-id")
    sr.add_argument("--guest-dir", help="reuse this directory for the Guest venv")
    sr.add_argument("--keep-guest", action="store_true", help="keep the Guest venv and client homes (keys!)")
    sr.add_argument("--timeout-min", type=float, help=f"hard Sandbox lifetime (default {SANDBOX_TIMEOUT // 60})")
    sr.add_argument("--reflopd-binary", help="test this local reflopd build (same version) instead of the release's")
    sr.add_argument("--source", metavar="REF",
                    help="test a git ref of this checkout: reflopd, in-container tests and Guest client built from it "
                         "(its version and runtime lock must be --version's)")
    sr.add_argument("--fuzz-cases", help="SEED:CASE,... graph-fuzz failures for the fuzzcase stage to pin down")
    sr.add_argument("--fuzz-bisect", action="store_true",
                    help="fuzzcase: find the earlier case each failure needs (bisection) instead")
    sr.add_argument("--fuzz-seeds", help="REFLOP_FUZZ_SEED for the fuzz tests (default: theirs, 1,2,3,4)")
    sr.add_argument("--loop-minutes", metavar="FULL,TIGHT",
                    help=f"the loop stage's two phases in minutes (default {','.join(map(str, LOOP_MINUTES))})")
    sr.add_argument("--cpu", type=int, help=f"Sandbox CPU cores (default {CPU})")
    sr.add_argument("--pytest-set", choices=sorted(PYTEST_SETS), default="full", help="which pytest selection to run")
    sr.add_argument("--pytest-args", metavar="ARGS",
                    help="run pytest on these paths and options instead of a --pytest-set (e.g. 'tests/x.py -k y')")
    sr.add_argument("--pytest-parts", type=int, default=0, metavar="N",
                    help="run the --pytest-set as N parallel processes, then the tests that measure GPU memory or "
                         "time alone; same tests, fewer GPU minutes (use with --cpu 8)")
    sr.add_argument("--guest-repeat", type=int, default=1,
                    help="run the guest workloads this many times in one session pairing (catch intermittent results)")
    sr.add_argument("--fit-budget", action="store_true",
                    help="shrink the Sandbox lifetime so its worst case fits the remaining budget")
    rp = sub.add_parser("report")
    rp.add_argument("--run-id", required=True)
    lg = sub.add_parser("ledger", help="show the ledger, or rebase it on Modal's bill")
    lg.add_argument("--rebase-billed", type=float,
                    help="replace the upper bounds so far with this billed total (modal billing report) ...")
    lg.add_argument("--margin", type=float, default=1.5, help="... plus this much for billing lag")
    sub.add_parser("cleanup")
    a = p.parse_args()
    if a.cmd == "preflight":
        print(json.dumps(preflight(a.version), indent=1))
    elif a.cmd == "estimate":
        print(json.dumps(estimate(a.gpus.split(","), a.minutes), indent=1))
    elif a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "report":
        print(write_report(RESULTS / a.run_id))
    elif a.cmd == "ledger":
        L = Ledger()
        if a.rebase_billed is not None:
            L.rebase(a.rebase_billed, a.margin, "modal billing report")
        print(json.dumps({k: v for k, v in L.summary().items() if k != "entries"}, indent=1))
    elif a.cmd == "cleanup":
        cmd_cleanup(a)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
