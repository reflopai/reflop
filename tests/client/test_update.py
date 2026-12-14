# SPDX-License-Identifier: Apache-2.0
"""`reflop update` picks the right installer for how reflop was installed,
never downgrades, and installs only files that match the signed release."""

import hashlib
import sys

import pytest
from reflop import update as up

WHEEL = b"wheel-bytes"
SHA = hashlib.sha256(WHEEL).hexdigest()
SDIST_SHA = "b" * 64


def lock_text(version, hashes):
    files = "\n".join(f'    {{ url = "https://files.pythonhosted.org/x", hash = "sha256:{h}" }},' for h in hashes)
    return f'''version = 1

[[package]]
name = "numpy"
version = "2.0.0"
source = {{ registry = "https://pypi.org/simple" }}
wheels = [
    {{ url = "https://files.pythonhosted.org/n", hash = "sha256:{"c" * 64}" }},
]

[[package]]
name = "reflop"
version = "{version}"
source = {{ registry = "https://pypi.org/simple" }}
dependencies = [
    {{ name = "numpy" }},
]
wheels = [
{files}
]
'''


@pytest.fixture
def release(monkeypatch):
    """A signed release 9.9.9 whose wheel is WHEEL; installs are recorded."""
    calls = []
    state = {"installed": "9.9.9", "pypi": SHA}
    monkeypatch.setattr(up, "latest", lambda: "v9.9.9")
    # The build names the Python files with the PEP 440 version (9.9.9rc1).
    monkeypatch.setattr(up, "signed_sums", lambda tag: {f"reflop-{up.python_version(tag[1:])}-py3-none-any.whl": SHA,
                                                         f"reflop-{up.python_version(tag[1:])}.tar.gz": SDIST_SHA})
    monkeypatch.setattr(up, "pypi_sha256", lambda v, f: state["pypi"])
    monkeypatch.setattr(up, "_get", lambda url: WHEEL)
    monkeypatch.setattr(up, "_installed_version", lambda: state["installed"])
    monkeypatch.setattr(up.shutil, "which", lambda n: "/usr/bin/uv" if n == "uv" else None)
    monkeypatch.setattr("reflop.__version__", "0.1.6")
    monkeypatch.setattr(up, "_has_pip", lambda: True)

    def run(cmd):
        calls.append(cmd)
        return state.get("on_run", lambda c: 0)(cmd)

    monkeypatch.setattr(up, "_run", run)
    return calls, state


def uv_project(tmp_path, monkeypatch, version="0.1.6"):
    proj = tmp_path / "proj"
    (proj / ".venv").mkdir(parents=True)
    (proj / "pyproject.toml").write_text('[project]\nname = "p"\nversion = "0"\ndependencies = ["reflop"]\n')
    (proj / "uv.lock").write_text(lock_text(version, ["a" * 64]))
    monkeypatch.setattr(sys, "prefix", str(proj / ".venv"))
    return proj


def test_install_kind(tmp_path, monkeypatch):
    assert up.install_kind("/home/u/.local/share/uv/tools/reflop") == ("uv-tool", None)
    assert up.install_kind("/home/u/.local/share/pipx/venvs/reflop") == ("pipx", None)
    assert up.install_kind("/home/u/.local/share/reflop/client-venv") == ("private", None)
    assert up.install_kind("/home/u/proj/.venv") == ("venv", None)
    proj = uv_project(tmp_path, monkeypatch)
    assert up.install_kind(str(proj / ".venv")) == ("uv-project", str(proj))
    # A uv project whose lock does not list reflop (installed with `uv pip`).
    (proj / "uv.lock").write_text('version = 1\n\n[[package]]\nname = "numpy"\nversion = "2.0.0"\n')
    assert up.install_kind(str(proj / ".venv")) == ("venv", None)


def test_lock_entry():
    assert up.lock_entry(lock_text("1.2.3", ["a" * 64, "d" * 64])) == ("1.2.3", {"a" * 64, "d" * 64})
    assert up.lock_entry('version = 1\n\n[[package]]\nname = "reflopx"\nversion = "1"\n') is None


def test_never_downgrades(release, monkeypatch, capsys):
    calls, _ = release
    for cur in ("9.9.9", "10.0.0"):
        monkeypatch.setattr("reflop.__version__", cur)
        assert up.update() == 0
    assert calls == []
    assert "up to date" in capsys.readouterr().out


def test_a_pre_release_updates_to_its_release(release, tmp_path, monkeypatch):
    calls, _ = release
    monkeypatch.setattr(sys, "prefix", "/home/u/.local/share/reflop/client-venv")
    for cur in ("9.9.9-rc1", "9.9.9rc1"):
        monkeypatch.setattr("reflop.__version__", cur)
        calls.clear()
        assert up.update() == 0 and len(calls) == 1


def test_version_order():
    order = ["0.6.2", "0.7.0-alpha", "0.7.0-alpha.1", "0.7.0-alpha.beta", "0.7.0-rc.2", "0.7.0-rc.10",
             "0.7.0-rc1", "0.7.0", "0.7.1", "0.10.0", "1.0.0"]
    keys = [up.version_key(v) for v in order]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    assert up.version_key("v0.7.0+build.1") == up.version_key("0.7.0")
    assert up.version_key("0.7") is None and up.version_key("dev") is None


def test_uv_project_upgrades_the_lock_then_syncs(release, tmp_path, monkeypatch):
    calls, state = release
    proj = uv_project(tmp_path, monkeypatch)

    def on_run(cmd):
        if cmd[1] == "lock":
            (proj / "uv.lock").write_text(lock_text("9.9.9", [SHA, SDIST_SHA]))
        return 0

    state["on_run"] = on_run
    assert up.update() == 0
    assert [c[1] for c in calls] == ["lock", "sync"]
    assert calls[0][-2:] == ["--upgrade-package", "reflop"] and "--inexact" in calls[1]
    assert up.lock_entry((proj / "uv.lock").read_text())[0] == "9.9.9"


def test_uv_project_lock_with_unsigned_hash_is_restored(release, tmp_path, monkeypatch):
    calls, state = release
    proj = uv_project(tmp_path, monkeypatch)
    old = (proj / "uv.lock").read_text()
    state["on_run"] = lambda cmd: (proj / "uv.lock").write_text(lock_text("9.9.9", ["e" * 64])) and 0
    with pytest.raises(RuntimeError, match="do not match the signed release"):
        up.update()
    assert (proj / "uv.lock").read_text() == old
    assert [c[1] for c in calls] == ["lock"]


def test_uv_project_pinned_below_the_release(release, tmp_path, monkeypatch, capsys):
    calls, state = release
    proj = uv_project(tmp_path, monkeypatch)
    old = (proj / "uv.lock").read_text()
    assert up.update() == 1  # the fake `uv lock` leaves reflop at 0.1.6
    assert (proj / "uv.lock").read_text() == old
    assert "uv add 'reflop>=9.9.9'" in capsys.readouterr().err
    assert [c[1] for c in calls] == ["lock"]


def test_uv_project_waits_for_pypi(release, tmp_path, monkeypatch):
    calls, state = release
    uv_project(tmp_path, monkeypatch)
    state["pypi"] = None
    with pytest.raises(RuntimeError, match="not on PyPI yet"):
        up.update()
    state["pypi"] = "f" * 64
    with pytest.raises(RuntimeError, match="does not match the signed release"):
        up.update()
    assert calls == []


def test_uv_tool_installs_the_verified_wheel(release, tmp_path, monkeypatch):
    # The checked file, as for every other install; it stays for
    # `uv tool upgrade --reinstall`.
    calls, state = release
    monkeypatch.setattr(sys, "prefix", "/home/u/.local/share/uv/tools/reflop")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    wheels = tmp_path / "reflop" / "wheels"
    wheels.mkdir(parents=True)
    (wheels / "reflop-0.1.6-py3-none-any.whl").write_bytes(b"old")
    (wheels / "other.whl").write_bytes(b"x")
    assert up.update() == 0
    path = wheels / "reflop-9.9.9-py3-none-any.whl"
    assert calls == [["/usr/bin/uv", "tool", "install", "--force", str(path)]]
    assert path.read_bytes() == WHEEL
    assert sorted(f.name for f in wheels.iterdir()) == ["other.whl", path.name]
    # PyPI is not asked.
    calls.clear()
    state["pypi"] = None
    assert up.update() == 0 and calls == [["/usr/bin/uv", "tool", "install", "--force", str(path)]]
    calls.clear()
    monkeypatch.setattr(up, "_get", lambda url: b"tampered")
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        up.update()
    assert calls == [] and path.read_bytes() == WHEEL


def test_plain_venv_installs_the_verified_wheel(release, monkeypatch):
    calls, _ = release
    monkeypatch.setattr(sys, "prefix", "/home/u/proj/.venv")
    monkeypatch.setenv("VIRTUAL_ENV", "/home/u/proj/.venv")
    assert up.update() == 0
    assert calls[0][:3] == ["/usr/bin/uv", "pip", "install"] and calls[0][-1].endswith("reflop-9.9.9-py3-none-any.whl")
    # uv's --upgrade is eager: it would move torch, numpy and every other
    # dependency to its newest release.
    assert not any(a.startswith("--upgrade") for a in calls[0])
    monkeypatch.setattr(up, "_get", lambda url: b"tampered")
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        up.update()


def test_reports_an_update_that_did_not_take(release, monkeypatch, capsys):
    _, state = release
    monkeypatch.setattr(sys, "prefix", "/home/u/.local/share/reflop/client-venv")
    state["installed"] = "0.1.6"
    assert up.update() == 1
    assert "expected 9.9.9" in capsys.readouterr().err


def test_downloads_refuse_a_redirect_to_plain_http():
    """A redirect cannot move a download off TLS (BUGS #74); a loopback
    mirror over http still works, as REFLOP_UPDATE_URL allows."""
    import http.server
    import threading
    import urllib.error

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/to-http":
                self.send_response(302)
                self.send_header("Location", "http://mirror.invalid/checksums.txt")
                self.end_headers()
            elif self.path == "/to-local":
                self.send_response(302)
                self.send_header("Location", "/file")
                self.end_headers()
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        with pytest.raises(urllib.error.URLError, match="https only"):
            up._get(base + "/to-http")
        assert up._get(base + "/to-local") == b"ok"
    finally:
        srv.shutdown()


def test_unactivated_venv_without_pip_installs_with_uv(release, monkeypatch):
    # GH#271: `uv venv` makes venvs without pip, and `.venv/bin/reflop update`
    # without activation ran `python -m pip` there. --python names the venv.
    calls, _ = release
    monkeypatch.setattr(sys, "prefix", "/home/u/proj/.venv")
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.setattr(up, "_has_pip", lambda: False)
    assert up.update() == 0
    assert calls[0][:5] == ["/usr/bin/uv", "pip", "install", "--python", sys.executable]
    assert calls[0][-1].endswith("reflop-9.9.9-py3-none-any.whl")


def test_pip_outside_a_venv(release, monkeypatch):
    calls, _ = release
    monkeypatch.setattr(sys, "prefix", sys.base_prefix)
    assert up.update() == 0
    assert calls[0][:5] == [sys.executable, "-m", "pip", "install", "--upgrade"]


def test_no_installer_is_refused_before_the_download(release, monkeypatch):
    calls, _ = release
    monkeypatch.setattr(up.shutil, "which", lambda n: None)
    monkeypatch.setattr(up, "_has_pip", lambda: False)

    def no_download(url):
        raise AssertionError(f"downloaded {url}")

    monkeypatch.setattr(up, "_get", no_download)
    monkeypatch.setattr(up, "signed_sums", no_download)
    monkeypatch.setattr(sys, "prefix", "/home/u/proj/.venv")
    with pytest.raises(RuntimeError, match="has no pip, and uv is not on PATH"):
        up.update()
    monkeypatch.setattr(sys, "prefix", "/home/u/.local/share/uv/tools/reflop")
    with pytest.raises(RuntimeError, match="installed as a uv tool, but uv is not on PATH"):
        up.update()
    assert calls == []


def test_pre_release_files_have_pep440_names(release, tmp_path, monkeypatch, capsys):
    # GH#280: the build names v9.9.9-rc1's wheel reflop-9.9.9rc1-…; the
    # updater looked for reflop-9.9.9-rc1-… and refused the release.
    calls, state = release
    state["installed"] = "9.9.9rc1"
    monkeypatch.setattr(sys, "prefix", "/home/u/proj/.venv")
    assert up.update(version="v9.9.9-rc1") == 0
    assert calls[0][-1].endswith("/reflop-9.9.9rc1-py3-none-any.whl")
    assert "reflop==9.9.9rc1" in capsys.readouterr().out
    calls.clear()
    monkeypatch.setattr(sys, "prefix", "/home/u/.local/share/uv/tools/reflop")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert up.update(version="9.9.9-rc1") == 0
    assert calls[0][-1].endswith("/reflop-9.9.9rc1-py3-none-any.whl")
    # A uv project asks for the pin in the form uv.lock records.
    calls.clear()
    uv_project(tmp_path, monkeypatch)
    assert up.update(version="v9.9.9-rc1") == 1
    assert "uv add reflop==9.9.9rc1" in capsys.readouterr().err and calls == []


def test_release_tags():
    for tag in ("v0.8.3", "v10.0.0", "v0.9.0-rc1", "v0.9.0-a0", "v0.9.0-b12"):
        assert up.TAG.match(tag), tag
    # The build would name these differently or not at all (PEP 440), and
    # release.yml refuses them.
    for tag in ("v0.9.0-rc.1", "v0.9.0-beta1", "v0.9.0-RC1", "v0.9.0-dev1", "v0.9.0+build", "v0.09.0",
                "v0.9.0-rc01", "v0.9", "0.9.0"):
        assert not up.TAG.match(tag), tag
    with pytest.raises(RuntimeError, match="pre-release such as v0.9.0-rc1"):
        up.update(version="v0.9.0-rc.1")


def test_python_version_is_what_the_build_names():
    packaging = pytest.importorskip("packaging.version")
    for v in ("0.8.3", "10.0.0", "0.9.0-rc1", "0.9.0-a0", "0.9.0-b12", "1.2.3-rc10"):
        assert up.TAG.match("v" + v)
        assert up.python_version(v) == str(packaging.Version(v))
