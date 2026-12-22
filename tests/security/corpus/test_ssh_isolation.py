# SPDX-License-Identifier: Apache-2.0
"""SSH pipe mode and the user's ssh configuration (ADR-195): only what reaches
the host is taken from it. `ssh -G` prints what ssh would do and connects to
nothing."""

import shlex
import shutil
import subprocess

import pytest
from reflop import client
from reflop._sshhost import _files, _jump
from reflop.errors import ReflopError

SSH = shutil.which("ssh")
pytestmark = pytest.mark.skipif(SSH is None, reason="needs ssh")
KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAILs7graug4rm/Iz4hvKqazO5MLF8HcSzVedtFmkYjbTH"
CONFIG = """\
Host gpu
  HostName real.example
  Port 2222
  User bob
  ConnectTimeout 7
  ProxyJump alice@jump.example:2200,al+ice@second%h
Host *
  SendEnv LANG LC_* SECRET_*
  SetEnv WHO=me
  IdentityFile ~/.ssh/personal
  CertificateFile ~/.ssh/personal-cert.pub
  KnownHostsCommand /usr/bin/printf x
  UserKnownHostsFile /elsewhere
  VerifyHostKeyDNS yes
  ControlMaster auto
  ControlPath /tmp/cm-%C
  RemoteCommand other
  Tunnel yes
  ForwardAgent yes
  HostKeyAlgorithms ssh-rsa
"""


@pytest.fixture
def user_config(tmp_path, monkeypatch):
    """An ssh whose per-user configuration file is ours."""
    monkeypatch.setenv("REFLOP_CLIENT_HOME", str(tmp_path / "home"))
    ssh, cfg = tmp_path / "ssh", tmp_path / "config"
    ssh.write_text(f'#!/bin/sh\ncase " $* " in *" -F none "*) exec {shlex.quote(SSH)} "$@";; esac\n'
                   f'exec {shlex.quote(SSH)} -F {shlex.quote(str(cfg))} "$@"\n')
    ssh.chmod(0o700)
    (tmp_path / "k").touch()
    monkeypatch.setenv("REFLOP_SSH_COMMAND", str(ssh))

    def write(text):
        cfg.write_text(text)
        return ssh
    return write


def _does(cmd):
    """What ssh makes of the argv: name -> values."""
    p = subprocess.run([cmd[0], "-G", *cmd[1:]], capture_output=True, text=True, stdin=subprocess.DEVNULL, check=True)
    out = {}
    for line in p.stdout.splitlines():
        k, _, v = line.partition(" ")
        out.setdefault(k, []).append(v)
    return out


@pytest.mark.parametrize("pinned", [True, False])
def test_only_what_reaches_the_host_is_kept(tmp_path, user_config, pinned):
    ssh = user_config(CONFIG)
    s = _does(client.ssh_command("gpu", tmp_path / "k", "ab" * 32, [KEY] if pinned else []))
    assert (s["hostname"], s["port"], s["user"], s["connecttimeout"]) == (["real.example"], ["2222"], ["bob"], ["7"])
    assert s["proxycommand"] == [f"{shlex.quote(str(ssh))} -l al+ice -J alice@jump.example:2200 -W '[%h]:%p' -- second%h"]
    assert s["identityfile"] == [str(tmp_path / "k")] and "certificatefile" not in s
    assert "sendenv" not in s and "setenv" not in s and "controlpath" not in s and "remotecommand" not in s
    assert s["controlmaster"] == ["false"] and s["tunnel"] == ["false"] and s["forwardagent"] == ["no"]
    assert s["preferredauthentications"] == ["publickey"]
    # Unpinned pairings rely on the user's own known hosts.
    assert ("knownhostscommand" in s) == (not pinned)
    assert s["verifyhostkeydns"] == ["false" if pinned else "true"]
    assert (s["userknownhostsfile"] == ["/elsewhere"]) == (not pinned)
    assert not any(a.lower().startswith("hostkeyalgorithms") for a in client.ssh_command(
        "gpu", tmp_path / "k", "ab" * 32, [KEY] if pinned else []))


def test_a_proxy_command_is_kept_as_written(tmp_path, user_config):
    user_config("Host *\n  ProxyCommand cloudflared access ssh --hostname %h --port '%p'\n")
    s = _does(client.ssh_command("me@gpu.example", tmp_path / "k", "ab" * 32, [KEY], 2200))
    assert s["proxycommand"] == ["cloudflared access ssh --hostname %h --port '%p'"]
    assert s["port"] == ["2200"] and s["user"] == ["me"]


def test_no_configuration_adds_nothing(tmp_path, user_config):
    user_config("")
    cmd = client.ssh_command("me@gpu.example", tmp_path / "k", "ab" * 32, [KEY])
    kept = [a for a in cmd if a.split("=")[0].islower() and "=" in a]
    assert kept == ["hostname=gpu.example", "port=22", "user=me"]


@pytest.mark.parametrize("host", ["a b", "x;touch y", "$(id)", "`id`", "it's"])
def test_a_jump_host_is_one_argument(host):
    line = _jump("/opt/my ssh/ssh", "first," + host).replace("%h", "h").replace("%p", "1")
    assert shlex.split(line) == ["/opt/my ssh/ssh", "-J", "first", "-W", "[h]:1", "--", host]


@pytest.mark.parametrize("hops, args", [
    ("h", ["h"]), ("u@h:22", ["-l", "u", "-p", "22", "h"]), ("a@b@[fe80::1]:99", ["-l", "a@b", "-p", "99", "fe80::1"]),
    ("[1.2.3.4]", ["1.2.3.4"]), ("x@y:1,z,jump-%h:2", ["-p", "2", "-J", "x@y:1,z", "jump-%h"]),
])
def test_the_last_jump_host_in_the_forms_ssh_prints(hops, args):
    got = shlex.split(_jump("/opt/100% ssh", hops))
    assert got[0] == "/opt/100%% ssh"  # a path, so no token in it
    assert [a for a in got[1:] if a not in ("-W", "[%h]:%p", "--")] == args


def test_a_file_that_does_not_exist_keeps_its_name():
    # Split up, "hosts" would be a file in the current directory.
    assert _files("userknownhostsfile", "/a/my known hosts ~/b /c") == '"/a/my known hosts" ~/b /c'
    assert _files("globalknownhostsfile", "none") == "none"


def test_a_broken_configuration_is_named(tmp_path, user_config):
    user_config("Host *\n  NoSuchOption yes\n")
    with pytest.raises(ReflopError, match="cannot read its settings for me@gpu.*NoSuchOption|nosuchoption"):
        client.ssh_command("me@gpu", tmp_path / "k", "ab" * 32, [KEY])


def test_printed_values_are_read_back_as_they_were(tmp_path, user_config):
    # `ssh -G` prints a host name with its "%" expanded and file names without their quotes; ssh then reads both again.
    spaced, plain = tmp_path / "my known hosts", tmp_path / "of%h"
    spaced.write_text(f"[fe80::1%lo]:2222 {KEY}\n")
    plain.touch()
    twice = str(plain).replace("%", "%%")
    ssh = user_config(f'Host gpu\n  HostName fe80::1%%lo\n  Port 2222\n  User "Jane Doe"\n'
                      f'  UserKnownHostsFile "{twice}" "{spaced}" /not/there\n  GlobalKnownHostsFile "{plain}"\n')
    cmd = client.ssh_command("gpu", tmp_path / "k", "ab" * 32, [])
    s = _does(cmd)
    assert s["hostname"] == ["fe80::1%lo"] and s["userknownhostsfile"] == [f"{plain} {spaced} /not/there"]
    assert s["user"] == ["Jane Doe"] and s["globalknownhostsfile"] == [str(plain)]
    twice = f'"{twice}"' if " " in twice else twice
    assert f'userknownhostsfile={twice} "{spaced}" /not/there' in cmd
    p = subprocess.run([ssh, "-o", "ConnectTimeout=2", *cmd[1:]], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert p.returncode == 255 and "percent_expand" not in p.stderr


def test_the_probes_name_the_command(tmp_path, monkeypatch):
    # Newer ssh versions can choose settings by it ("Match command", "Match sessiontype").
    log, ssh = tmp_path / "log", tmp_path / "ssh"
    ssh.write_text(f'#!/bin/sh\necho "$*" >> {shlex.quote(str(log))}\n')
    ssh.chmod(0o700)
    monkeypatch.setenv("REFLOP_CLIENT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("REFLOP_SSH_COMMAND", str(ssh))
    client.ssh_command("gpu", tmp_path / "k", "ab" * 32, [KEY])
    assert log.read_text().splitlines() == ["-G -o RemoteCommand=none -- gpu reflop-stdio", "-G -F none -- gpu reflop-stdio"]


@pytest.mark.parametrize("pinned", [True, False])
def test_keys_the_user_revoked_stay_revoked(tmp_path, user_config, pinned):
    revoked = tmp_path / "revoked%h keys"
    revoked.write_text(KEY + "\n")
    twice = str(revoked).replace("%", "%%")
    user_config(f'Host *\n  RevokedHostKeys "{twice}"\n  RequiredRSASize 3072\n')
    s = _does(client.ssh_command("gpu", tmp_path / "k", "ab" * 32, [KEY] if pinned else []))
    assert s["revokedhostkeys"] == [str(revoked)] and s["requiredrsasize"] == ["3072"]


@pytest.mark.parametrize("asked, passed", [("a%b", "al%%realm"), ("a%%b", "al%realm")])
def test_a_percent_in_the_user_name(tmp_path, monkeypatch, asked, passed):
    # Newer ssh versions expand it, and older ones do not.
    ssh = tmp_path / "ssh"
    ssh.write_text(f"#!/bin/sh\ncase \" $* \" in *User=a%%b*) echo 'user {asked}';; *) echo 'user al%realm';; esac\n")
    ssh.chmod(0o700)
    monkeypatch.setenv("REFLOP_CLIENT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("REFLOP_SSH_COMMAND", str(ssh))
    assert f"user={passed}" in client.ssh_command("gpu", tmp_path / "k", "ab" * 32, [KEY])
