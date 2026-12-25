# SPDX-License-Identifier: Apache-2.0
"""Offline checks of the live suite in benchmark/ (it runs against a real reflopd, never in CI): what it publishes
carries nothing private, the report reproduces the committed tables, and its Owner guards hold."""

from __future__ import annotations

import importlib
import inspect
import json
import os
import re
import stat
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[2] / "benchmark"
# report dir, NEW run, OLD run, generated rows that pin the tables
REPORTS = [
    ("2026-11-28", "2026-11-28_00-00-27", "2026-11-21_16-09-26",
     ("| TOTAL | 662 | 6 | 14 | 0 | 4 nonzero | 3921 | 657 | 17 | 22 | 0 | 8 nonzero | 3976 |",
      "| capture | resident | 30 | -21.2% |")),
    ("2026-11-28-0.4.4", "2026-11-28_18-17-58", "2026-11-28_00-00-27",
     ("| TOTAL | 683 | 0 | 14 | 20 | 0 nonzero | 3564 | 662 | 6 | 14 | 0 | 4 nonzero | 3921 |",
      "| capture | resident | 30 | -2.3% |")),
    ("2026-11-28-0.4.5", "2026-11-28_23-59-43", "2026-11-28_18-17-58",
     ("| TOTAL | 683 | 0 | 14 | 20 | 0 nonzero | 3202 | 683 | 0 | 14 | 20 | 0 nonzero | 3564 |",
      "| capture | resident | 30 | -4.8% |",
      # b02 wrote "torch.bfloat16", b03 "bfloat16": the matmul table still joins them.
      "| bfloat16 | 8192 | 68.15 | 68.19 | 61.77 | 58.54 | 69.41 | 65.79 | 90.64 | 1 |")),
    ("2026-12-02-0.6.0", "2026-12-02_00-10-42", "2026-11-28_23-59-43",
     ("| TOTAL | 684 | 0 | 14 | 20 | 0 nonzero | 3183 | 683 | 0 | 14 | 20 | 0 nonzero | 3202 |",
      "| capture | resident | 30 | -7.6% |",
      "| bfloat16 | 8192 | 68.21 | 68.15 | 61.02 | 61.77 | 69.33 | 69.41 | 89.47 | 1 |")),
    # A higher-latency run (15.5 ms round trip), published on purpose; the README's numbers never come from it.
    ("2026-12-06-0.7.0-high-latency", "2026-12-06_18-34-26", "2026-12-02_00-10-42",
     ("| TOTAL | 698 | 0 | 14 | 22 | 0 nonzero | 3616 | 684 | 0 | 14 | 20 | 0 nonzero | 3183 |",
      "| capture | resident | 33 | +24.0% | -55.2% | +137.0% | 38.36 | 56.88 | 1.192 | 0.5626 | +104.9% | -0.3% |",
      "| bfloat16 | 8192 | 68.35 | 68.21 | 53.34 | 61.02 | 69.37 | 69.33 | 78.04 | 1 |")),
    # One machine over loopback (the rest), each compared with no earlier run.
    ("2026-12-11-0.8.0-local", "2026-12-11_16-00-11", None,
     ("| TOTAL | 716 | 1 | 14 | 3 | 1 nonzero | 2235 |",
      "| capture | resident | 33 |  |  |  | 93.41 |  | 0.1512 |  |  |  |",
      "| bfloat16 | 8192 | 62.9 |  | 61.55 |  | 63.94 |  | 97.86 | 1 |")),
    ("2026-12-13-0.8.2-local", "2026-12-13_04-25-59", None,
     ("| TOTAL | 717 | 0 | 14 | 3 | 0 nonzero | 2201 |",
      "| capture | resident | 33 |  |  |  | 93.62 |  | 0.1319 |  |  |  |",
      "| bfloat16 | 8192 | 62.88 |  | 62.16 |  | 64.08 |  | 98.85 | 1 |")),
    ("2026-12-18-0.9.0-local", "2026-12-18_17-47-41", None,
     ("| TOTAL | 1093 | 0 | 137 | 3 | 0 nonzero | 2238 |",
      "| capture | resident | 33 |  |  |  | 93.18 |  | 0.1334 |  |  |  |",
      "| bfloat16 | 8192 | 66.9 |  | 65.41 |  | 67.95 |  | 97.77 | 1 |")),
    ("2026-12-25-0.9.8-local", "2026-12-25_07-45-06", None,
     ("| TOTAL | 1092 | 1 | 137 | 3 | 1 nonzero | 2207 |",
      "| capture | resident | 33 |  |  |  | 93.04 |  | 0.142 |  |  |  |",
      "| bfloat16 | 8192 | 68.24 |  | 66.33 |  | 68.68 |  | 97.2 | 1 |")),
]


@pytest.fixture
def live(tmp_path, monkeypatch):
    """Import benchmark/live with its results and scratch directories under tmp_path."""
    monkeypatch.setenv("E2E_RESULTS", str(tmp_path / "results"))
    monkeypatch.setenv("E2E_SCRATCH", str(tmp_path / "scratch"))
    for k in ("E2E_OWNER_SSH", "E2E_LOCAL", "E2E_OWNER_HOME", "E2E_GUEST_IDENTITY", "E2E_NO_OWNER"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.syspath_prepend(str(BENCH))
    for m in [m for m in sys.modules if m == "live" or m.startswith("live.")]:
        del sys.modules[m]
    import live.harness
    import live.owner
    import live.report
    import live.sanitize

    yield live
    for m in [m for m in sys.modules if m == "live" or m.startswith("live.")]:
        del sys.modules[m]


PRIVATE = {"server": "myowner-box", "ssh": "myowner", "ip4": "100.64.12.34", "lan": "192.168.7.9",
           "ip6": "fd7a:115c:a1e0::12", "uuid": "gpu-0a1b2c3d-1111-2222-3333-444455556666",
           "mac_home": "/Users/somebody/proj", "linux_home": "/home/someone/.local/share/reflop/runtime/cu1/python",
           "tmp": "/tmp/build-1000/-home-someone-proj/x",
           "ssh_key": "AAAAC3NzaC1lZDI1NTE5AAAAIPa9pkafn3eM+om8wtjnU9ucFakeFakeFakeFakeFake",
           "invite": "reflop1-AbCd.EfGh_1234~xyz", "magicdns": "owner-box.tail12ab.ts.net",
           "short_uuid": "gpu-9f8e7d6c-5b4a", "root_home": "/root/.local/share/reflop",
           "win_home": "C:\\Users\\winperson\\proj", "guest_host": "guestbox-17"}


def fake_run(d: Path):
    d.mkdir(parents=True)
    run = {"run_id": "r1", "versions": {"reflop_client": "9.9.9", "torch": "2.15.0"},
           "settings": {"server": PRIVATE["server"], "owner_ssh": PRIVATE["ssh"]},
           "reflop_status": f"* {PRIVATE['server']} online at {PRIVATE['ip4']}:7460",
           "reflopd_status_start": "anything", "reflopd_status_end": None,
           "owner_gpu_start": {"gpus": [{"name": "Card"}], "processes": [
               {"pid": 7, "user": "someone", "cmd": PRIVATE["linux_home"] + "/bin/python3", "used_memory_mib": 9.0,
                "reflop_worker": True}]},
           "network_start": {"ping_ms": {"avg": 3.2}, "interface": "en0", "tailscale": {"peer": "peer-host", "path": "direct",
                                                         "addr": PRIVATE["lan"] + ":41641"}},
           "suites": [{"suite": "a01_cli", "exit_code": 0, "seconds": 1.0, "counts": {"pass": 1}}]}
    (d / "run.json").write_text(json.dumps(run))
    detail = (f"paired with {PRIVATE['ssh']} via {PRIVATE['ip6']} on {PRIVATE['uuid']} at 12:34:56; "
              f"File \"{PRIVATE['mac_home']}/x.py\"; key in {PRIVATE['tmp']}; e2e-alice ok; torch 2.15.0; "
              f"ssh-ed25519 {PRIVATE['ssh_key']} me@{PRIVATE['guest_host']}; invite {PRIVATE['invite']}; "
              f"via {PRIVATE['magicdns']}; {PRIVATE['short_uuid']}…; {PRIVATE['root_home']}/x; "
              f"{PRIVATE['win_home']}\\y.py")
    (d / "a01_cli.json").write_text(json.dumps({"suite": "a01_cli", "description": "a01", "meta": {},
                                                "cases": [{"id": "c", "status": "pass", "detail": detail}],
                                                "metrics": []}))
    (d / "logs").mkdir()
    (d / "logs" / "owner_commands.log").write_text(PRIVATE["ip4"])


def test_sanitize_removes_what_a_run_records(live, tmp_path, monkeypatch):
    # The sanitizer runs on the Guest that ran the suite: its host name is private too.
    monkeypatch.setattr(live.sanitize.socket, "gethostname", lambda: PRIVATE["guest_host"] + ".local")
    fake_run(tmp_path / "raw")
    live.sanitize.sanitize_run(tmp_path / "raw", tmp_path / "pub")
    text = "".join(f.read_text() for f in (tmp_path / "pub").rglob("*") if f.is_file())
    for what, v in PRIVATE.items():
        assert v not in text, what
    assert "peer-host" not in text and "someone" not in text and "somebody" not in text
    assert not (tmp_path / "pub" / "logs").exists()
    assert live.sanitize.check([tmp_path / "pub"]) == 0
    # What is not private stays readable.
    for keep in ("e2e-alice", "12:34:56", "2.15.0", "9.9.9", '"tailscale_path":"direct"', '"ping_ms":{"avg":3.2}',
                 '"interface":"en0"', "ssh-ed25519 <key>", "reflop1-<invite>", "<host>.ts.net"):
        assert keep in text, keep
    assert live.sanitize.check([tmp_path / "raw"]) == 1


@pytest.mark.parametrize("what", ["ssh_key", "invite", "magicdns", "short_uuid", "root_home", "win_home"])
def test_check_finds_each_kind_of_private_data(live, tmp_path, what):
    # In any text file, not only .json/.md: a report can carry SVG figures and notes.
    f = tmp_path / "figure.svg"
    f.write_text(f"<svg><text>ssh-ed25519 {PRIVATE[what]}</text></svg>" if what == "ssh_key"
                 else f"<svg><text>{PRIVATE[what]}</text></svg>")
    assert live.sanitize.check([tmp_path]) == 1
    f.write_text(live.sanitize.scrub(f.read_text(), []))
    assert live.sanitize.check([tmp_path]) == 0


UUID4 = "0a1b2c3d-1111-2222-3333-444455556666"
KEY16 = "0f1e2d3c4b5a6978"
BODY = "AAAAC3NzaC1lZDI1NTE5AAAAIPa9pkafn3eMFakeFakeFake"


@pytest.mark.parametrize("text, private, keep", [
    ("could not reach 100.101.102.103.", "100.101.102.103", "could not reach"),
    ("addr_100.101.102.103_7460", "100.101", "addr_"),
    ("via 2001:4860:4860::8888 now", "4860", "now"),
    ("via 2001:4860:4860:1111:2222:3333:4444:8888", "4860", "via"),
    ("on fe80::1%en0, port 22", "fe80", "port 22"),
    ("[fd7a:115c:a1e0::12]:7460", "115c", ":7460"),
    ("ether 02:42:11:22:33:44 up", "02:42", "up"),
    ("ether a0-b1-c2-d3-e4-f5 up", "a0-b1", "up"),
    ("SHA256:q1W2e3R4t5Y6u7I8o9P0a1S2d3F4g5H6j7K8l9Z0x1C (ED25519)", "q1W2", "(ED25519)"),
    (f"offered {BODY} twice", "AAAAC3", "twice"),
    (f"as guest  key {KEY16}\u2026 | pass", KEY16, "as guest"),
    (f"  ok   identity key: {KEY16}\u2026 stored", KEY16, "stored"),
    (f"key:      {KEY16}{KEY16}{KEY16}{KEY16}", KEY16, "key:"),
    ("mail some.body+x@example.org, please", "example.org", "please"),
    (f"props.uuid={UUID4}", UUID4[:8], "props.uuid="),
    (f"MIG-{UUID4}", UUID4[:8], "mig-"),
    (f"sees_GPU-{UUID4[:13]}", UUID4[:8], "sees_"),
    ("in /Users/John Smith/proj/x.py", "Smith", "/proj/x.py"),
    ("in C:\\Users\\John Smith\\proj", "Smith", "proj"),
    ("in ~someone/.ssh/config", "someone", "/.ssh/config"),
    ("socket /run/user/1234/bus", "1234", "/bus"),
    ("key in /tmp/reflop-live.8YqcI4/client/id_ed25519 (0o600)", "client", "/tmp/<tmp>/id_ed25519 (0o600)"),
    ("see /tmp/kim-notes.txt, please", "kim", "/tmp/<tmp>, please"),
    ("/private/var/tmp/kim/x.py", "kim", "/private/var/tmp/<tmp>/x.py"),
    ("File \"/var/folders/ab/cd12ef/T/kim/x.py\"", "cd12", "\"/var/folders/<tmp>/x.py\""),
    ("/tmp//build-kim/x.py", "kim", "/tmp//<tmp>/x.py"),
    ("File \"/tmp/build kim/my proj/x.py\", line 3", "kim", "\"/tmp/<tmp>/x.py\", line 3"),
    ("File \"/tmp/build kim/my proj/x.py\"", "proj", "\"/tmp/<tmp>/x.py\""),
    ("{\"detail\": \"in \\\"/tmp/a kim/b c/x.py\\\"\"}", "kim", "\\\"/tmp/<tmp>/x.py\\\""),
    ("/tmp/build kim/x.py", "kim", "/tmp/<tmp>/x.py"),
    ("/tmp/kim/x.py differs from expected/y.py", "kim", "/tmp/<tmp>/x.py differs from expected/y.py"),
    ("ran /tmp/build Kim/x.py twice", "Kim", "/tmp/<tmp>/x.py twice"),
])
def test_each_form_is_replaced_and_found(live, tmp_path, text, private, keep):
    f = tmp_path / "note.md"
    f.write_text(text)
    assert live.sanitize.check([f]) == 1
    out = live.sanitize.scrub(text, [])
    assert private not in out and keep in out
    f.write_text(out)
    assert live.sanitize.check([f]) == 0
    # The same text after a line break in a JSON string, where the break is a backslash and an "n".
    j = tmp_path / "case.json"
    j.write_text(json.dumps({"detail": "x\n" + text}))
    assert live.sanitize.check([j]) == 1


@pytest.mark.parametrize("text", [
    "torch 2.15.0+cu132, driver 610.43.02", "at 12:34:56", "x[1::2] and x[::2]", "c10::Error, std::add(a)",
    "chacha20-poly1305@openssh.com", "git@github.com:reflopai/reflop.git", "~reflop/.ssh/authorized_keys", "~0.5/step",
    "cache key 0f1e2d3c", "key: value", "gpu-0", "7460/tcp", "/home/<user>/x", "gpu-<uuid>", "sha 0f1e2d3c4b5a6978",
    "/tmp/<tmp>/x.py", "in /tmp or /tmp/, or $HOME/tmp/x", "/home/<user>/tmp/x",
])
def test_what_is_not_private_stays(live, text):
    assert live.sanitize.leaks(text) == []
    assert live.sanitize.scrub(text, ["owner-box"]) == text


@pytest.mark.parametrize("text, shown", [
    ("connected to <server>: ok", "connected to \\<server>: ok"),
    ("<locals>.f ran", "\\<locals>.f ran"),
    ("1 < 2, x <- y, a<=b", "1 < 2, x <- y, a<=b"),
    ("run `reflop pair <server>` on <host>", "run `reflop pair <server>` on \\<host>"),
    ("``a`<ip>`` <ip>", "``a`<ip>`` \\<ip>"),
    ("one ` only, <ip>", "one ` only, \\<ip>"),
    ("C:\\Users\\<user>\\x", "C:\\Users\\\\\\<user>\\x"),
    ("a|<b>\nc", "a\\|\\<b> \u23ce c"),
])
def test_a_table_shows_angle_brackets(live, text, shown):
    # GitHub takes <server> for an HTML tag and shows nothing (GH#402). Code shows it, and would show a backslash.
    assert live.report.cell(text) == shown
    assert live.report.table([text], [[text]]) == f"| {shown} |\n|---|\n| {shown} |"


def test_sanitize_text_escapes_its_placeholders_outside_code(live, tmp_path):
    fake_run(tmp_path / "raw")
    (tmp_path / "in.md").write_text(
        "On myowner-box, `myowner-box` <b>and</b> /home/kim/x; C:\\Users\\nick\\y; \\<server> stays.\n\n"
        "```text\nmyowner-box <b>\n```\n\nthen 100.64.12.34 in ```\n")
    out = tmp_path / "out.md"
    args = ["--run", str(tmp_path / "raw")]
    assert live.sanitize.main(["text", str(tmp_path / "in.md"), str(out), *args]) == 0
    want = ("On \\<server>, `<server>` <b>and</b> /home/\\<user>/x; C:\\Users\\\\\\<user>\\y; \\<server> stays.\n\n"
            "```text\n<server> <b>\n```\n\nthen \\<ip> in ```\n")
    assert out.read_text() == want
    assert live.sanitize.check([out]) == 0
    assert live.sanitize.main(["text", str(out), str(out), *args]) == 0
    assert out.read_text() == want                        # a second pass changes nothing


@pytest.mark.parametrize("text, shown", [
    ("~~~text\n~~~`\n<ip>\n~~~\n<ip>", "~~~text\n~~~`\n<ip>\n~~~\n\\<ip>"),       # a closing fence is of one kind
    ("```<a>``` is code\n\n<ip>", "```<a>``` is code\n\n\\<ip>"),                   # a span, not a fence
    ("````\n```\n<ip>\n`````\n<ip>", "````\n```\n<ip>\n`````\n\\<ip>"),
    ("```\n<ip>", "```\n<ip>"),                                                    # open to the end
    ("    <ip>\n\n    <ip>\n\n<ip>", "    <ip>\n\n    <ip>\n\n\\<ip>"),
    ("text\n    <ip>", "text\n    \\<ip>"),                                       # the paragraph goes on
    ("- item\n\n    <ip> `<ip>`\n\ntext\n\n    <ip>", "- item\n\n    \\<ip> `<ip>`\n\ntext\n\n    <ip>"),
    ("1. item\n\n    ```\n    <ip>\n    ```\n    <ip>", "1. item\n\n    ```\n    <ip>\n    ```\n    \\<ip>"),
    ("- item\n\n      <ip>\n\n  <ip>\n\n    <ip>", "- item\n\n      <ip>\n\n  \\<ip>\n\n    \\<ip>"),   # code in an item
    ("- a\n  - b\n\n    <ip>\n\n        <ip>\n\n  <ip>", "- a\n  - b\n\n    \\<ip>\n\n        <ip>\n\n  \\<ip>"),
    ("- ```\n  <ip>\n  ```\n- <ip>", "- ```\n  <ip>\n  ```\n- \\<ip>"),
    ("C:\\gpu-<uuid>\\x", "C:\\gpu-\\<uuid>\\x"),                                    # that one escapes nothing
    ("a `b\n2. <ip>\nc` <ip>", "a `b\n2. <ip>\nc` \\<ip>"),                          # only a 1 can end a paragraph
    ("- a `b\n- <ip> ` c", "- a `b\n- \\<ip> ` c"),                                  # a span ends with its item
    ("> ~~~\n> <ip>\n> ~~~\n> <ip>\n\n<ip>", "> ~~~\n> <ip>\n> ~~~\n> \\<ip>\n\n\\<ip>"),
    ("- > ```\n  > <ip>\n\n  <ip>", "- > ```\n  > <ip>\n\n  \\<ip>"),
    ("a `b\n| <ip>\nc`", "a `b\n| <ip>\nc`"),                                        # a pipe alone makes no table
    ("| a ` |\n|---|\n| <ip> |\n| ` |", "| a ` |\n|---|\n| \\<ip> |\n| ` |"),
    ("one `span <ip>\nof two` lines, <ip>", "one `span <ip>\nof two` lines, \\<ip>"),
])
def test_code_blocks_are_left_alone(live, text, shown):
    assert live.sanitize.scrub_markdown(text, []) == shown
    assert live.sanitize.scrub_markdown(shown, []) == shown


@pytest.mark.parametrize("name", sorted(str(p.relative_to(BENCH / "report")) for p in (BENCH / "report").rglob("*.md")))
def test_published_markdown_shows_its_placeholders(live, name):
    from live.markdown import outside_code
    hidden = []
    outside_code((BENCH / "report" / name).read_text(),
                 lambda t: hidden.extend(re.findall(r"(?<!\\)<(?!!--)[A-Za-z/!?][^>\n]*>", t)) or t)
    assert hidden == []


def test_names_do_not_cut_what_the_patterns_replace(live):
    # Names used to go first: a server called "0a1b2c3d" or "box" left the rest of a UUID or address readable.
    names = ["alice@box-1", "gpu", "alice", "fd7a", "uuid", "user", "key"]
    out = live.sanitize.scrub(f"alice@gpu-{UUID4[:13]} fd7a:115c:a1e0::12 /home/alice/x key {KEY16} ALICE", names)
    assert out == "<server>@gpu-<uuid> <ip> /home/<user>/x <server> <key> <server>"


def test_the_owners_user_name_and_field_fingerprints_go(live, tmp_path):
    run = {"settings": {"server": "gpu", "owner_ssh": "carol@ownerbox.lan", "owner": "ssh carol@ownerbox.lan"}}
    assert set(live.sanitize.names_of(run)) == {"carol@ownerbox.lan", "ownerbox.lan", "ownerbox", "carol"}
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "run.json").write_text(json.dumps(run))
    (tmp_path / "raw" / "a01.json").write_text(json.dumps(
        {"fingerprint": KEY16, "server_key": KEY16.upper() * 4, "graph": KEY16, "detail": "carol logged in on the GPU"}))
    live.sanitize.sanitize_run(tmp_path / "raw", tmp_path / "pub")
    assert json.loads((tmp_path / "pub" / "a01.json").read_text()) == {
        "fingerprint": "<key>", "server_key": "<key>", "graph": KEY16, "detail": "<server> logged in on the GPU"}


def test_only_the_sanitizers_own_placeholders_are_kept(live):
    own = set(re.findall(r"<([a-z]+)>", inspect.getsource(live.sanitize.patterns))) | {"server", "owner"}
    kept = " ".join(f"<{w}>" for w in sorted(own)) + " gpu-<uuid> reflop1-<invite> <host>.ts.net"
    assert live.sanitize.scrub(f"at <atlas> <Atlas>.ts.net {kept}", ["atlas", *own]) == f"at <<server>> <<server>>.ts.net {kept}"


def test_a_name_that_holds_an_address_goes_whole(live):
    names = live.sanitize.names_of({"settings": {"server": "carol-100.64.12.34.internal.example", "owner_ssh": "100.64.0.9"}})
    text = "to carol-100.64.12.34.internal.example (carol-100) at 100.64.0.9 and 100.64.12.34"
    assert live.sanitize.scrub(text, names) == "to <server> (<server>) at <ip> and <ip>"


@pytest.mark.parametrize("server", ["metrics", "Status"])
def test_a_server_named_like_a_report_word_is_replaced_in_the_settings(live, tmp_path, server):
    raw = {"suite": "a01", "cases": [], "metrics": [{"status": "pass"}]}
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "run.json").write_text(json.dumps({"settings": {"server": server}}))
    (tmp_path / "raw" / "a01.json").write_text(json.dumps(raw))
    live.sanitize.sanitize_run(tmp_path / "raw", tmp_path / "pub")
    assert json.loads((tmp_path / "pub" / "run.json").read_text()) == {"settings": {"server": "<server>"}}
    assert json.loads((tmp_path / "pub" / "a01.json").read_text()) == raw


@pytest.mark.parametrize("user", ["pass", "status", "Fail"])
def test_the_reports_own_words_stay(live, tmp_path, user):
    raw = {"suite": "a01", "cases": [{"id": "c", "status": "pass", "detail": "ownerbox: pass"}]}
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "run.json").write_text(json.dumps({"settings": {"server": "gpu", "owner_ssh": f"{user}@ownerbox"}}))
    (tmp_path / "raw" / "a01.json").write_text(json.dumps(raw))
    live.sanitize.sanitize_run(tmp_path / "raw", tmp_path / "pub")
    raw["cases"][0]["detail"] = "<server>: pass"
    assert json.loads((tmp_path / "pub" / "a01.json").read_text()) == raw


@pytest.mark.parametrize("escape", ["\\n", "\\t", "\\\\n"])
def test_a_written_out_line_break_hides_nothing(live, tmp_path, escape):
    text = f"log: 'x{escape}{PRIVATE['ip4']}{escape}/home/someone/y' and C:\\Users\\nick\\repo"
    out = live.sanitize.scrub(text, [])
    assert out == f"log: 'x{escape}<ip>{escape}/home/<user>/y' and C:\\Users\\<user>\\repo"
    for name, t in (("a.md", text), ("b.json", json.dumps({"detail": text}))):
        (tmp_path / name).write_text(t)
        assert live.sanitize.check([tmp_path / name]) == 1
    (tmp_path / "c.json").write_text(json.dumps({"detail": out}))
    assert live.sanitize.check([tmp_path / "c.json"]) == 0


@pytest.mark.parametrize("user, warned", [("carol", False), ("Workload", True)])
def test_a_name_that_is_also_a_field_is_reported(live, tmp_path, capsys, user, warned):
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "run.json").write_text(json.dumps({"settings": {"server": "gpu", "owner_ssh": f"{user}@ownerbox"}}))
    (tmp_path / "raw" / "a01.json").write_text(json.dumps({"cases": [{"workload": "x"}]}))
    live.sanitize.sanitize_run(tmp_path / "raw", tmp_path / "pub")
    assert ("replaced as field names too: workload;" in capsys.readouterr().err) == warned


@pytest.mark.parametrize("user, warned", [("carol", False), ("Resident", True)])
def test_a_name_that_is_also_a_value_is_reported(live, tmp_path, capsys, user, warned):
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "run.json").write_text(json.dumps({"settings": {"server": "gpu", "owner_ssh": f"{user}@ownerbox"}}))
    (tmp_path / "raw" / "b01.json").write_text(json.dumps(
        {"metrics": [{"policy": "resident", "server": "ownerbox", "note": "carol said so"}]}))
    live.sanitize.sanitize_run(tmp_path / "raw", tmp_path / "pub")
    assert ("replaced as whole values too: policy=resident;" in capsys.readouterr().err) == warned


@pytest.mark.parametrize("name", sorted(p.name for p in (BENCH / "report").iterdir() if p.is_dir()))
def test_published_report_is_clean(live, name):
    assert live.sanitize.check([BENCH / "report" / name]) == 0


@pytest.mark.parametrize("name, new_run, old_run, rows", REPORTS)
def test_report_reproduces_the_published_tables(live, name, new_run, old_run, rows):
    report = BENCH / "report" / name
    data = report / "data"
    new = live.report.Run(data / new_run)
    old = live.report.Run(data / old_run) if old_run else None
    text = live.report.report(new, old, None)
    published = (report / "README.md").read_text()
    for row in rows:
        assert row in text
    # Everything but the hand-written section 2 is generated.
    start, end = "## 3. Suite totals", "## Appendix A."
    assert text[text.index(start):text.index(end)] == published[published.index(start):published.index(end)]


def test_owner_guards(live, monkeypatch, tmp_path):
    o = live.owner
    assert o.is_ours("guest") and o.is_ours("guest@gpu-0a1b2c3d-1111-2222-3333-444455556666")
    assert o.is_ours("e2e-alice@gpu-0a1b2c3d-1111-2222-3333-444455556666")
    assert not o.is_ours("alice") and not o.is_ours("guestx")
    with pytest.raises(RuntimeError, match="not one of our sessions"):
        monkeypatch.setattr(o, "sessions", lambda: [{"session": "abcd1234", "identity": "alice@gpu-x"}])
        o.check_target("abcd1234")
    # No Owner configured: nothing is reached, Owner suites skip.
    assert o.available() is False
    with pytest.raises(o.Skip):
        o.run("reflopd version")
    # Local mode never runs against the default reflopd home.
    monkeypatch.setenv("E2E_OWNER_HOME", str(Path.home() / ".local/share/reflop"))
    with pytest.raises(RuntimeError, match="throwaway"):
        o.local_home()
    monkeypatch.setenv("E2E_OWNER_HOME", str(tmp_path / "owner"))
    assert o.local_home() == str((tmp_path / "owner").resolve())


SID = "0123456789abcdef0123456789abcdef"


def test_worker_kills_need_a_full_session_id(live, monkeypatch):
    # An empty or short id used to glob "$CG"/workers/<id>*: with "" that is every worker of the reflopd.
    o = live.owner
    ran = []
    monkeypatch.setattr(o, "run", lambda cmd, **kw: ran.append(cmd) or o.subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(o, "sessions", lambda: [{"session": SID[:8], "identity": "guest"}])
    for bad in ("", "0123", SID[:31], SID + "0", "*", SID[:30] + "/."):
        with pytest.raises(RuntimeError, match="full session id"):
            o.kill_worker(bad)
        with pytest.raises(RuntimeError, match="full session id"):
            o.worker_pids(bad)
    assert ran == []
    o.kill_worker(SID.upper())
    o.worker_pids(SID)
    assert all(f'"$CG"/workers/{SID}/cgroup.procs' in c and "*" not in c for c in ran)
    # A target too short to be a session id is refused even when every session is ours (local mode).
    with pytest.raises(RuntimeError, match="too short"):
        o.check_target("")


def test_local_mode_never_defaults_to_the_live_cgroup(live, monkeypatch):
    assert "reflopd.service" in live.owner.PRE
    monkeypatch.setenv("E2E_LOCAL", "1")
    o = importlib.reload(live.owner)
    assert "reflopd.service" not in o.PRE and 'CG="${E2E_OWNER_CGROUP:-}"' in o.PRE


def test_owner_files_go_to_a_private_directory(live, monkeypatch, tmp_path):
    # A shared, predictable /tmp/reflop-e2e let another local user plant code that runs as the Owner.
    monkeypatch.setenv("E2E_LOCAL", "1")
    monkeypatch.setenv("E2E_OWNER_HOME", str(tmp_path / "owner"))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    o = importlib.reload(live.owner)
    src = tmp_path / "native_bench.py"
    src.write_text("print(1)\n")
    remote = Path(o.push(str(src)))
    d = remote.parent
    assert d.parent == tmp_path and d.name.startswith("reflop-e2e.") and d.name != "reflop-e2e"
    assert stat.S_IMODE(d.stat().st_mode) == 0o700 and d.stat().st_uid == os.getuid()
    assert remote.read_text() == "print(1)\n"
    assert Path(o.push(str(src))).parent == d          # one directory per process
    o._remove_remote_dir()
    assert not d.exists()


def _pair(monkeypatch, home: Path, **fingerprints):
    from reflop.config import ClientConfig, ServerEntry

    monkeypatch.setenv("REFLOP_CLIENT_HOME", str(home))
    cfg = ClientConfig(default=next(iter(fingerprints)))
    for name, fp in fingerprints.items():
        cfg.servers[name] = ServerEntry(name=name, transport="tls", addresses=["127.0.0.1:7471"], fingerprint=fp,
                                        identity="guest")
    cfg.save()


def test_local_mode_guest_must_use_the_throwaway_daemon(live, monkeypatch, tmp_path):
    pytest.importorskip("reflop")
    monkeypatch.setenv("E2E_LOCAL", "1")
    monkeypatch.setenv("E2E_OWNER_HOME", str(tmp_path / "owner"))
    monkeypatch.delenv("REFLOP_SERVER", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    o = importlib.reload(live.owner)
    throwaway, live_key = "a" * 64, "b" * 64
    status = {"fingerprint": throwaway}
    monkeypatch.setattr(o, "_argv", lambda cmd: [sys.executable, "-c", f"print({json.dumps(status)!r})"])
    # No client home, or the default one: refused before any Guest traffic.
    monkeypatch.delenv("REFLOP_CLIENT_HOME", raising=False)
    with pytest.raises(RuntimeError, match="REFLOP_CLIENT_HOME"):
        o.check_local_guest()
    monkeypatch.setenv("REFLOP_CLIENT_HOME", str(tmp_path / "xdg" / "reflop"))
    with pytest.raises(RuntimeError, match="REFLOP_CLIENT_HOME"):
        o.check_local_guest()
    # A throwaway home that still holds a pairing with another daemon (the live one).
    _pair(monkeypatch, tmp_path / "client", e2e=throwaway, workstation=live_key)
    with pytest.raises(RuntimeError, match="workstation"):
        o.check_local_guest()
    _pair(monkeypatch, tmp_path / "client2", workstation=live_key)
    with pytest.raises(RuntimeError, match="the one under test"):
        o.check_local_guest()
    # Only the throwaway daemon: allowed.
    _pair(monkeypatch, tmp_path / "client3", e2e=throwaway)
    o.check_local_guest()
    # The daemon is not running: its key cannot be read, so nothing proves the pairing is it.
    status.clear()
    with pytest.raises(RuntimeError, match="cannot read the key"):
        o.check_local_guest()
    # Not local mode: no check.
    monkeypatch.delenv("E2E_LOCAL")
    importlib.reload(live.owner).check_local_guest()


def test_a10_removes_the_key_file_it_wrote(live, monkeypatch, tmp_path):
    pytest.importorskip("reflop")
    import live.suites.a10_capi as a10

    monkeypatch.setenv("REFLOP_CLIENT_HOME", str(tmp_path / "client"))
    key = tmp_path / "client" / "id_ed25519"
    assert a10.key_path() == key

    def cases(s):
        key.parent.mkdir(exist_ok=True)
        key.write_text("PRIVATE")
        raise RuntimeError("a case crashed")

    monkeypatch.setattr(a10, "cases", cases)
    with pytest.raises(RuntimeError):
        a10.main()
    assert not key.exists()
    # A key file that was there before the suite is the user's: left alone.
    key.write_text("PRIVATE")
    monkeypatch.setattr(a10, "cases", lambda s: None)
    with pytest.raises(SystemExit):
        a10.main()
    assert key.read_text() == "PRIVATE"


def test_guest_identity_is_configurable(live, monkeypatch):
    monkeypatch.setenv("E2E_GUEST_IDENTITY", "mac")
    o = importlib.reload(live.owner)
    assert o.is_ours("mac@gpu-x") and not o.is_ours("guest")


def test_guest_usage_takes_the_name_status_shows(live, monkeypatch):
    # reflopd status shows guest@gpu1 while usage --json keeps the stored name (ADR-101, GH#220)
    import subprocess

    stored = {"guest@gpu0": "guest@gpu-u0", "guest@gpu1": "guest@gpu-u1"}
    ids = {"a1": {"name": "guest@gpu-u0", "executes": 7}, "b2": {"name": "guest@gpu-u1", "executes": 9}}

    def usage(*args, timeout=120, check=False):
        a = [str(x) for x in args]
        want = stored.get(a[1], a[1]) if len(a) == 3 else None
        hits = {k: v for k, v in ids.items() if want in (None, v["name"])}
        return subprocess.CompletedProcess(a, 0, json.dumps({"identities": hits}), "")

    monkeypatch.setattr(live.owner, "reflopd", usage)
    assert live.owner.guest_usage("guest@gpu1")["executes"] == 9
    assert live.owner.guest_usage("guest@gpu-u0")["executes"] == 7


class FakeOwner:
    """`reflopd` as owner.py sees it: the CLI's output formats, every command recorded."""

    def __init__(self, paused=False, yield_mode="off", ck_on=False, interval="30m0s", ram=True, readout=True):
        self.paused, self.yield_mode, self.ck_on, self.interval, self.ram = paused, yield_mode, ck_on, interval, ram
        self.readout, self.calls, self.ck_history = readout, [], [ck_on]

    def ck_text(self):
        how = (f"one every 1m0s kept in RAM, written to disk every {self.interval}" if self.ram
               else f"one every {self.interval}, written to disk (RAM checkpoints off)")
        return f"checkpoints on: {how}\n" if self.ck_on else f"checkpoints off (when on: {how})\n"

    def __call__(self, *args, timeout=120, check=False):
        import subprocess

        a = [str(x) for x in args]
        self.calls.append(a)
        rc, text = 0, ""
        if a == ["status", "--json"]:
            text = json.dumps({"paused": self.paused, "yielding": False, "sessions": []})
        elif a[0] in ("pause", "resume"):
            self.paused, text = a[0] == "pause", a[0] + "d\n"
        elif a == ["yield"]:
            rc, text = (0, "auto-yield " + {"off": "off", "auto": "on", "auto-suspend": "on (suspending Guests: ...)"}[
                self.yield_mode] + "\n") if self.readout else (2, "Error: pass --auto or --off\n")
        elif a[0] == "yield":
            self.yield_mode = "off" if "--off" in a else "auto-suspend" if "--suspend" in a else "auto"
        elif a[0] == "checkpoints" and len(a) > 1:
            self.ck_on = a[1] == "on"
            if "--interval" in a:
                v = a[a.index("--interval") + 1]
                self.interval = v + "0s" if v.endswith("m") else v
            self.ck_history.append(self.ck_on)
            text = ("WARNING: checkpoints wear out SSDs and use extra GPU memory.\n" if self.ck_on else "") + self.ck_text()
        elif a == ["checkpoints"]:
            text = self.ck_text()
        elif a == ["users"]:
            text = "NAME  KEY\nguest  ssh-ed25519\n"
        r = subprocess.CompletedProcess(a, rc, text, "")
        if check and rc:
            raise RuntimeError(f"owner: exited {rc}")
        return r

    def changes(self):
        reads = (["status", "--json"], ["yield"], ["checkpoints"], ["users"])
        return [c for c in self.calls if c not in reads]


@pytest.fixture
def owner(live, monkeypatch):
    def make(**kw):
        f = FakeOwner(**kw)
        monkeypatch.setattr(live.owner, "reflopd", f)
        monkeypatch.setattr(live.owner, "available", lambda: True)
        return f

    monkeypatch.setenv("E2E_RUN_ID", "r1")
    return make


@pytest.mark.parametrize("ram", [True, False])
def test_cleanup_puts_the_owner_back_exactly(live, owner, ram):
    # Paused on purpose, auto-yield with suspend, checkpoints every 30m: what the suite changes comes back as it was.
    f = owner(paused=True, yield_mode="auto-suspend", ck_on=True, interval="30m0s", ram=ram)
    live.owner.save_initial_state()
    f("resume"), f("yield", "--off"), f("checkpoints", "on", "--interval", "5m")
    assert live.owner.cleanup(verbose=False)
    assert (f.paused, f.yield_mode, f.ck_on, f.interval) == (True, "auto-suspend", True, "30m0s")


def test_cleanup_changes_nothing_the_suite_left_alone(live, owner):
    # Every run_full.sh run ends with cleanup, even one that touched no Owner setting.
    f = owner(paused=True, yield_mode="auto", ck_on=False, interval="15m0s")
    live.owner.save_initial_state()
    f.calls.clear()
    assert live.owner.cleanup(verbose=False)
    assert f.changes() == []


def test_checkpoints_are_never_turned_on_to_restore_the_interval(live, owner):
    f = owner(ck_on=False, interval="30m0s")
    live.owner.save_initial_state()
    # a12 turned them on at 5m; its finally restores while they are on: off again, at 30m.
    f("checkpoints", "on", "--interval", "5m")
    assert not any(x.startswith(live.owner.NOT_RESTORED) for x in live.owner.restore(("checkpoints",)))
    assert (f.ck_on, f.interval) == (False, "30m0s")
    # Off at 5m (a12 killed after its `off`): cleanup says how to fix it, and does not turn them on.
    f("checkpoints", "on", "--interval", "5m"), f("checkpoints", "off")
    n = len(f.ck_history)
    assert not live.owner.cleanup(verbose=False)
    assert f.ck_history[n:] == [] and f.interval == "5m0s"
    assert any("--interval 30m0s" in x for x in live.owner.restore(("checkpoints",)))


def test_a_yield_mode_that_cannot_be_read_is_never_changed(live, owner):
    f = owner(yield_mode="auto", readout=False)
    live.owner.save_initial_state()
    with pytest.raises(live.harness.Skip):
        live.owner.need_yield_state()
    assert live.owner.cleanup(verbose=False)
    assert not any(c[0] == "yield" and len(c) > 1 for c in f.calls)


def test_no_saved_state_changes_nothing(live, owner):
    f = owner(paused=True, yield_mode="auto", ck_on=True)
    assert not live.owner.cleanup(verbose=False)
    assert f.changes() == []


def test_an_ad_hoc_run_saves_afresh(live, owner, monkeypatch):
    monkeypatch.delenv("E2E_RUN_ID")
    f = owner(paused=False)
    live.owner.save_initial_state()
    f.paused = True
    live.owner.save_initial_state()
    assert live.owner.initial_state()["paused"] is True


# ----------------------------------------------------------------------------- the suite's own checks (BUGS #119-#121)

def test_a_timed_out_case_ends_the_suite(live):
    # A case that timed out kept running in its thread while later cases ran: it could still pause, kill or
    # change settings, and results overlapped (BUGS #119). Later cases are skipped, cleanup still runs, the
    # suite fails, and helper programs the hung case started are stopped.
    import subprocess
    import threading

    h = live.harness

    def waits():
        raise TimeoutError("a file never appeared")

    # A case that raises TimeoutError itself has not hung: the suite goes on.
    s = h.Suite("t_own_timeout", "test")
    assert s.case("own", waits, timeout=30)["status"] == "fail"
    assert s.case("next", lambda: "ok")["status"] == "pass" and s.hung is None

    stuck = threading.Event()
    helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    h._HELPERS.append(helper)
    s = h.Suite("t_timeout", "test")
    rec = s.case("hangs", stuck.wait, timeout=0.2)
    assert rec["status"] == "fail" and "within 0.2 s" in rec["detail"]
    ran = []
    assert s.case("later", lambda: ran.append("later"))["status"] == "skip"
    assert s.case("cleanup", lambda: ran.append("cleanup") or "done", always=True)["status"] == "pass"
    assert ran == ["cleanup"]
    with pytest.raises(SystemExit) as e:
        s.finish()
    stuck.set()
    assert e.value.code == 1 and s.meta["ended_after_timeout"] == "hangs"
    assert helper.wait(10) is not None


def test_closed_session_tensor_must_raise(live, monkeypatch):
    # close_and_reopen recorded "stale tensor still usable" as a pass (BUGS #120).
    reflop = pytest.importorskip("reflop")
    import live.suites.a06_sessions as a06

    monkeypatch.setenv("REFLOP_NO_KEYCHAIN", "1")
    monkeypatch.setattr(a06, "gpu", lambda: reflop.device(local="cpu"))
    monkeypatch.setattr(a06, "healthy", lambda d: None)
    close = reflop.close
    try:
        assert "SessionLostError" in a06.close_and_reopen()["summary"]
        monkeypatch.setattr(reflop, "close", lambda: None)   # a close that leaves the session working
        with pytest.raises(AssertionError, match="still usable"):
            a06.close_and_reopen()
    finally:
        close()


class _Snapshots:
    """reflop's snapshot calls against a server whose list and delete are broken in the given way."""

    def __init__(self, lists=True, deletes=True):
        self.lists, self.deletes, self.names = lists, deletes, set()

    def save(self, name, tensors):
        self.names.add(name)

    def snapshots(self):
        return [{"name": n} for n in sorted(self.names)] if self.lists else []

    def delete_snapshot(self, name):
        if self.deletes:
            self.names.discard(name)

    def load(self, name):
        import reflop

        if name not in self.names:
            raise reflop.ReflopRemoteError(2, "no such snapshot")
        return {}


def test_delete_all_fails_when_snapshots_are_not_deleted(live, monkeypatch):
    # With nothing listed, delete_all deleted nothing and passed as "deleted 0"; it also deleted any name
    # starting with "e2e", not only the suite's "e2e-" (BUGS #120).
    reflop = pytest.importorskip("reflop")
    import live.suites.a08_snapshots as a08

    monkeypatch.setattr(a08, "gpu", lambda: "cpu")
    for broken in (None, "lists", "deletes"):
        fake = _Snapshots(lists=broken != "lists", deletes=broken != "deletes")
        for k in ("save", "snapshots", "delete_snapshot", "load"):
            monkeypatch.setattr(reflop, k, getattr(fake, k))
        fake.names.add("e2eother-not-ours")
        if broken is None:
            assert a08.delete_all().startswith("deleted 1;") and fake.names == {"e2eother-not-ours"}
        else:
            with pytest.raises(AssertionError):
                a08.delete_all()


class _QuotaOwner:
    def __init__(self, zero_refused):
        self.zero_refused, self.set = zero_refused, set()

    def __call__(self, *args, timeout=120, check=False):
        import subprocess

        a = [str(x) for x in args]
        rc, text = 0, ""
        if a[:2] == ["quota", "set"]:
            if a[-1] == "0" and self.zero_refused:
                rc, text = 2, "Error: --device-memory 0 would mean no limit; pass --device-memory unlimited\n"
            else:
                self.set.add(a[2])
                text = f"{a[2]}: device memory unlimited\n" if a[-1] == "0" else ""
        elif a[:2] == ["quota", "clear"]:
            self.set.discard(a[2])
        elif a[:2] == ["quota", "show"]:
            text = "".join(f"{n}  6GiB\n" for n in sorted(self.set))
        return subprocess.CompletedProcess(a, rc, text, "")


def test_quota_zero_must_be_refused(live, monkeypatch):
    # The check passed whenever the output said "unlimited", which accepting 0 also prints (BUGS #120).
    import live.suites.a13_identities_quotas as a13

    monkeypatch.setattr(live.owner, "check_target", lambda name: None)
    monkeypatch.setattr(live.owner, "reflopd", _QuotaOwner(zero_refused=True))
    assert "0 rejected" in a13.quota_show()
    monkeypatch.setattr(live.owner, "reflopd", _QuotaOwner(zero_refused=False))
    with pytest.raises(AssertionError, match="quota 0"):
        a13.quota_show()


def test_keychain_cleanup_uses_the_clients_account(live, monkeypatch):
    # The cleanup built the account from getpass.getuser(), which reads LOGNAME before USER; the client reads
    # USER. When they differed, nothing was deleted and the e2e identities' keys stayed in the Keychain (BUGS #121).
    keys = pytest.importorskip("reflop.keys")
    import live.suites.a13_identities_quotas as a13

    monkeypatch.setenv("LOGNAME", "login-name")
    monkeypatch.setenv("USER", "user-name")
    monkeypatch.setenv("REFLOP_CLIENT_HOME", str(live.harness.guest_home(a13.A)))
    assert a13.keychain_account(a13.A) == keys._account()
    monkeypatch.delenv("USER")
    assert a13.keychain_account(a13.A) == keys._account()


@pytest.mark.parametrize("kind", ["momentum", "nesterov", "adam", "adamw", "rmsprop", "adagrad", "adadelta", "adamax"])
def test_a15_reference_runs_the_optimizer_as_reflop_does(live, kind):
    """a15's native reference must run each optimizer as reFLOP does. Since ADR-118 reFLOP's tensors take PyTorch's
    foreach code; the reference forced the single-tensor code, whose Nesterov SGD leaves another .grad behind.
    Checked on the CPU, where native PyTorch would pick the single-tensor code by itself."""
    import reflop
    import torch
    from live import workloads as wl
    from live.helpers import reference_train

    w = wl.WORKLOADS["mlp"]
    batches = [w.batch(8, 100 + i) for i in range(3)]
    init = wl.build("mlp", 0).state_dict()

    def train(device, make_opt):
        model = wl.build("mlp", 0)
        model.load_state_dict(init)
        model = model.to(device)
        step = wl.make_step(model, make_opt(model.parameters()), w.loss)
        for x, y in batches:
            step(x.to(device), y.to(device))
        return ({k: v.detach().cpu() for k, v in model.state_dict().items()},
                {k: p.grad.detach().cpu() for k, p in model.named_parameters()})

    dev = reflop.device(index=115, local="cpu")
    got = train(dev, lambda ps: wl.optimizer(ps, kind))                        # a15's remote_run
    ref = train("cpu", lambda ps: reference_train.reflop_optimizer(ps, kind))  # a15's native reference
    for g, r in zip(got, ref):
        for k in r:
            assert torch.equal(g[k], r[k]), (kind, k, (g[k] - r[k]).abs().max().item())
