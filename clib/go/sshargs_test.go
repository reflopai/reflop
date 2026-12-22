// SPDX-License-Identifier: Apache-2.0

package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

const userConfig = `Host gpu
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
`

// Of the user's ssh configuration only what reaches the host is taken
// (ADR-195), as in the Python client (test_ssh_isolation.py).
func TestOnlyWhatReachesTheHostIsKept(t *testing.T) {
	real, err := exec.LookPath("ssh")
	if err != nil {
		t.Skip(err)
	}
	dir := t.TempDir()
	cfg, bin := filepath.Join(dir, "config"), filepath.Join(dir, "ssh")
	script := "#!/bin/sh\ncase \" $* \" in *\" -F none \"*) exec '" + real + "' \"$@\";; esac\nexec '" + real + "' -F '" + cfg + "' \"$@\"\n"
	for p, s := range map[string]string{cfg: userConfig, bin: script, filepath.Join(dir, "id_ed25519"): ""} {
		if err := os.WriteFile(p, []byte(s), 0o700); err != nil {
			t.Fatal(err)
		}
	}
	key := "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAILs7graug4rm/Iz4hvKqazO5MLF8HcSzVedtFmkYjbTH"
	for _, keys := range [][]string{{key}, nil} {
		e := &serverEntry{dir: dir, Transport: "ssh", Addresses: []string{"gpu"}, Fingerprint: strings.Repeat("ab", 32), SSHHostKeys: keys}
		args, err := sshArgs(bin, e)
		if err != nil {
			t.Fatal(err)
		}
		if n := len(args); !slices.Equal(args[n-3:], []string{"--", "gpu", "reflop-stdio"}) {
			t.Fatalf("args end with %q", args[n-3:])
		}
		out, err := exec.Command(bin, append([]string{"-G"}, args...)...).Output()
		if err != nil {
			t.Fatal(err)
		}
		does := "\n" + string(out)
		for _, want := range []string{"hostname real.example", "port 2222", "user bob", "connecttimeout 7", "controlmaster false",
			"forwardagent no", "preferredauthentications publickey", "identityfile " + dir + "/id_ed25519",
			"proxycommand '" + bin + "' -l 'al+ice' -J 'alice@jump.example:2200' -W '[%h]:%p' -- 'second%h'"} {
			if !strings.Contains(does, "\n"+want+"\n") {
				t.Errorf("pinned %v: no %q", keys != nil, want)
			}
		}
		for _, not := range []string{"sendenv", "setenv", "controlpath", "certificatefile", "remotecommand", "identityfile ~"} {
			if strings.Contains(does, "\n"+not) {
				t.Errorf("pinned %v: has %q", keys != nil, not)
			}
		}
		if got := strings.Contains(does, "\nknownhostscommand"); got != (keys == nil) {
			t.Errorf("pinned %v: knownhostscommand %v", keys != nil, got)
		}
	}

	if err := os.WriteFile(cfg, []byte("NoSuchOption yes\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := userSSHOptions(bin, "gpu", nil, true); err == nil || !strings.Contains(err.Error(), "cannot read its settings for gpu") {
		t.Fatalf("a broken configuration: %v", err)
	}
}

// ssh reads the values it printed a second time: a "%" in the host name and
// a space in a file name must come through.
func TestPrintedValuesAreReadBackAsTheyWere(t *testing.T) {
	dir := t.TempDir()
	bin, spaced, plain := filepath.Join(dir, "ssh"), filepath.Join(dir, "my known hosts"), filepath.Join(dir, "of%h")
	script := "#!/bin/sh\ncase \" $* \" in *\" -F none \"*) ;; *\" -- gpu reflop-stdio \"*) echo 'user Jane Doe'; echo 'hostname fe80::1%eth0'; echo 'userknownhostsfile " +
		plain + " " + spaced + " /not/there'; echo 'globalknownhostsfile " + plain + "'; echo 'revokedhostkeys " + plain + "';; esac\n"
	for p, s := range map[string]string{bin: script, spaced: "", plain: ""} {
		if err := os.WriteFile(p, []byte(s), 0o700); err != nil {
			t.Fatal(err)
		}
	}
	got, err := userSSHOptions(bin, "gpu", nil, false)
	want := []string{"-o", "hostname=fe80::1%%eth0", "-o", `user="Jane Doe"`, "-o", "revokedhostkeys=" + sshWord(strings.ReplaceAll(plain, "%", "%%")), "-o", "globalknownhostsfile=" + sshWord(plain),
		"-o", "userknownhostsfile=" + sshWord(strings.ReplaceAll(plain, "%", "%%")) + ` "` + spaced + `" /not/there`}
	if err != nil || !slices.Equal(got, want) {
		t.Fatalf("got %q, %v, want %q", got, err, want)
	}
}

// Newer ssh versions expand "%" in User, and older ones do not.
func TestAPercentInTheUserName(t *testing.T) {
	for asked, want := range map[string]string{"a%b": "user=al%%realm", "a%%b": "user=al%realm"} {
		bin := filepath.Join(t.TempDir(), "ssh")
		script := "#!/bin/sh\ncase \" $* \" in *User=a%%b*) echo 'user " + asked + "';; *) echo 'user al%realm';; esac\n"
		if err := os.WriteFile(bin, []byte(script), 0o700); err != nil {
			t.Fatal(err)
		}
		if got, err := userSSHOptions(bin, "gpu", nil, true); err != nil || !slices.Equal(got, []string{"-o", want}) {
			t.Errorf("ssh prints %q: %q, %v", asked, got, err)
		}
	}
}

// The last jump host, in the forms `ssh -G` prints.
func TestJumpCommand(t *testing.T) {
	for hops, want := range map[string]string{
		"h":                 "'h'",
		"u@h:22":            "-l 'u' -p '22' 'h'",
		"a@b@[fe80::1]:99":  "-l 'a@b' -p '99' 'fe80::1'",
		"[1.2.3.4]":         "'1.2.3.4'",
		"x@y:1,z,jump-%h:2": "-p '2' -J 'x@y:1,z' 'jump-%h'",
		"it's":              `'it'\''s'`,
	} {
		got := strings.Replace(jumpCommand("/opt/100% ssh", hops), "-W '[%h]:%p' -- ", "", 1)
		if got != "'/opt/100%% ssh' "+want {
			t.Errorf("%q: %s", hops, got)
		}
	}
}
