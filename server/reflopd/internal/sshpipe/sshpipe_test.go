// SPDX-License-Identifier: Apache-2.0

package sshpipe

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/reflopai/reflop/server/reflopd/internal/paths"
)

const pub = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAILs7graug4rm/Iz4hvKqazO5MLF8HcSzVedtFmkYjbTH guest@mac"

func TestParseAndLine(t *testing.T) {
	k, c, err := ParseEd25519(pub)
	if err != nil || len(k) != 32 || c != "guest@mac" {
		t.Fatalf("parse: %v %d %q", err, len(k), c)
	}
	if _, _, err := ParseEd25519("ssh-rsa AAAAB3Nza"); err == nil {
		t.Fatal("rsa accepted")
	}
}

func TestScan(t *testing.T) {
	dir := t.TempDir()
	ak := filepath.Join(dir, "authorized_keys")
	id := "09eff0b86efa2d80abf75f7dff02589f"
	good := `restrict,command="/usr/bin/reflopd serve --stdio --identity ` + id + `" ` + pub + " " + Marker + id
	noRestrict := `command="/usr/bin/reflopd serve --stdio --identity ` + id + `" ` + pub + " " + Marker + id
	noCommand := "restrict " + pub + " " + Marker + id
	bare := pub + " " + Marker + id
	other := "ssh-ed25519 AAAAOTHER owner@laptop"
	os.WriteFile(ak, []byte(good+"\n"+noRestrict+"\n"+noCommand+"\n"+bare+"\n"+other+"\n"), 0o600)
	fs, err := Scan(ak)
	if err != nil {
		t.Fatal(err)
	}
	byLine := map[int]int{}
	for _, f := range fs {
		byLine[f.Line]++
	}
	if byLine[1] != 0 || byLine[2] == 0 || byLine[3] == 0 || byLine[4] < 2 || byLine[5] != 0 {
		t.Fatalf("findings %v", fs)
	}
	n, err := RemoveIdentity(ak, id)
	if err != nil || n != 4 {
		t.Fatalf("remove: %d %v", n, err)
	}
	b, _ := os.ReadFile(ak)
	if string(b) != other+"\n" {
		t.Fatalf("left %q", b)
	}
}

// SEC_SWEEP I1: the forced command goes through the Owner's shell, so a
// reflopd path or REFLOP_HOME with spaces, quotes or $(...) must reach
// reflopd as one argument and never run anything.
func TestForcedCommandQuoting(t *testing.T) {
	dir := t.TempDir()
	weird := filepath.Join(dir, `my "dir" $(touch pwned) it's`)
	if err := os.MkdirAll(weird, 0o755); err != nil {
		t.Fatal(err)
	}
	exe := filepath.Join(weird, "reflopd")
	out := filepath.Join(dir, "args")
	script := "#!/bin/sh\nprintf '%s\\n' \"$REFLOP_HOME\" \"$@\" > " + out + "\n"
	if err := os.WriteFile(exe, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("REFLOP_HOME", weird+"; touch pwned2")
	id := "09eff0b86efa2d80abf75f7dff02589f"
	line, err := AuthorizedKeysLine(exe, id, pub, paths.Layout{})
	if err != nil {
		t.Fatal(err)
	}
	runForced(t, line, dir)
	got, _ := os.ReadFile(out)
	want := weird + "; touch pwned2\nserve\n--stdio\n--identity\n" + id + "\n"
	if string(got) != want {
		t.Fatalf("reflopd saw:\n%s\nwant:\n%s", got, want)
	}
	for _, f := range []string{"pwned", "pwned2"} {
		if _, err := os.Stat(filepath.Join(dir, f)); err == nil {
			t.Fatalf("the forced command ran injected code (%s)", f)
		}
	}
	if fs, _ := scanLine(t, line); len(fs) != 0 {
		t.Fatalf("doctor flags the quoted line: %v", fs)
	}
	if _, err := AuthorizedKeysLine("/bin/reflopd\nevil", id, pub, paths.Layout{}); err == nil {
		t.Fatal("newline in path accepted")
	}
}

func scanLine(t *testing.T, line string) ([]Finding, error) {
	ak := filepath.Join(t.TempDir(), "authorized_keys")
	os.WriteFile(ak, []byte(line+"\n"), 0o600)
	return Scan(ak)
}

// runForced runs an authorized_keys line's forced command as sshd does:
// command="..." with \" turned into ", through sh, in a clean environment.
func runForced(t *testing.T, line, dir string) {
	t.Helper()
	opts := optionsField(line)
	start := strings.Index(opts, `command="`) + len(`command="`)
	var cmd strings.Builder
	for i := start; i < len(opts); i++ {
		if opts[i] == '\\' && i+1 < len(opts) && opts[i+1] == '"' {
			cmd.WriteByte('"')
			i++
			continue
		}
		if opts[i] == '"' {
			break
		}
		cmd.WriteByte(opts[i])
	}
	c := exec.Command("/bin/sh", "-c", cmd.String())
	c.Dir = dir
	c.Env = []string{"PATH=/usr/bin:/bin"}
	if b, err := c.CombinedOutput(); err != nil {
		t.Fatalf("forced command failed: %v\n%s\ncommand: %s", err, b, cmd.String())
	}
}

// sshd runs the forced command without reflopd's environment. At Level 1
// it lacked REFLOP_SYSTEM=1, so serve --stdio looked for the bridge socket
// in the reflop user's XDG directories instead of /run/reflop, and at
// Level 0 it could resolve another XDG_RUNTIME_DIR than the daemon's.
func TestForcedCommandCarriesTheDaemonsLayout(t *testing.T) {
	t.Setenv("REFLOP_HOME", "")
	dir := t.TempDir()
	exe := filepath.Join(dir, "reflopd")
	out := filepath.Join(dir, "args")
	script := "#!/bin/sh\nprintf '%s\\n' \"system=$REFLOP_SYSTEM\" \"$@\" > " + out + "\n"
	if err := os.WriteFile(exe, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	id := "09eff0b86efa2d80abf75f7dff02589f"
	for _, tc := range []struct {
		l    paths.Layout
		want string
	}{
		{paths.Layout{System: true, Run: "/run/reflop"}, "system=1\nserve\n--stdio\n--identity\n" + id + "\n--run-dir\n/run/reflop\n"},
		{paths.Layout{Run: "/home/o w/it's \"run\" $(x)"}, "system=\nserve\n--stdio\n--identity\n" + id + "\n--run-dir\n/home/o w/it's \"run\" $(x)\n"},
	} {
		line, err := AuthorizedKeysLine(exe, id, pub, tc.l)
		if err != nil {
			t.Fatal(err)
		}
		runForced(t, line, dir)
		got, _ := os.ReadFile(out)
		if string(got) != tc.want {
			t.Fatalf("reflopd saw:\n%s\nwant:\n%s", got, tc.want)
		}
		if fs, _ := scanLine(t, line); len(fs) != 0 {
			t.Fatalf("doctor flags the line: %v", fs)
		}
	}
	if _, err := AuthorizedKeysLine(exe, id, pub, paths.Layout{Run: "/run/x\ny"}); err == nil {
		t.Fatal("newline in the run directory accepted")
	}
}

// A symlinked authorized_keys (a dotfiles setup) is changed where it
// points, as sshd reads it: the link stays, and a revoke removes the line
// from the real file. An existing file keeps its mode; a new one is 0600.
func TestAuthorizedKeysThroughASymlinkKeepsLinkAndMode(t *testing.T) {
	dir := t.TempDir()
	real := filepath.Join(dir, "dotfiles", "authorized_keys")
	if err := os.MkdirAll(filepath.Dir(real), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(real, []byte("ssh-ed25519 AAAAmine me@laptop\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, ".ssh", "authorized_keys")
	if err := os.MkdirAll(filepath.Dir(link), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(real, link); err != nil {
		t.Fatal(err)
	}
	id := strings.Repeat("ab", 16)
	line := `restrict,command="reflopd serve --stdio" ssh-ed25519 AAAAguest ` + Marker + id
	if err := Append(link, line); err != nil {
		t.Fatal(err)
	}
	check := func(want string) {
		t.Helper()
		if st, err := os.Lstat(link); err != nil || st.Mode()&os.ModeSymlink == 0 {
			t.Fatalf("the symlink was replaced: %v %v", st.Mode(), err)
		}
		st, err := os.Stat(real)
		if err != nil || st.Mode().Perm() != 0o644 {
			t.Fatalf("mode of the real file: %v %v", st.Mode(), err)
		}
		b, _ := os.ReadFile(real)
		if string(b) != want {
			t.Fatalf("real file:\n%s\nwant\n%s", b, want)
		}
	}
	check("ssh-ed25519 AAAAmine me@laptop\n" + line + "\n")
	if n, err := RemoveIdentity(link, id); err != nil || n != 1 {
		t.Fatalf("RemoveIdentity: %d, %v", n, err)
	}
	check("ssh-ed25519 AAAAmine me@laptop\n")

	// A new file is private.
	fresh := filepath.Join(dir, "new", "authorized_keys")
	if err := Append(fresh, line); err != nil {
		t.Fatal(err)
	}
	if st, err := os.Stat(fresh); err != nil || st.Mode().Perm() != 0o600 {
		t.Fatalf("a new authorized_keys: %v %v", st.Mode(), err)
	}
	// A link to nothing is refused rather than replaced by a file.
	dangling := filepath.Join(dir, "dangling")
	if err := os.Symlink(filepath.Join(dir, "missing"), dangling); err != nil {
		t.Fatal(err)
	}
	if err := Append(dangling, line); err == nil {
		t.Fatal("wrote through a dangling symlink")
	}
	if st, _ := os.Lstat(dangling); st.Mode()&os.ModeSymlink == 0 {
		t.Fatal("the dangling symlink was replaced")
	}
}
