// SPDX-License-Identifier: Apache-2.0

package paths

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func testLayout(root string) Layout {
	return Layout{Config: filepath.Join(root, "config"), State: filepath.Join(root, "state"),
		Runtime: filepath.Join(root, "runtime"), Run: filepath.Join(root, "run"), Scratch: filepath.Join(root, "scratch")}
}

// Ensure creates owner-only directories, and fixes the mode of ones the
// Owner already has.
func TestEnsureCreatesPrivateDirs(t *testing.T) {
	l := testLayout(t.TempDir())
	if err := os.MkdirAll(l.Run, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := l.Ensure(); err != nil {
		t.Fatal(err)
	}
	for _, d := range []string{l.Config, l.State, l.Run, l.Scratch, l.Audit()} {
		fi, err := os.Stat(d)
		if err != nil {
			t.Fatal(err)
		}
		if fi.Mode().Perm() != 0o700 {
			t.Errorf("%s has mode %v, want 0700", d, fi.Mode().Perm())
		}
	}
}

// A directory (or symlink) that another user owns is refused: that is how
// a local user who created the predictable /tmp run directory first would
// get reflopd to put its sockets and pid file in their hands. The old code
// ignored the EPERM from chmod and used it.
func TestCheckOwnedRefusesAnotherUsersDir(t *testing.T) {
	me := os.Geteuid()
	other := me + 1
	dir := t.TempDir()
	if err := checkOwned(dir, me); err != nil {
		t.Fatalf("own directory refused: %v", err)
	}
	err := checkOwned(dir, other)
	if err == nil || !strings.Contains(err.Error(), "XDG_RUNTIME_DIR") {
		t.Fatalf("directory of another uid accepted (err %v)", err)
	}
	link := filepath.Join(t.TempDir(), "link")
	if err := os.Symlink(dir, link); err != nil {
		t.Fatal(err)
	}
	if err := checkOwned(link, me); err != nil {
		t.Fatalf("the Owner's own symlink to their directory refused: %v", err)
	}
	if err := checkOwned(link, other); err == nil {
		t.Fatal("a symlink owned by someone else was accepted")
	}
	file := filepath.Join(t.TempDir(), "file")
	if err := os.WriteFile(file, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := checkOwned(file, me); err == nil {
		t.Fatal("a regular file was accepted as a directory")
	}
}

// Ensure fails on a directory it cannot take over, instead of going on.
func TestEnsureRefusesARootOwnedRunDir(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("runs as root")
	}
	fi, err := os.Stat("/")
	if err != nil {
		t.Fatal(err)
	}
	if owner, _ := fileUID(fi); owner == os.Geteuid() {
		t.Skip("/ belongs to this user")
	}
	l := testLayout(t.TempDir())
	l.Run = "/"
	if err := l.Ensure(); err == nil {
		t.Fatal("Ensure accepted a run directory that belongs to another user")
	}
}
