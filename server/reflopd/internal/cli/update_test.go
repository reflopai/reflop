// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/reflopai/reflop/server/reflopd/internal/buildinfo"
)

// --check --version reports an update only for a newer release (GH#277).
func TestUpdateCheckComparesTheVersion(t *testing.T) {
	_, run := ownerHome(t)
	old := buildinfo.Version
	buildinfo.Version = "v0.3.0"
	t.Cleanup(func() { buildinfo.Version = old })
	for _, v := range []string{"v0.2.0", "v0.3.0"} {
		mustContain(t, run(ExitOK, "update", "--check", "--version", v), "is not older than")
	}
	mustContain(t, run(ExitOK, "update", "--check", "--version", "v0.4.0"), "update available: reflopd 0.3.0 → 0.4.0")
}

// At Level 1, update targets the root-owned service binary, so a non-root
// caller is sent to sudo instead of replacing its own copy (GH#277).
func TestSystemUpdateNeedsRoot(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("runs as root")
	}
	_, run := ownerHome(t)
	t.Setenv("REFLOP_SYSTEM", "1")
	mustContain(t, run(ExitError, "update", "--version", "v0.4.0"), "sudo reflopd --system update")
}

// A Level 1 update that cannot install the runtime or bring the service up
// on the new binary puts the previous binary back, so the service keeps
// running and a plain retry is not "up to date" with a half-done update.
func TestFinishLevel1RestoresOnFailure(t *testing.T) {
	type rec struct{ steps []string }
	steps := func(r *rec, failInstall bool, readyOn string) level1Steps {
		return level1Steps{
			installRuntime: func() error {
				r.steps = append(r.steps, "install")
				if failInstall {
					return errors.New("no network")
				}
				return nil
			},
			restart: func() error { r.steps = append(r.steps, "restart"); return nil },
			ready: func(v string) error {
				r.steps = append(r.steps, "ready "+v)
				if v != readyOn {
					return errors.New("not serving")
				}
				return nil
			},
			restore: func() error { r.steps = append(r.steps, "restore"); return nil },
		}
	}
	for _, c := range []struct {
		name        string
		failInstall bool
		readyOn     string
		want        string
		ok          bool
	}{
		{"ok", false, "0.9.0", "install,restart,ready 0.9.0", true},
		{"runtime install fails", true, "0.9.0", "install,restore", false},
		{"new daemon does not come up", false, "0.8.2", "install,restart,ready 0.9.0,restore,restart,ready 0.8.2", false},
	} {
		var r rec
		err := finishLevel1(io.Discard, steps(&r, c.failInstall, c.readyOn), "0.9.0", "0.8.2")
		if (err == nil) != c.ok || strings.Join(r.steps, ",") != c.want {
			t.Errorf("%s: steps %v, err %v; want %s", c.name, r.steps, err, c.want)
		}
	}
}

// The Level 1 update passes runtime install --gpu only to a binary that has
// it, so a downgrade to an older release still installs its runtime.
func TestHasFlag(t *testing.T) {
	exe := filepath.Join(t.TempDir(), "reflopd")
	script := "#!/bin/sh\necho 'Flags:'\necho '      --gpu strings   physical GPU'\necho '      --variant string'\n"
	if err := os.WriteFile(exe, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	if !hasFlag(exe, "--gpu", "runtime", "install") || hasFlag(exe, "--force", "runtime", "install") {
		t.Error("hasFlag misread the help")
	}
	if hasFlag(filepath.Join(t.TempDir(), "missing"), "--gpu") {
		t.Error("hasFlag true for a missing binary")
	}
}
