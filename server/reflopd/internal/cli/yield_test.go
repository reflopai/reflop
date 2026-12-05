// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// `reflopd yield` with no flags prints the effective setting: reflopd.toml,
// then what `yield --auto/--off` saved over it. The live suite reads it to
// put the Owner's setting back.
func TestYieldShowsTheSetting(t *testing.T) {
	home := t.TempDir()
	t.Setenv("REFLOP_HOME", home)
	run := func(args ...string) string {
		t.Helper()
		cmd := yieldCmd()
		var out bytes.Buffer
		cmd.SetOut(&out)
		cmd.SetArgs(args)
		if err := cmd.Execute(); err != nil {
			t.Fatalf("yield %v: %v", args, err)
		}
		return strings.TrimSpace(out.String())
	}
	if got := run(); got != "auto-yield off" {
		t.Fatalf("default: %q", got)
	}
	if err := os.MkdirAll(filepath.Join(home, "config"), 0o700); err != nil {
		t.Fatal(err)
	}
	toml := "[yield]\nauto = true\nsuspend = true\n"
	if err := os.WriteFile(filepath.Join(home, "config", "reflopd.toml"), []byte(toml), 0o600); err != nil {
		t.Fatal(err)
	}
	if got := run(); !strings.HasPrefix(got, "auto-yield on (suspending") {
		t.Fatalf("from reflopd.toml: %q", got)
	}
	run("--off")
	if got := run(); got != "auto-yield off" {
		t.Fatalf("after --off: %q", got)
	}
	run("--auto")
	if got := run(); got != "auto-yield on" {
		t.Fatalf("after --auto: %q", got)
	}
	cmd := yieldCmd()
	cmd.SetOut(&bytes.Buffer{})
	cmd.SetErr(&bytes.Buffer{})
	cmd.SetArgs([]string{"--suspend"})
	if err := cmd.Execute(); err == nil {
		t.Fatal("--suspend alone was accepted")
	}
}
