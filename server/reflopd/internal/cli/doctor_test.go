// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"crypto/ed25519"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/paths"
)

func TestDoctorFlagsRootAtBothLevels(t *testing.T) {
	for _, system := range []bool{false, true} {
		var b strings.Builder
		r := &report{out: &b}
		rootCheck(r, system, 0)
		if r.critical != 1 || !strings.Contains(b.String(), "running as root") {
			t.Fatalf("system=%v: root not flagged: %q", system, b.String())
		}
		b.Reset()
		r = &report{out: &b}
		rootCheck(r, system, 1000)
		if r.critical != 0 || b.Len() != 0 {
			t.Fatalf("system=%v: a normal user flagged: %q", system, b.String())
		}
	}
}

// Below Landlock ABI 6 signals are not scoped: doctor warns (seccomp is the
// only layer for them) but does not fail; Guests are still served.
func TestDoctorLandlockABI(t *testing.T) {
	for _, c := range []struct {
		abi            int
		warn, critical int
		want           string
	}{
		{8, 0, 0, "signals scoped"}, {6, 0, 0, "signals scoped"},
		{5, 1, 0, "signals not scoped"}, {4, 1, 0, "signals not scoped"},
		{3, 1, 0, "no network rules"}, {1, 1, 0, "signals not scoped"},
		{0, 0, 1, "Landlock unavailable"},
	} {
		var b strings.Builder
		r := &report{out: &b}
		landlockCheck(r, c.abi)
		if r.warn != c.warn || r.critical != c.critical || !strings.Contains(b.String(), c.want) {
			t.Errorf("ABI %d: warn %d critical %d %q", c.abi, r.warn, r.critical, b.String())
		}
	}
}

// doctor shows weak isolation wherever it is set, config or service unit
// (GH#367): a warning while a layer is missing, a note otherwise.
func TestDoctorWeakIsolation(t *testing.T) {
	unit := map[string]string{"the user service": "/bin/reflopd serve --accept-weak-isolation"}
	for _, c := range []struct {
		config  bool
		units   map[string]string
		missing []string
		warn    int
		want    string
	}{
		{false, nil, nil, 0, ""},
		{false, map[string]string{"the user service": "/bin/reflopd serve --accept-weak-isolation-not"}, []string{"Landlock"}, 0, ""},
		{true, nil, []string{"Landlock"}, 1, "served without Landlock"},
		{false, unit, []string{"seccomp"}, 1, "--accept-weak-isolation in the user service"},
		{true, unit, nil, 0, "no effect"},
	} {
		var b strings.Builder
		r := &report{out: &b}
		weakIsolationCheck(r, c.config, c.units, c.missing)
		if r.warn != c.warn || !strings.Contains(b.String(), c.want) || c.want == "" && b.Len() != 0 {
			t.Errorf("%+v: warn %d %q", c, r.warn, b.String())
		}
	}
}

// reflopd does not serve as root (GH#367): its workers would run as uid 0.
func TestRefuseRoot(t *testing.T) {
	if err := refuseRoot(0); err == nil || !strings.Contains(err.Error(), "install --system") {
		t.Fatalf("root: %v", err)
	}
	if err := refuseRoot(1000); err != nil {
		t.Fatalf("a normal user: %v", err)
	}
}

// Without systemctl, only the unit file's ExecStart= lines count: a flag in
// a comment does not.
func TestUnitCommandFromFile(t *testing.T) {
	t.Setenv("PATH", t.TempDir()) // no systemctl
	f := filepath.Join(t.TempDir(), "reflopd.service")
	os.WriteFile(f, []byte("[Service]\n# ExecStart=/bin/reflopd serve --accept-weak-isolation\nExecStart=/bin/reflopd serve --listen=127.0.0.1:7460\n"), 0o600)
	if got := unitCommand(true, f); got != "/bin/reflopd serve --listen=127.0.0.1:7460" {
		t.Fatalf("unitCommand = %q", got)
	}
	if got := unitCommand(true, filepath.Join(t.TempDir(), "missing")); got != "" {
		t.Fatalf("no unit: %q", got)
	}
}

func TestWeakFlagSet(t *testing.T) {
	for cmd, want := range map[string]bool{
		"/bin/reflopd serve --accept-weak-isolation":                               true,
		"/bin/reflopd serve --accept-weak-isolation=true":                          true,
		"/bin/reflopd serve \"--accept-weak-isolation=1\"":                         true,
		"/bin/reflopd serve --accept-weak-isolation=false":                         false,
		"/bin/reflopd serve --accept-weak-isolation-not":                           false,
		"/bin/reflopd serve --listen=127.0.0.1:7460":                               false,
		"/bin/reflopd serve --accept-weak-isolation --accept-weak-isolation=false": false,
		"/bin/reflopd serve --accept-weak-isolation=false --accept-weak-isolation": true,
	} {
		if got := weakFlagSet(cmd); got != want {
			t.Errorf("weakFlagSet(%q) = %v", cmd, got)
		}
	}
	t.Setenv("PATH", t.TempDir()) // no systemctl
	f := filepath.Join(t.TempDir(), "reflopd.service")
	os.WriteFile(f, []byte("[Service]\nExecStart=/bin/reflopd serve \\\n  --accept-weak-isolation\n"), 0o600)
	if !weakFlagSet(unitCommand(true, f)) {
		t.Fatalf("a flag on a continuation line was missed: %q", unitCommand(true, f))
	}
	os.WriteFile(f, []byte("[Service]\n# a comment \\\nExecStart=/bin/reflopd serve\n; ExecStart=/x --accept-weak-isolation\n"), 0o600)
	if got := unitCommand(true, f); got != "/bin/reflopd serve" {
		t.Fatalf("comments: %q", got)
	}
	os.WriteFile(f, []byte("[Service]\nExecStart = /x --accept-weak-isolation\nExecStart=\nExecStart = /bin/reflopd serve\n"), 0o600)
	if got := unitCommand(true, f); got != "/bin/reflopd serve" {
		t.Fatalf("spaces around = and an empty reset: %q", got)
	}
}

func TestDoctorChecksWhatSSHDPasses(t *testing.T) {
	for _, c := range []struct {
		findings []string
		err      error
		warn     int
		want     string
	}{
		{nil, nil, 0, "only language and color"},
		{[]string{"AcceptEnv LD_PRELOAD"}, nil, 1, "AcceptEnv LD_PRELOAD"},
		{nil, errors.New("sshd is not installed"), 0, "not checked: sshd is not installed"},
	} {
		var b strings.Builder
		r := &report{out: &b}
		sshdCheck(r, func(string) ([]string, error) { return c.findings, c.err }, c.err == nil)
		if strings.Contains(b.String(), "They were not checked") != (c.err == nil) {
			t.Errorf("%v: %q", c, b.String())
		}
		if r.warn != c.warn || r.critical != 0 || !strings.Contains(b.String(), c.want) {
			t.Errorf("%v: warn %d, %q", c, r.warn, b.String())
		}
	}
}

func TestDoctorNamesKeysReflopdDidNotAdd(t *testing.T) {
	ak := filepath.Join(t.TempDir(), "authorized_keys")
	lines := "# a comment\n\nrestrict,command=\"x\" ssh-ed25519 AAAA reflop-identity=00\nssh-ed25519 BBBB me@laptop\n"
	if err := os.WriteFile(ak, []byte(lines), 0o600); err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	r := &report{out: &b}
	otherKeysCheck(r, ak)
	if r.warn != 1 || !strings.Contains(b.String(), "line 4:") {
		t.Fatalf("warn %d, %q", r.warn, b.String())
	}
}

// The guide's level 1 setup keeps the key lines outside the account's own
// file; the invitation still says that a Guest comes over ssh.
func TestSSHGuestsAreFoundByTheirInvitation(t *testing.T) {
	l := paths.Layout{State: t.TempDir()}
	if sshGuests(l) {
		t.Fatal("no Guests yet")
	}
	ids, err := auth.Open(l.Identities())
	if err != nil {
		t.Fatal(err)
	}
	pub, _, _ := ed25519.GenerateKey(nil)
	if _, err := ids.AddKey("alice", pub, "ssh", ""); err != nil {
		t.Fatal(err)
	}
	if !sshGuests(l) {
		t.Fatal("an ssh Guest was not found")
	}
}
