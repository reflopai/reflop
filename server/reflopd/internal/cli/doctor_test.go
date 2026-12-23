// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"crypto/ed25519"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"os/user"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"

	"github.com/reflopai/reflop/pkg/opset"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/config"
	"github.com/reflopai/reflop/server/reflopd/internal/paths"
	"github.com/reflopai/reflop/server/reflopd/internal/server"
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

// doctor lists what the Owner switched off (GH#389), read from a config file
// as doctor reads it.
func TestDoctorListsWhatIsSwitchedOff(t *testing.T) {
	listed := func(toml string) string {
		t.Helper()
		dir := t.TempDir()
		file := filepath.Join(dir, "reflopd.toml")
		if err := os.WriteFile(file, []byte(toml), 0o600); err != nil {
			t.Fatal(err)
		}
		cfg, err := config.Load(file, filepath.Join(dir, "settings.json"))
		if err != nil {
			t.Fatal(err)
		}
		var b strings.Builder
		r := &report{out: &b}
		switchedOffCheck(r, cfg)
		if r.warn != 0 || r.critical != 0 {
			t.Errorf("an Owner's choice is reported as a problem: %q", b.String())
		}
		return b.String()
	}
	linalg := 0
	for _, o := range opset.All() {
		if o.Capability == "linalg" {
			linalg++
		}
	}
	got := listed(`[ops]
disabled = ["aten.mm.default", "aten._scaled_mm.default", "aten.mm.default"]
capabilities = { linalg = false, fp8 = false, cuda_graphs = false, fused_attention = false, complex = true, session_generators = false, sdpa_efficient_float16 = false }
`)
	for _, want := range []string{
		"(ops.disabled): aten._scaled_mm.default, aten.mm.default\n",
		fmt.Sprintf("linalg (%d operators)\n", linalg),
		"fp8 (1 operator, and tensors of its dtypes)\n",
		"cuda_graphs (no operators)\n",
		"fused_attention (2 operators on a GPU, no operators on the CPU)\n",
		"hidden from Guests, but not refused (ops.capabilities): sdpa_efficient_float16, session_generators\n",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("no %q in:\n%s", want, got)
		}
	}
	if strings.Contains(got, "complex") {
		t.Errorf("a group that is on is listed:\n%s", got)
	}
	if got := listed(""); !strings.Contains(got, "switches nothing off") {
		t.Errorf("the default config: %q", got)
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

// The running daemon decides, then the unit's --listen, then the
// configuration; and only a loopback IP or localhost is loopback.
func TestDoctorSaysWhereReflopdListens(t *testing.T) {
	config := []string{"127.0.0.1:7460"}
	for _, c := range []struct {
		running []string
		unit    string
		want    string
	}{
		{nil, "", "will listen on 127.0.0.1:7460 (loopback only)"},
		{[]string{"0.0.0.0:7460"}, "", "listens on 0.0.0.0:7460: reachable from the network"},
		{[]string{"127.0.0.1:7460"}, "/x serve --listen=0.0.0.0:7460", "listens on 127.0.0.1:7460 (loopback only)"},
		{nil, "/x serve --listen=0.0.0.0:7460", "will listen on 0.0.0.0:7460: reachable from the network"},
		{nil, `/x serve --listen "[::1]:7460"`, "will listen on [::1]:7460 (loopback only)"},
		{[]string{"127.0.0.1.nip.io:7460"}, "", "reachable from the network"},
		{[]string{"localhost.example.com:7460"}, "", "reachable from the network"},
		{[]string{"localhost:7460"}, "", "loopback only"},
	} {
		var b strings.Builder
		listenCheck(&report{out: &b}, c.running, listenFlags(c.unit), config)
		if !strings.Contains(b.String(), c.want) || strings.Count(b.String(), "listen") != 1 {
			t.Errorf("%v %q: %q, want %q", c.running, c.unit, b.String(), c.want)
		}
	}
	if got := listenFlags("/x serve --listen=a:1,b:2 --listen c:3"); !slices.Equal(got, []string{"a:1", "b:2", "c:3"}) {
		t.Errorf("listenFlags: %q", got)
	}
}

// The addresses come from the daemon that answers on the control socket; one
// that does not answer is not "not running".
func TestDoctorAsksTheDaemon(t *testing.T) {
	l := paths.Layout{Run: t.TempDir()}
	if _, err := daemonListens(l); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("no daemon: %v", err)
	}
	ln, err := net.Listen("unix", l.ControlSocket())
	if err != nil {
		t.Fatal(err)
	}
	answer := make(chan bool, 2)
	answer <- true
	answer <- false
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			var req server.ControlRequest
			if json.NewDecoder(c).Decode(&req) == nil && <-answer {
				json.NewEncoder(c).Encode(server.ControlResponse{OK: true, Data: []byte(`{"listen":["0.0.0.0:7460"]}`)})
			}
			c.Close()
		}
	}()
	got, err := daemonListens(l)
	if err != nil || !slices.Equal(got, []string{"0.0.0.0:7460"}) {
		t.Fatalf("a running daemon: %q, %v", got, err)
	}
	if _, err := daemonListens(l); err == nil || errors.Is(err, os.ErrNotExist) || errors.Is(err, syscall.ECONNREFUSED) {
		t.Fatalf("a daemon that does not answer: %v", err)
	}
	ln.(*net.UnixListener).SetUnlinkOnClose(false)
	ln.Close()
	if _, err := daemonListens(l); !errors.Is(err, syscall.ECONNREFUSED) {
		t.Fatalf("a socket left behind: %v", err)
	}
}

// install --system uses an existing account only if it is a service's, and
// uninstall --purge deletes only one that install created.
func TestTheServiceAccountIsChecked(t *testing.T) {
	old := loginDefs
	defer func() { loginDefs = old }()
	loginDefs = filepath.Join(t.TempDir(), "login.defs")
	for _, c := range []struct {
		defs     string
		yes, not []int
	}{
		{"", []int{1, 998, 999}, []int{-1, 0, 1000, 2500}},
		{"# SYS_UID_MAX 5000\nUID_MIN\t\t\t 1000\nUID_MAX 60000\n", []int{999}, []int{0, 1000, 2500}},
		{"UID_MIN 1000\nSYS_UID_MIN 2000\nSYS_UID_MAX 2999\n", []int{999, 2000, 2999}, []int{0, 1000, 1999, 3000}},
		{"UID_MIN 500\n", []int{499}, []int{0, 500, 998}},
	} {
		if err := os.WriteFile(loginDefs, []byte(c.defs), 0o600); err != nil {
			t.Fatal(err)
		}
		for i, uid := range append(append([]int{}, c.yes...), c.not...) {
			if systemUID(uid) != (i < len(c.yes)) {
				t.Errorf("%q: uid %d: %v", c.defs, uid, systemUID(uid))
			}
		}
	}
	os.Remove(loginDefs)
	for _, c := range []struct {
		name       string
		u          user.User
		use, erase bool
	}{
		{"created by install", user.User{Uid: "998", HomeDir: paths.SystemRoot, Name: accountNote}, true, true},
		{"from an earlier version", user.User{Uid: "998", HomeDir: paths.SystemRoot}, true, false},
		{"a person's", user.User{Uid: "1001", HomeDir: "/home/reflop"}, false, false},
		{"a person's, with the note", user.User{Uid: "1001", HomeDir: "/home/reflop", Name: accountNote}, false, false},
		{"another service's", user.User{Uid: "998", HomeDir: "/srv/reflop"}, false, false},
		{"root", user.User{Uid: "0", HomeDir: paths.SystemRoot, Name: accountNote}, false, false},
	} {
		if err := checkAccount(&c.u); (err == nil) != c.use {
			t.Errorf("%s: checkAccount: %v", c.name, err)
		}
		if ours(&c.u) != c.erase {
			t.Errorf("%s: ours: %v", c.name, !c.erase)
		}
	}
}
