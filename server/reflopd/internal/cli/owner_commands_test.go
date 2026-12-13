// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/reflopai/reflop/server/reflopd/internal/audit"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/config"
	"github.com/reflopai/reflop/server/reflopd/internal/paths"
	"github.com/reflopai/reflop/server/reflopd/internal/server"
	"github.com/reflopai/reflop/server/reflopd/internal/usage"
)

func ownerHome(t *testing.T) (paths.Layout, func(want int, args ...string) string) {
	t.Helper()
	t.Setenv("REFLOP_HOME", t.TempDir())
	t.Setenv("REFLOP_AUTHORIZED_KEYS", filepath.Join(t.TempDir(), "authorized_keys"))
	old := gpuIndexSource
	gpuIndexSource = func() map[string]int { return map[string]int{} }
	t.Cleanup(func() { gpuIndexSource = old })
	l, err := paths.Resolve()
	if err != nil {
		t.Fatal(err)
	}
	if err := l.Ensure(); err != nil {
		t.Fatal(err)
	}
	return l, func(want int, args ...string) string {
		t.Helper()
		var out, errb bytes.Buffer
		if code := Main(args, &out, &errb); code != want {
			t.Fatalf("%v: exit %d, want %d\n%s%s", args, code, want, &out, &errb)
		}
		return out.String() + errb.String()
	}
}

// An invite that has expired before it is made is refused.
func TestInviteRefusesNonPositiveExpiry(t *testing.T) {
	_, run := ownerHome(t)
	for _, e := range []string{"0s", "-1h"} {
		mustContain(t, run(ExitUsage, "invite", "--name", "alice", "--expires", e), "already expired")
	}
}

// deleteIdentity deletes the identity before its data: when that fails
// (here, the Guest is active again), the data is still there.
func TestDeleteIdentityKeepsDataWhenTheIdentityStays(t *testing.T) {
	l, _ := ownerHome(t)
	ids, err := auth.Open(l.Identities())
	if err != nil {
		t.Fatal(err)
	}
	id, err := ids.AddKey("alice", bytes.Repeat([]byte{1}, 32), "tls", "")
	if err != nil {
		t.Fatal(err)
	}
	dir := l.IdentityStore(id.ID)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := deleteIdentity(&out, l, ids, *id); err == nil {
		t.Fatal("an active identity was deleted")
	}
	if _, err := os.Stat(dir); err != nil {
		t.Fatalf("its data went anyway: %v", err)
	}
}

// Short fields in a status reply or an audit record do not crash the CLI.
func TestShortFieldsDoNotPanic(t *testing.T) {
	l, run := ownerHome(t)
	var out bytes.Buffer
	st := server.StatusView{Fingerprint: "ab", Sessions: []server.SessionView{{ID: "12", Identity: "alice"}}}
	if err := printStatus(&out, st, false); err != nil {
		t.Fatal(err)
	}
	if err := printStatus(&out, st, true); err != nil {
		t.Fatal(err)
	}
	al, err := audit.Open(l.Audit(), 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := al.Write(audit.Record{Identity: "alice", ID: strings.Repeat("a", 32), Session: "5e", Event: "execute"}); err != nil {
		t.Fatal(err)
	}
	al.Close()
	mustContain(t, run(ExitOK, "audit"), " 5e execute")
}

// `reflopd usage alice` details every GPU alice is paired with, not only
// the first.
func TestUsageDetailCoversEveryIdentity(t *testing.T) {
	_, _ = ownerHome(t)
	rep := usage.Report{Since: time.Now().Add(-time.Hour), Source: "test", Identities: map[string]*usage.Totals{
		"a1": {Name: "alice@gpu-00000000-1111-2222-3333-000000000000", DeviceUs: 2e6, Executes: 2,
			ByDevice: map[string]uint64{"cuda:0": 2e6}},
		"a2": {Name: "alice@gpu-00000000-1111-2222-3333-222222222222", DeviceUs: 1e6, Executes: 1,
			ByDevice: map[string]uint64{"cuda:1": 1e6}},
	}}
	var out bytes.Buffer
	if err := printUsage(&out, rep, true, time.Now()); err != nil {
		t.Fatal(err)
	}
	mustContain(t, out.String(), "on cuda:0: 2.0s", "on cuda:1: 1.0s")
}

// `reflopd audit`, `status` and `top` print text that Guest requests can
// shape (worker error messages in audit fields, for one). Control
// characters, line breaks and bidi controls never reach the terminal.
func TestOwnerOutputDropsControlAndBidiCharacters(t *testing.T) {
	const evil = "boom\x1b]0;owned\x07\x1b[2J\r\nfake line\u202e\u2066\u009b"
	if got := clean(evil); got != "boom]0;owned[2J  fake line" {
		t.Fatalf("clean = %q", got)
	}
	if got := clean("naïve 日本 a\tb"); got != "naïve 日本 a b" {
		t.Fatalf("ordinary text changed: %q", got)
	}

	l, run := ownerHome(t)
	al, err := audit.Open(l.Audit(), 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := al.Write(audit.Record{Identity: "alice", ID: strings.Repeat("a", 32), Session: strings.Repeat("5e", 16),
		Event: "request_failed", Fields: map[string]any{"error": evil}}); err != nil {
		t.Fatal(err)
	}
	al.Close()
	out := run(ExitOK, "audit")
	if strings.ContainsAny(out, "\x1b\x07\r\u202e\u2066\u009b") || strings.Count(out, "\n") != 1 {
		t.Fatalf("audit printed control or bidi characters, or split the record:\n%q", out)
	}
	mustContain(t, out, "error=boom]0;owned[2J  fake line")

	var buf bytes.Buffer
	st := server.StatusView{Version: "0.7.1", Fingerprint: strings.Repeat("ab", 16), Devices: []string{"cuda:0 " + evil},
		Sessions: []server.SessionView{{ID: strings.Repeat("5e", 16), Identity: "alice", Device: evil}}}
	for _, detail := range []bool{false, true} {
		buf.Reset()
		if err := printStatus(&buf, st, detail); err != nil {
			t.Fatal(err)
		}
		if strings.ContainsAny(buf.String(), "\x1b\x07\r\u202e\u2066\u009b") {
			t.Fatalf("status printed control or bidi characters:\n%q", buf.String())
		}
	}
}

// --address wins over reflopd.toml's advertise, a bad address is refused,
// and an invite with nowhere to dial is not made (GH#279).
func TestInviteAddresses(t *testing.T) {
	ownerHome(t)
	cfg := config.Defaults()
	cfg.Listen = nil
	cfg.Advertise = []string{"lan.example:7460"}
	got, err := inviteAddresses(cfg, []string{"vpn.example:7460"}, nil)
	if err != nil || strings.Join(got, ",") != "vpn.example:7460" {
		t.Fatalf("--address with advertise set: %v, %v", got, err)
	}
	if got, err = inviteAddresses(cfg, nil, nil); err != nil || strings.Join(got, ",") != "lan.example:7460" {
		t.Fatalf("advertise: %v, %v", got, err)
	}
	if _, err = inviteAddresses(cfg, []string{"vpn.example"}, nil); err == nil {
		t.Fatal("accepted an --address without a port")
	}
	if _, err = inviteAddresses(cfg, []string{"vpn.example:"}, nil); err == nil {
		t.Fatal("accepted an --address with an empty port")
	}
	cfg.Advertise = []string{"lan.example"}
	if got, err = inviteAddresses(cfg, []string{"vpn.example:7460"}, nil); err != nil || strings.Join(got, ",") != "vpn.example:7460" {
		t.Fatalf("--address over a bad advertise entry: %v, %v", got, err)
	}
	if _, err = inviteAddresses(cfg, nil, nil); err == nil {
		t.Fatal("accepted an advertise entry without a port")
	}
	cfg.Advertise = []string{"lan.example:"}
	if _, err = inviteAddresses(cfg, nil, nil); err == nil {
		t.Fatal("accepted an advertise entry with an empty port")
	}
	cfg.Advertise = nil
	if _, err = inviteAddresses(cfg, nil, nil); err == nil {
		t.Fatal("made an invite with no address")
	}
}

// A bad --address stops the invite before it is created.
func TestInviteRefusesABadAddress(t *testing.T) {
	l, run := ownerHome(t)
	mustContain(t, run(ExitUsage, "invite", "--name", "alice", "--address", "gpu.example"), "host:port")
	b, err := os.ReadFile(filepath.Join(l.Identities(), "identities.json"))
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		t.Fatal(err)
	}
	if strings.Contains(string(b), "alice") {
		t.Fatalf("an invite was created: %s", b)
	}
}
