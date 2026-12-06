// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/reflopai/reflop/server/reflopd/internal/audit"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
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
