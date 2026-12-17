// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/reflopai/reflop/server/reflopd/internal/audit"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/paths"
	"github.com/reflopai/reflop/server/reflopd/internal/usage"
)

// ADR-101: an Owner with no daemon running and GPU 0 = gpuA. Identities
// are shown as alice@gpu0; `reflopd unpair` takes a Guest out of
// `reflopd usage` for good, the audit log keeps the Guest's history, and a
// new Guest invited with the same name starts from zero.
func TestDeletedGuestLeavesUsageButNotTheAuditLog(t *testing.T) {
	t.Setenv("REFLOP_HOME", t.TempDir())
	t.Setenv("REFLOP_AUTHORIZED_KEYS", filepath.Join(t.TempDir(), "authorized_keys"))
	old := gpuIndexSource
	gpuIndexSource = func() map[string]int { return map[string]int{gpuA: 0} }
	t.Cleanup(func() { gpuIndexSource = old })
	l, err := paths.Resolve()
	if err != nil {
		t.Fatal(err)
	}
	if err := l.Ensure(); err != nil {
		t.Fatal(err)
	}
	ids, err := auth.Open(l.Identities())
	if err != nil {
		t.Fatal(err)
	}
	alice, err := ids.AddGPUKey("alice", bytes.Repeat([]byte{1}, 32), "tls", "", gpuA)
	if err != nil {
		t.Fatal(err)
	}
	kept, _ := ids.AddKey("kept", bytes.Repeat([]byte{2}, 32), "tls", "")

	al, err := audit.Open(l.Audit(), 0)
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC().Add(-time.Minute)
	for _, id := range []*auth.Identity{alice, kept} {
		for _, r := range []audit.Record{
			{Time: now, Identity: id.Name, ID: id.ID, Session: "5e55" + id.ID[:4], Event: "session_open", Fields: map[string]any{"device": "cuda:0"}},
			{Time: now, Identity: id.Name, ID: id.ID, Session: "5e55" + id.ID[:4], Event: "execute", Fields: map[string]any{"us": 2000, "flops": 1e9}},
		} {
			if err := al.Write(r); err != nil {
				t.Fatal(err)
			}
		}
	}
	al.Close()
	ledger := filepath.Join(l.State, "usage.json")
	led, err := usage.Open(ledger, l.Audit(), ids.All) // starts from the audit log
	if err != nil {
		t.Fatal(err)
	}
	if err := led.Save(); err != nil {
		t.Fatal(err)
	}

	run := func(want int, args ...string) string {
		t.Helper()
		var out, errb bytes.Buffer
		if code := Main(args, &out, &errb); code != want {
			t.Fatalf("%v: exit %d, want %d\n%s%s", args, code, want, &out, &errb)
		}
		return out.String() + errb.String()
	}
	lacks := func(out string, not ...string) {
		t.Helper()
		for _, n := range not {
			if strings.Contains(out, n) {
				t.Fatalf("output has %q:\n%s", n, out)
			}
		}
	}

	out := run(ExitOK, "usage")
	mustContain(t, out, "alice@gpu0", "kept", "saved ledger")
	lacks(out, gpuA)
	mustContain(t, run(ExitOK, "usage", "alice@gpu0"), "alice@gpu0")
	mustContain(t, run(ExitOK, "users"), "gpu0")
	lacks(run(ExitOK, "users"), gpuA)
	mustContain(t, run(ExitOK, "audit"), "alice@gpu0")

	mustContain(t, run(ExitOK, "unpair", "alice@gpu0", "--yes"),
		`deleted "alice@gpu0", its stored datasets and snapshots, its quotas, its allowances and its usage`, `unpaired "alice@gpu0"`)

	var f struct {
		Identities map[string]json.RawMessage `json:"identities"`
	}
	b, err := os.ReadFile(ledger)
	if err != nil || json.Unmarshal(b, &f) != nil {
		t.Fatalf("ledger: %v\n%s", err, b)
	}
	if _, ok := f.Identities[alice.ID]; ok || f.Identities[kept.ID] == nil {
		t.Fatalf("usage.json after unpair:\n%s", b)
	}
	for _, args := range [][]string{{"usage"}, {"usage", "--since", "24h"}, {"usage", "--json"}} {
		out := run(ExitOK, args...)
		mustContain(t, out, "kept")
		lacks(out, "alice", alice.ID)
	}
	run(ExitError, "usage", "alice")
	// The audit log keeps her history, by every name she had.
	for _, name := range []string{"alice", "alice@gpu0", auth.ScopedName("alice", gpuA)} {
		out := run(ExitOK, "audit", "--name", name)
		mustContain(t, out, "alice@gpu0", "execute")
		lacks(out, "kept")
	}

	// Invited again: a new identity with the same name, nothing used yet,
	// and her predecessor's audit records are not hers.
	if _, err := ids.AddGPUKey("alice", bytes.Repeat([]byte{3}, 32), "tls", "", gpuA); err != nil {
		t.Fatal(err)
	}
	for _, args := range [][]string{{"usage"}, {"usage", "--since", "24h"}} {
		lacks(run(ExitOK, args...), "alice")
	}
}
