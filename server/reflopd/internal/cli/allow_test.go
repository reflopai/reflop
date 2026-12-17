// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"slices"
	"testing"
	"time"

	"github.com/reflopai/reflop/server/reflopd/internal/audit"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/config"
)

// ADR-167: `reflopd allow` and `disallow` keep a Guest's allowances in
// settings.json under its identity, as quotas are, and audit each change.
func TestAllowAndDisallow(t *testing.T) {
	l, run := quotaOwner(t)
	alice := auth.ScopedName("alice", gpuA)
	allowed := func() []string {
		t.Helper()
		cfg, err := config.Load(l.ConfigFile(), settingsPath(l))
		if err != nil {
			t.Fatal(err)
		}
		return cfg.Allow[alice]
	}
	mustContain(t, run(ExitOK, "allow", "alice"), "allowed nothing")
	mustContain(t, run(ExitOK, "allow", "alice", "sleep", "gpu-info"), "gpu-info, sleep")
	if got := allowed(); !slices.Equal(got, []string{"gpu-info", "sleep"}) {
		t.Fatalf("stored %v", got)
	}
	run(ExitOK, "allow", "alice", "gpu-info") // no change
	mustContain(t, run(ExitUsage, "allow", "alice", "root"), `unknown allowance "root"`, "gpu-info")
	mustContain(t, run(ExitOK, "disallow", "alice", "sleep"), "gpu-info")
	if got := allowed(); !slices.Equal(got, []string{"gpu-info"}) {
		t.Fatalf("after disallow: %v", got)
	}
	run(ExitUsage, "disallow", "alice")
	run(ExitUsage, "disallow", "alice", "sleep", "--all")
	mustContain(t, run(ExitOK, "disallow", "alice", "--all"), "nothing")
	if got := allowed(); len(got) != 0 {
		t.Fatalf("after --all: %v", got)
	}
	// bob has two GPUs: as for quotas, --gpu picks one.
	run(ExitUsage, "allow", "bob", "gpu-info")
	run(ExitOK, "allow", "bob", "--gpu", "2", "gpu-info")

	recs, err := audit.QueryFunc(l.Audit(), func(r audit.Record) bool { return r.Event == "allowances_changed" },
		time.Now().Add(-time.Hour), 100)
	if err != nil {
		t.Fatal(err)
	}
	if len(recs) != 4 { // the no-op and the refused commands write none
		t.Fatalf("%d audit records: %+v", len(recs), recs)
	}
	if recs[0].Identity != alice || recs[3].Identity != auth.ScopedName("bob", gpuC) {
		t.Fatalf("records for %q and %q", recs[0].Identity, recs[3].Identity)
	}
}

// A running daemon that refuses the reload keeps the allowances it had:
// the command says so (the change stays saved), and running it again
// retries the reload even though the file has nothing new.
func TestAllowSaysWhenTheDaemonDidNotApplyIt(t *testing.T) {
	l, run := quotaOwner(t)
	msg := "checkpoints.interval must be at least 5m0s"
	fakeReloadErr.Store(&msg)
	t.Cleanup(func() { fakeReloadErr.Store(nil) })
	mustContain(t, run(ExitError, "allow", "alice", "gpu-info"), "did not apply", msg)
	cfg, err := config.Load(l.ConfigFile(), settingsPath(l))
	if err != nil || !slices.Equal(cfg.Allow[auth.ScopedName("alice", gpuA)], []string{"gpu-info"}) {
		t.Fatalf("saved: %v %v", cfg.Allow, err)
	}
	run(ExitError, "allow", "alice", "gpu-info")
	fakeReloadErr.Store(nil)
	before := fakeReloads.Load()
	run(ExitOK, "allow", "alice", "gpu-info")
	if fakeReloads.Load() != before+1 {
		t.Fatal("an unchanged allowance asked for no reload")
	}
}

// Deleting an identity deletes its allowances: a Guest paired later under
// the same name does not inherit them.
func TestDeletingAGuestDeletesItsAllowances(t *testing.T) {
	l, run := quotaOwner(t)
	alice := auth.ScopedName("alice", gpuA)
	run(ExitOK, "allow", "alice", "gpu-info")
	run(ExitOK, "revoke", "alice")
	mustContain(t, run(ExitOK, "users", "delete", "alice"), "its allowances")
	cfg, err := config.Load(l.ConfigFile(), settingsPath(l))
	if err != nil {
		t.Fatal(err)
	}
	if _, still := cfg.Allow[alice]; still {
		t.Fatalf("allowances after delete: %v", cfg.Allow)
	}
}
