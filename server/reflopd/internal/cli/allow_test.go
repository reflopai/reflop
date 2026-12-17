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
