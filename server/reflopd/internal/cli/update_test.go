// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"os"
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
