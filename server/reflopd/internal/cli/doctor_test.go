// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"strings"
	"testing"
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
