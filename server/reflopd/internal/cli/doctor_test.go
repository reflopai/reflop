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
