// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"strings"
	"testing"
)

// systemd expands %-specifiers and $VAR in ExecStart=, so a path or listen
// address with them must reach reflopd unchanged.
func TestQuoteArgsEscapesSystemdExpansions(t *testing.T) {
	got := quoteArgs([]string{"/opt/re%flop/reflopd", "serve", "--listen", "[::1]:7460", "/a b/$HOME"})
	want := `/opt/re%%flop/reflopd serve --listen [::1]:7460 "/a b/$$HOME"`
	if got != want {
		t.Fatalf("quoteArgs = %s\nwant       %s", got, want)
	}
}

// The user unit carries the variables that place reflopd's directories, so
// the service uses the state directory of the CLI that installed it.
func TestUserUnitPinsTheLayout(t *testing.T) {
	t.Setenv("REFLOP_HOME", "")
	t.Setenv("XDG_DATA_HOME", "/data/50%/x")
	t.Setenv("XDG_CONFIG_HOME", "relative/ignored") // paths.Resolve ignores it too
	t.Setenv("XDG_STATE_HOME", "")
	t.Setenv("XDG_CACHE_HOME", "/c")
	u := userUnit([]string{"/usr/bin/reflopd", "serve"})
	for _, want := range []string{
		"ExecStart=/usr/bin/reflopd serve\n",
		"Environment=REFLOP_SCOPED=1\n",
		`Environment="XDG_DATA_HOME=/data/50%%/x"` + "\n",
		`Environment="XDG_CACHE_HOME=/c"` + "\n",
	} {
		if !strings.Contains(u, want) {
			t.Errorf("unit lacks %q:\n%s", want, u)
		}
	}
	for _, not := range []string{"XDG_CONFIG_HOME", "XDG_STATE_HOME", "REFLOP_HOME"} {
		if strings.Contains(u, not) {
			t.Errorf("unit sets %s:\n%s", not, u)
		}
	}
	t.Setenv("REFLOP_HOME", "/srv/reflop home")
	if u := userUnit([]string{"/usr/bin/reflopd", "serve"}); !strings.Contains(u, `Environment="REFLOP_HOME=/srv/reflop home"`) {
		t.Errorf("unit lacks REFLOP_HOME:\n%s", u)
	}
}
