// SPDX-License-Identifier: Apache-2.0

package selfupdate

import "testing"

func TestVersionOrder(t *testing.T) {
	// Each is older than the next.
	order := []string{
		"v0.6.2",
		"v0.6.2-3-gabc1234-dirty",              // 3 commits after v0.6.2
		"v0.6.3-0.20261205123456-abcdef123456", // Go pseudo-version before v0.6.3
		"0.6.3-next",                           // GoReleaser snapshot
		"v0.7.0-alpha",
		"v0.7.0-alpha.1",
		"v0.7.0-alpha.beta",
		"v0.7.0-rc.2",
		"v0.7.0-rc.10",
		"v0.7.0-rc1",
		"v0.7.0-rc1-2-gabcdef0",
		"v0.7.0",
		"v0.7.0-5-gabcdef0",
		"v0.7.1",
	}
	for i, a := range order {
		va, ok := Parse(a)
		if !ok {
			t.Fatalf("Parse(%q) failed", a)
		}
		for j, b := range order {
			vb, _ := Parse(b)
			if got, want := va.Less(vb), i < j; got != want {
				t.Errorf("Parse(%q).Less(Parse(%q)) = %v, want %v", a, b, got, want)
			}
		}
	}
}

func TestVersionParse(t *testing.T) {
	for s, want := range map[string]Version{
		"v0.6.2":                  {Major: 0, Minor: 6, Patch: 2},
		"0.6.2+build.5":           {Major: 0, Minor: 6, Patch: 2},
		"v0.6.2-dirty":            {Major: 0, Minor: 6, Patch: 2},
		"v0.6.2-3-gabc1234-dirty": {Major: 0, Minor: 6, Patch: 2, Dev: 3},
		"v0.7.0-rc1":              {Major: 0, Minor: 7, Patch: 0, Pre: "rc1"},
		"v0.7.0-rc1-2-gabcdef0":   {Major: 0, Minor: 7, Patch: 0, Pre: "rc1", Dev: 2},
	} {
		if got, ok := Parse(s); !ok || got != want {
			t.Errorf("Parse(%q) = %+v, %v; want %+v", s, got, ok, want)
		}
	}
	for _, s := range []string{"dev", "abc1234", "0.6", "v0.6.2 (x)"} {
		if _, ok := Parse(s); ok {
			t.Errorf("Parse(%q) succeeded", s)
		}
	}
	if s := (Version{Major: 0, Minor: 7, Patch: 0, Pre: "rc1", Dev: 2}).String(); s != "0.7.0-rc1" {
		t.Errorf("String() = %q", s)
	}
}
