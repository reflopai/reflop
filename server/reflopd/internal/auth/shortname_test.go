// SPDX-License-Identifier: Apache-2.0

package auth

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

// ADR-101: reflopd shows alice@<gpu-uuid> as alice@gpu<physical index>.
func TestShortName(t *testing.T) {
	const gpu = "gpu-00000000-1111-2222-3333-000000000000"
	index := map[string]int{gpu: 1}
	for full, want := range map[string]string{
		ScopedName("alice", gpu): "alice@gpu1",
		"alice":                  "alice",
		// A GPU that is not in the machine now keeps its UUID.
		ScopedName("alice", "gpu-00000000-1111-2222-3333-999999999999"): ScopedName("alice", "gpu-00000000-1111-2222-3333-999999999999"),
	} {
		if got := ShortName(full, index); got != want {
			t.Errorf("ShortName(%q) = %q, want %q", full, got, want)
		}
	}
	if got := ShortName(ScopedName("alice", gpu), nil); got != ScopedName("alice", gpu) {
		t.Errorf("without a GPU index: %q", got)
	}
	for s, want := range map[string]struct {
		name  string
		index int
		ok    bool
	}{
		"alice@gpu1":             {"alice", 1, true},
		"e2e-a@gpu12":            {"e2e-a", 12, true},
		"alice":                  {},
		"alice@gpu":              {},
		"alice@gpu-1":            {},
		"alice@gpu1x":            {},
		"Alice@gpu1":             {},
		"@gpu1":                  {},
		ScopedName("alice", gpu): {},
	} {
		name, index, ok := ParseShortName(s)
		if name != want.name || index != want.index || ok != want.ok {
			t.Errorf("ParseShortName(%q) = %q, %d, %v", s, name, index, ok)
		}
	}
}

// All, unlike List, reports a read error instead of an empty store.
func TestAllReportsReadErrors(t *testing.T) {
	dir := t.TempDir()
	s, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	if list, err := s.All(); err != nil || len(list) != 0 {
		t.Fatalf("empty store: %v, %v", list, err)
	}
	if _, err := s.AddKey("alice", bytes.Repeat([]byte{1}, 32), "tls", ""); err != nil {
		t.Fatal(err)
	}
	if list, err := s.All(); err != nil || len(list) != 1 || list[0].Name != "alice" {
		t.Fatalf("one identity: %v, %v", list, err)
	}
	if err := os.WriteFile(filepath.Join(dir, "identities.json"), []byte(`{"identities": [`), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := s.All(); err == nil {
		t.Fatal("All read a truncated identities.json as fine")
	}
}
