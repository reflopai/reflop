// SPDX-License-Identifier: Apache-2.0

package server

import (
	"testing"

	"github.com/reflopai/reflop/server/reflopd/internal/auth"
)

// ADR-062: `reflopd kill alice` ends alice's sessions on every GPU, as
// `reflopd users` lists her identities under one name. A target that names
// a Guest never reaches session ids, and a session id needs at least as many
// characters as `reflopd status` prints, so a Guest named like hex (a, b1,
// cafe) does not take other Guests' sessions with it.
func TestKillTargetsAGuestOnEveryGPU(t *testing.T) {
	const gpu = "gpu-00000000-1111-2222-3333-000000000000"
	s := &Server{gpuIndex: map[string]int{gpu: 3}, sessions: map[string]*Session{}}
	add := func(key, name string, id0, id1 byte) *Session {
		sess := &Session{ID: [16]byte{id0, id1}, Identity: auth.Identity{Name: name}}
		s.sessions[key] = sess
		return sess
	}
	alice := add("1", auth.ScopedName("alice", gpu), 0x11, 0xcd)
	plain := add("2", "alice", 0x12, 0xcd)
	alicex := add("3", auth.ScopedName("alicex", gpu), 0x13, 0xcd)
	bob := add("4", "bob", 0xab, 0xcd)
	cafe := add("5", "cafe", 0x99, 0xcd)   // a Guest named like hex
	other := add("6", "carol", 0xca, 0xfe) // carol's session id starts with "cafe"

	for _, c := range []struct {
		target string
		want   []*Session
	}{
		{"alice", []*Session{alice, plain}},
		{auth.ScopedName("alice", gpu), []*Session{alice}},
		{"ali", nil},
		{"bob", []*Session{bob}},
		{"abcd0000", []*Session{bob}},   // session id prefix, 8 characters
		{"abcd", nil},                   // too short for a session id
		{"ca", nil},                     // too short, and not a Guest
		{"cafe", []*Session{cafe}},      // the Guest, not carol's session "cafe…"
		{"cafe0000", []*Session{other}}, // carol's session by its id
		{"", nil},
		{"alice@gpu3", []*Session{alice}}, // ADR-101: as the Owner sees it
		{"alice@gpu0", nil},
		{"alicex@gpu3", []*Session{alicex}},
		{"99cd0000000000000000000000000000", []*Session{cafe}}, // a full session id
	} {
		match := s.killMatch(c.target, false)
		var got []*Session
		for _, sess := range []*Session{alice, plain, alicex, bob, cafe, other} {
			if match(sess) {
				got = append(got, sess)
			}
		}
		if len(got) != len(c.want) {
			t.Errorf("kill %q ends %d sessions, want %d", c.target, len(got), len(c.want))
			continue
		}
		for i := range got {
			if got[i] != c.want[i] {
				t.Errorf("kill %q ends the session of %q, want %q", c.target, got[i].Identity.Name, c.want[i].Identity.Name)
			}
		}
	}
	// `reflopd revoke` sends names only: a revoked Guest that has no session
	// left still never reaches a session id.
	if s.killMatch("abcd0000", true)(bob) {
		t.Error("a names-only kill matched a session id")
	}
	if !s.killMatch("cafe", true)(cafe) {
		t.Error("a names-only kill missed the Guest")
	}
}
