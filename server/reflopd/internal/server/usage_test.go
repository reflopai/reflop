// SPDX-License-Identifier: Apache-2.0

package server

import (
	"bytes"
	"path/filepath"
	"testing"
	"time"

	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/paths"
	"github.com/reflopai/reflop/server/reflopd/internal/usage"
)

func TestGuestUsageIsOwnAndLive(t *testing.T) {
	dir := t.TempDir()
	alice := auth.Identity{ID: "a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1", Name: "alice"}
	bob := auth.Identity{ID: "b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0", Name: "bob"}
	l, err := usage.Open(filepath.Join(dir, "usage.json"), filepath.Join(dir, "audit"),
		func() ([]auth.Identity, error) { return []auth.Identity{alice, bob}, nil })
	if err != nil {
		t.Fatal(err)
	}
	l.SessionOpen(alice.ID, "alice")
	l.Execute(alice.ID, "alice", "cuda:0", 4000, 2e12, 77)
	l.Execute(alice.ID, "alice", "cpu", 1000, 1e9, 5)
	l.Execute(bob.ID, "bob", "cuda:0", 9e6, 9e15, 9)

	s := &Server{usage: l, sessions: map[string]*Session{}, conns: map[*clientConn]bool{}}
	live := &Session{Identity: alice, created: time.Now().Add(-2 * time.Second)}
	s.sessions["a"] = live
	s.sessions["b"] = &Session{Identity: bob, created: time.Now().Add(-time.Hour)}
	ca, cb := &clientConn{}, &clientConn{}
	ca.account.Store(&alice)
	ca.bytesUp.Store(100)
	ca.bytesDown.Store(200)
	cb.account.Store(&bob)
	cb.bytesUp.Store(1 << 30)
	s.conns[ca], s.conns[cb], s.conns[&clientConn{}] = true, true, true // the last is unauthenticated

	u := s.guestUsage(alice.ID, "alice")
	if u.IdentityName != "alice" || u.Executes != 2 || u.DeviceUs != 5000 || u.Flops != 2e12+1e9 ||
		u.PeakMemoryBytes != 77 || u.Sessions != 1 || u.BytesUp != 100 || u.BytesDown != 200 {
		t.Fatalf("alice: %+v", u)
	}
	if u.SessionUs < 2e6 || u.SessionUs > 60e6 {
		t.Fatalf("live session time %d µs", u.SessionUs)
	}
	if len(u.ByDevice) != 2 || u.ByDevice[0].Device != "cpu" || u.ByDevice[0].DeviceUs != 1000 ||
		u.ByDevice[1].Device != "cuda:0" || u.ByDevice[1].DeviceUs != 4000 {
		t.Fatalf("by device: %+v", u.ByDevice)
	}
	if u.FirstUnix == 0 || u.LastUnix < u.FirstUnix || u.SinceUnix == 0 {
		t.Fatalf("times: %+v", u)
	}

	if n := s.guestUsage("c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0", "carol"); n.IdentityName != "carol" || n.Executes != 0 || n.DeviceUs != 0 || n.FirstUnix != 0 {
		t.Fatalf("an identity with no usage: %+v", n)
	}
	// The Owner's view still sees everyone.
	if all := s.usageNow(""); len(all.Identities) != 2 || all.Identities[bob.ID].BytesUp != 1<<30 || all.Identities[bob.ID].Name != "bob" {
		t.Fatalf("owner view: %+v", all.Identities)
	}
}

// ADR-101: when `reflopd users delete` or `unpair` tells the daemon to
// reload, the deleted identity leaves the usage ledger, in memory and on
// disk, and a connection of it that closes afterwards does not bring it back.
// Its audit records stay.
func TestReloadForgetsDeletedIdentityUsage(t *testing.T) {
	dir := t.TempDir()
	s := testServer(8)
	s.layout = paths.Layout{Config: filepath.Join(dir, "config"), State: dir}
	ids, err := auth.Open(filepath.Join(dir, "identities"))
	if err != nil {
		t.Fatal(err)
	}
	s.ids = ids
	gone, _ := ids.AddKey("gone", bytes.Repeat([]byte{1}, 32), "ssh", "")
	kept, _ := ids.AddKey("kept", bytes.Repeat([]byte{2}, 32), "ssh", "")
	ledger := filepath.Join(dir, "usage.json")
	if s.usage, err = usage.Open(ledger, filepath.Join(dir, "audit"), ids.All); err != nil {
		t.Fatal(err)
	}
	s.usage.Execute(gone.ID, gone.Name, "cpu", 1000, 1, 1)
	s.usage.Execute(kept.ID, kept.Name, "cpu", 2000, 1, 1)
	if err := s.usage.Save(); err != nil {
		t.Fatal(err)
	}

	if _, err := ids.Revoke("gone"); err != nil {
		t.Fatal(err)
	}
	if err := s.Reload(); err != nil {
		t.Fatal(err)
	}
	if s.usageNow("").Identities[gone.ID] == nil {
		t.Fatal("a revoked (not deleted) identity lost its usage")
	}
	if _, err := ids.Delete("gone"); err != nil {
		t.Fatal(err)
	}
	if err := s.Reload(); err != nil {
		t.Fatal(err)
	}
	s.usage.Transfer(gone.ID, gone.Name, 5, 5)
	rep := s.usageNow("")
	if rep.Identities[gone.ID] != nil || rep.Identities[kept.ID] == nil || len(rep.Identities) != 1 {
		t.Fatalf("after deleting gone: %+v", rep.Identities)
	}
	onDisk, err := usage.Load(ledger, filepath.Join(dir, "audit"),
		func() ([]auth.Identity, error) { return []auth.Identity{*gone, *kept}, nil })
	if err != nil {
		t.Fatal(err)
	}
	if onDisk.Identities[gone.ID] != nil {
		t.Fatal("the saved ledger still has the deleted identity")
	}
}
