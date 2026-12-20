// SPDX-License-Identifier: Apache-2.0

package server

import (
	"strings"
	"sync"
	"testing"
	"time"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/gpu"
)

// evictionFixture is a GPU slot with Guest A attached and Guest B detached.
func evictionFixture() (srv *Server, a, b *Session) {
	srv = testServer(8)
	slot := &DeviceSlot{Name: "cuda:0", GPU: &gpu.GPU{}}
	a = &Session{ID: [16]byte{1}, Identity: auth.Identity{Name: "alice", ID: "a"}, Device: slot, srv: srv,
		routes: map[uint64]*route{}, conn: &clientConn{}}
	b = &Session{ID: [16]byte{2}, Identity: auth.Identity{Name: "bob", ID: "b"}, Device: slot, srv: srv,
		routes: map[uint64]*route{}, detached: time.Now().Add(-time.Minute)}
	srv.sessions[a.hex()], srv.sessions[b.hex()] = a, b
	return srv, a, b
}

func oom(stage pb.ValidationStage) *pb.Error {
	return &pb.Error{Code: pb.ErrorCode_ERROR_OUT_OF_MEMORY, Stage: stage, Message: "out of memory"}
}

// A graph larger than the whole device fails validation (OUT_OF_MEMORY at
// V5) without allocating anything. It must not end another Guest's detached
// session: before 0.1.8 any Guest could end all of them by registering such
// graphs in a loop.
func TestOOMFromValidationDoesNotEvict(t *testing.T) {
	_, a, b := evictionFixture()
	for st := range pb.ValidationStage_name {
		stage := pb.ValidationStage(st)
		if stage < pb.ValidationStage_STAGE_V0_TRANSPORT || stage > pb.ValidationStage_STAGE_V5_SAFETY {
			continue
		}
		if v := a.evictionVictim(oom(stage)); v != nil {
			t.Fatalf("OUT_OF_MEMORY at %s evicted %q", stage, v.Identity.Name)
		}
	}
	if v := a.evictionVictim(oom(pb.ValidationStage(99))); v != nil {
		t.Fatalf("an unknown stage evicted %q", v.Identity.Name)
	}
	if v := a.evictionVictim(&pb.Error{Code: pb.ErrorCode_ERROR_RESOURCE_LIMIT, Stage: pb.ValidationStage_STAGE_E3_EXECUTE}); v != nil {
		t.Fatalf("a non-OOM error evicted %q", v.Identity.Name)
	}

	// Through deliver, the path a worker response takes. b has no worker, so
	// evicting it would panic. The route's gen differs from a.conn's, so the
	// response is dropped instead of written to the fake connection.
	a.routes[7] = &route{rid: 7, kind: "register", gen: 1}
	a.deliver(&pb.Envelope{RequestId: 7, End: true, Body: &pb.Envelope_Error{
		Error: oom(pb.ValidationStage_STAGE_V5_SAFETY)}})
	if b.closed {
		t.Fatal("bob's detached session was ended by alice's oversized graph")
	}
}

// An allocation that failed while running can be helped by freeing a
// detached session's memory, as before.
func TestOOMWhileRunningEvictsOldestDetached(t *testing.T) {
	srv, a, b := evictionFixture()
	for _, stage := range []pb.ValidationStage{pb.ValidationStage_STAGE_NONE, pb.ValidationStage_STAGE_E1_BINDINGS,
		pb.ValidationStage_STAGE_E2_RUNTIME, pb.ValidationStage_STAGE_E3_EXECUTE} {
		if v := a.evictionVictim(oom(stage)); v != b {
			t.Fatalf("OUT_OF_MEMORY at %s: victim %v, want bob", stage, v)
		}
	}
	// Never the failing session itself, and never on a CPU slot.
	if v := b.evictionVictim(oom(pb.ValidationStage_STAGE_E3_EXECUTE)); v != nil {
		t.Fatalf("bob's own OOM picked %q", v.Identity.Name)
	}
	cpu := &Session{Device: &DeviceSlot{Name: "cpu"}, srv: srv}
	if v := cpu.evictionVictim(oom(pb.ValidationStage_STAGE_E3_EXECUTE)); v != nil {
		t.Fatalf("a CPU OOM picked %q", v.Identity.Name)
	}
}

// fakeDeviceMemory makes mayEvict read usedMiB of totalMiB (ok false: the
// read failed).
func fakeDeviceMemory(t *testing.T, usedMiB, totalMiB uint64, ok bool) {
	old := deviceMemory
	deviceMemory = func(gpu.GPU) (uint64, uint64, bool) { return usedMiB, totalMiB, ok }
	t.Cleanup(func() { deviceMemory = old })
}

// evicts reports whether a's failed 2 MiB allocation would end a detached
// session, as deliver decides it: a victim, and mayEvict.
func evicts(a *Session) *Session {
	e := oom(pb.ValidationStage_STAGE_NONE)
	e.Oom = &pb.OutOfMemory{Size: 2 << 20}
	if v := a.evictionVictim(e); v != nil && a.srv.mayEvict(a.Device, a.Identity.ID, e.GetOom().GetSize()) {
		return v
	}
	return nil
}

// A session whose own memory fraction (or quota) makes every allocation
// fail sees OOMs on an empty GPU. reflopd measures the GPU itself and ends
// another Guest's detached session only when it is really nearly full.
func TestOOMOnAFreeGPUDoesNotEvict(t *testing.T) {
	for _, c := range []struct {
		name        string
		used, total uint64
		ok, want    bool
	}{
		{"mostly free", 1024, 24576, true, false},
		{"nearly full", 24400, 24576, true, true},
		{"unreadable", 0, 0, false, false},
	} {
		_, a, b := evictionFixture()
		fakeDeviceMemory(t, c.used, c.total, c.ok)
		if got := evicts(a); (got == b) != c.want || (got != nil && got != b) {
			t.Errorf("%s: victim %v, want evicted %v", c.name, got, c.want)
		}
	}
}

// One Guest's failures end at most one detached session per evictEvery;
// another Guest's failures are counted apart.
func TestEvictionsAreRateLimitedPerGuest(t *testing.T) {
	srv, a, b := evictionFixture()
	fakeDeviceMemory(t, 24400, 24576, true)
	if evicts(a) != b {
		t.Fatal("the first eviction did not happen")
	}
	if v := evicts(a); v != nil {
		t.Fatalf("a second eviction for alice within %v: %q", evictEvery, v.Identity.Name)
	}
	carol := &Session{ID: [16]byte{3}, Identity: auth.Identity{Name: "carol", ID: "c"}, Device: a.Device, srv: srv,
		routes: map[uint64]*route{}, conn: &clientConn{}}
	srv.sessions[carol.hex()] = carol
	if evicts(carol) != b {
		t.Fatal("carol's failure was limited by alice's eviction")
	}
}

// max_sessions counts sessions still starting: opens that arrive while a
// worker spawns (seconds) cannot all pass a check of the finished ones.
func TestMaxSessionsCountsStartingSessions(t *testing.T) {
	srv := testServer(8)
	var wg sync.WaitGroup
	var mu sync.Mutex
	won := 0
	for i := 0; i < 20; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if srv.reserveSession("alice", 2) {
				mu.Lock()
				won++
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	if won != 2 {
		t.Fatalf("%d concurrent opens reserved a slot, want 2", won)
	}
	srv.sessions["s1"] = &Session{Identity: auth.Identity{ID: "alice"}}
	srv.unreserveSession("alice") // that one is in the table now
	if srv.reserveSession("alice", 2) {
		t.Fatal("a third session while one runs and one starts")
	}
	srv.unreserveSession("alice")
	if !srv.reserveSession("alice", 2) || srv.reserveSession("bob", 0) {
		t.Fatal("slots not given back, or a zero quota passed")
	}
}

// A victim is claimed before the GPU is measured: a client resuming it
// meanwhile is refused instead of losing the session it just resumed, and
// a claim that ends nothing is released.
func TestEvictionClaimsTheVictimFirst(t *testing.T) {
	srv, a, b := evictionFixture()
	resumed := make(chan error, 1)
	old := deviceMemory
	deviceMemory = func(gpu.GPU) (uint64, uint64, bool) {
		_, err := srv.resume(&clientConn{identity: &b.Identity}, b.ID[:]) // the client comes back meanwhile
		resumed <- err
		return 1024, 24576, true // mostly free: nothing is ended
	}
	t.Cleanup(func() { deviceMemory = old })
	if srv.evictDetached(b, a.Device, a.Identity.ID, 2<<20, "test") {
		t.Fatal("ended a session on a GPU with memory to spare")
	}
	if err := <-resumed; err == nil || !strings.Contains(err.Error(), "being ended") {
		t.Fatalf("resume during the measurement: %v", err)
	}
	if b.evicting {
		t.Fatal("the claim was not released")
	}
	if _, err := srv.resume(&clientConn{identity: &b.Identity}, b.ID[:]); err != nil {
		t.Fatalf("resume after the claim was released: %v", err)
	}
}

// A successful open turns its max_sessions reservation into the session
// under one lock: a concurrent open does not count it twice.
func TestReservationBecomesTheSession(t *testing.T) {
	srv := testServer(8)
	if !srv.reserveSession("alice", 2) {
		t.Fatal("first reservation")
	}
	reserved := true
	if !srv.addSession(&Session{ID: [16]byte{7}, Identity: auth.Identity{ID: "alice"}}, &reserved) || reserved {
		t.Fatal("the reservation was not turned into the session")
	}
	if !srv.reserveSession("alice", 2) {
		t.Fatal("one session and no reservation left counted as two")
	}
}

// A second eviction attempt neither takes nor releases a claim another
// attempt holds, and a claimed session is not picked again.
func TestEvictionClaimIsExclusive(t *testing.T) {
	srv, a, b := evictionFixture()
	b.evicting = true // another attempt is measuring
	if srv.evictDetached(b, a.Device, a.Identity.ID, 0, "test") {
		t.Fatal("a claimed session was ended by a second attempt")
	}
	if !b.evicting {
		t.Fatal("the second attempt released the first attempt's claim")
	}
	if v := srv.oldestDetached(a.Device); v != nil {
		t.Fatalf("a claimed session was picked again: %q", v.Identity.Name)
	}
}
