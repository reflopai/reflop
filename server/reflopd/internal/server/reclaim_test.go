// SPDX-License-Identifier: Apache-2.0

package server

import (
	"errors"
	"testing"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/gpu"
)

// After pause --now or auto-yield has suspended GPU work, a new GPU
// session is refused until resume: its worker would take the memory the
// Owner just took back.
func TestReclaimedGPURefusesNewSessions(t *testing.T) {
	srv, _, _, _ := snapFixture(t)
	slot := &DeviceSlot{PB: &pb.Device{Kind: pb.DeviceKind_DEVICE_CUDA}, Name: "cuda:0", GPU: &gpu.GPU{UUID: "GPU-test"}}
	slots := []*DeviceSlot{slot}
	srv.slots.Store(&slots)
	c := &clientConn{srv: srv, identity: &auth.Identity{Name: "alice", ID: "aa"}}
	srv.reclaimed.Store(true)
	_, err := srv.openSession(c, &pb.OpenSession{Device: slot.PB})
	var se *statusError
	if !errors.As(err, &se) || se.code != pb.ErrorCode_ERROR_PAUSED {
		t.Fatalf("open while the GPU is reclaimed: %v", err)
	}
}

// Uploads go on during a plain pause, but are held while the GPU is
// reclaimed, for GPU sessions only.
func TestUploadsAreHeldWhileTheGPUIsReclaimed(t *testing.T) {
	for _, c := range []struct {
		name           string
		gpu, reclaimed bool
		held           bool
	}{
		{"plain pause", true, false, false},
		{"reclaimed, GPU session", true, true, true},
		{"reclaimed, CPU session", false, true, false},
	} {
		srv, sess, conn, _ := snapFixture(t)
		if c.gpu {
			sess.Device = &DeviceSlot{Name: "cuda:0", GPU: &gpu.GPU{}}
		}
		srv.paused.Store(true)
		srv.reclaimed.Store(c.reclaimed)
		pipeWorker(t, sess, true)
		if err := sess.forward(conn, uploadChunk(5, true)); err != nil {
			t.Fatal(err)
		}
		if held := len(sess.held) == 1; held != c.held {
			t.Errorf("%s: held %v, want %v", c.name, held, c.held)
		}
	}
}

// A suspend marks the GPU reclaimed; resume clears it.
func TestSuspendAndResumeMarkTheGPU(t *testing.T) {
	srv, _, _, _ := snapFixture(t)
	srv.sessions = map[string]*Session{}
	srv.events = newBroadcaster()
	srv.suspendAll(srv.decidePause(), true, "test")
	if !srv.reclaimed.Load() {
		t.Fatal("not reclaimed after a suspend")
	}
	srv.Resume("test")
	if srv.reclaimed.Load() || srv.paused.Load() {
		t.Fatal("still reclaimed or paused after resume")
	}
}

// With auto-yield on, a GPU process that is not one of reflopd's workers
// means the Owner is using the GPU. A worker still starting (in no session
// yet) is reflopd's: opening sessions in a loop must not look like the
// Owner and keep other Guests paused.
func TestStartingWorkersAreNotTheOwner(t *testing.T) {
	srv := testServer(8)
	old := computePIDs
	computePIDs = func() ([]int, bool) { return []int{4242}, true }
	t.Cleanup(func() { computePIDs = old })
	if !srv.foreignGPUProcesses() {
		t.Fatal("an unknown GPU process is not counted as the Owner's")
	}
	srv.startingWorker(4242, true)
	if srv.foreignGPUProcesses() {
		t.Fatal("a starting worker counted as the Owner using the GPU")
	}
	srv.startingWorker(4242, false)
	if !srv.foreignGPUProcesses() {
		t.Fatal("a forgotten pid is still ours")
	}
}

// A GPU session whose worker was still starting when the Owner took the
// GPU back is refused when it would join the table, under the lock that
// suspendAll's snapshot takes: it is never left running unsuspended.
func TestSessionStartingDuringAReclaimIsRefused(t *testing.T) {
	srv := testServer(8)
	gpuSess := &Session{ID: [16]byte{1}, Identity: auth.Identity{ID: "a"}, Device: &DeviceSlot{Name: "cuda:0", GPU: &gpu.GPU{}}}
	cpuSess := &Session{ID: [16]byte{2}, Identity: auth.Identity{ID: "a"}, Device: &DeviceSlot{Name: "cpu"}}
	srv.reclaimed.Store(true)
	if err := srv.publishSession(gpuSess, nil); !errors.Is(err, errReclaimed) {
		t.Fatalf("GPU session published during a reclaim: %v", err)
	}
	if err := srv.publishSession(cpuSess, nil); err != nil {
		t.Fatalf("CPU session refused during a reclaim: %v", err)
	}
	srv.reclaimed.Store(false)
	if err := srv.publishSession(gpuSess, nil); err != nil {
		t.Fatalf("after resume: %v", err)
	}
}
