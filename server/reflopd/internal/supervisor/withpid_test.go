// SPDX-License-Identifier: Apache-2.0

package supervisor

import (
	"errors"
	"os"
	"os/exec"
	"testing"
	"time"
)

// WithPID gives a helper the pid only while the worker cannot be reaped:
// an exited worker's pid could belong to another process by now.
func TestWithPIDRefusesAnExitedWorker(t *testing.T) {
	w := &Worker{cmd: &exec.Cmd{Process: &os.Process{Pid: 4242}}}
	got := 0
	if err := w.WithPID(func(pid int) error { got = pid; return nil }); err != nil || got != 4242 {
		t.Fatalf("live worker: pid %d, err %v", got, err)
	}
	w.exited = true
	if err := w.WithPID(func(int) error { t.Fatal("called for an exited worker"); return nil }); !errors.Is(err, ErrExited) {
		t.Fatalf("exited worker: %v", err)
	}
}

// The reaper waits for a WithPID call in progress before it marks the
// worker exited (and then reaps it).
func TestReaperWaitsForWithPID(t *testing.T) {
	w := &Worker{cmd: &exec.Cmd{Process: &os.Process{Pid: 4242}}}
	inside, release := make(chan struct{}), make(chan struct{})
	go w.WithPID(func(int) error { close(inside); <-release; return nil })
	<-inside
	marked := make(chan struct{})
	go func() {
		w.pidMu.Lock()
		w.mu.Lock()
		w.exited = true
		w.mu.Unlock()
		w.pidMu.Unlock()
		close(marked)
	}()
	select {
	case <-marked:
		t.Fatal("marked exited while a helper held the pid")
	case <-time.After(100 * time.Millisecond):
	}
	close(release)
	<-marked
}

// A worker its GPU watchdog ended exits with ExitGPUTimeout, and its exit
// reason says so: the session ends with that reason even when reflopd sees
// the exit before the worker's fatal frame.
func TestGPUTimeoutExitStatusNamesTheReason(t *testing.T) {
	cmd := exec.Command("sh", "-c", "exit 7")
	err := cmd.Run()
	w := &Worker{cmd: cmd, exitErr: err}
	if got := w.ExitReason(); got != GPUTimeoutReason {
		t.Fatalf("exit reason %q", got)
	}
}
