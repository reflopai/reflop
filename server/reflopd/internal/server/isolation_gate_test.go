// SPDX-License-Identifier: Apache-2.0

package server

import (
	"errors"
	"strings"
	"testing"
	"time"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
)

// A kernel missing either sandbox layer refuses Guest sessions unless the
// Owner accepted weak isolation (ADR-082); one working layer is not enough.
func TestSessionRefusedWithoutFullSandbox(t *testing.T) {
	defer func(f func() []string) { sandboxMissingLayers = f }(sandboxMissingLayers)
	for _, missing := range [][]string{{"Landlock"}, {"seccomp"}, {"Landlock", "seccomp"}} {
		sandboxMissingLayers = func() []string { return missing }
		s := testServer(8)
		slots := []*DeviceSlot{{PB: &pb.Device{Kind: pb.DeviceKind_DEVICE_CPU}, Name: "cpu"}}
		s.slots.Store(&slots)
		c := &clientConn{srv: s, identity: &auth.Identity{ID: "aa", Name: "guest"}}
		// Past the gate openSession would start a real worker; the timeout
		// turns that into a failure instead of a hang.
		done := make(chan error, 1)
		go func() { _, err := s.openSession(c, &pb.OpenSession{}); done <- err }()
		var err error
		select {
		case err = <-done:
		case <-time.After(10 * time.Second):
			t.Fatalf("missing %v: openSession went past the isolation gate", missing)
		}
		var se *statusError
		if !errors.As(err, &se) || se.code != pb.ErrorCode_ERROR_PERMISSION_DENIED {
			t.Fatalf("missing %v: got %v, want PERMISSION_DENIED", missing, err)
		}
		for _, m := range missing {
			if !strings.Contains(se.msg, m) {
				t.Errorf("refusal %q does not name %s", se.msg, m)
			}
		}
		if len(s.sessions) != 0 {
			t.Fatalf("missing %v: a session was created", missing)
		}

		s.config.Sandbox.AcceptWeakIsolation = true
		if m := s.missingIsolation(); m != nil {
			t.Fatalf("accept_weak_isolation set, still missing %v", m)
		}
	}
	sandboxMissingLayers = func() []string { return nil }
	if m := testServer(8).missingIsolation(); m != nil {
		t.Fatalf("full sandbox reported missing %v", m)
	}
}
