// SPDX-License-Identifier: Apache-2.0

package server

import (
	"bufio"
	"encoding/json"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/reflopai/reflop/server/reflopd/internal/paths"
)

// fakeDaemon answers every control request with OK, as a process that took
// over the run directory would.
func fakeDaemon(t *testing.T, l paths.Layout) {
	t.Helper()
	for _, name := range []string{"control.sock", "bridge.sock"} {
		ln, err := net.Listen("unix", filepath.Join(l.Run, name))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { ln.Close() })
		go func() {
			for {
				c, err := ln.Accept()
				if err != nil {
					return
				}
				go func() {
					defer c.Close()
					bufio.NewReader(c).ReadString('\n')
					json.NewEncoder(c).Encode(ControlResponse{OK: true})
				}()
			}
		}()
	}
}

// The Owner's reflopd commands and SSH pipe mode check who runs the process
// behind the socket, and refuse one that runs as another user.
func TestClientsRefuseADaemonOfAnotherUser(t *testing.T) {
	dir, err := os.MkdirTemp("", "rf-peer-") // short: Unix socket paths are limited
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(dir) })
	l := paths.Layout{Run: dir}
	fakeDaemon(t, l)

	if _, err := ControlClient(l, ControlRequest{Cmd: "status"}, 2*time.Second); err != nil {
		t.Fatalf("own daemon refused: %v", err)
	}

	orig := daemonPeerUID
	t.Cleanup(func() { daemonPeerUID = orig })
	daemonPeerUID = func(*net.UnixConn) (int, bool) { return os.Geteuid() + 1, true }

	_, err = ControlClient(l, ControlRequest{Cmd: "status"}, 2*time.Second)
	if err == nil || !strings.Contains(err.Error(), "refusing") {
		t.Fatalf("ControlClient talked to another user's daemon (err %v)", err)
	}
	var out strings.Builder
	err = bridgeStdio(l, strings.Repeat("a", 32), strings.NewReader(""), &out)
	if err == nil || !strings.Contains(err.Error(), "refusing") {
		t.Fatalf("bridgeStdio talked to another user's daemon (err %v)", err)
	}
}
