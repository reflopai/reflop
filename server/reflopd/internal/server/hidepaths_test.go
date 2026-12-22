// SPDX-License-Identifier: Apache-2.0

package server

import (
	"crypto/ed25519"
	"crypto/rand"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/server/reflopd/internal/paths"
)

// Errors for a Guest name none of the Owner's directories (ADR-196).
func TestErrorsNameNoOwnerDirectory(t *testing.T) {
	t.Setenv("HOME", "/home/owner")
	srv, _, c, out := snapFixture(t)
	root := filepath.Dir(srv.layout.State)
	for _, tc := range [][2]string{
		{"open " + srv.layout.State + "/snapshots/x: no space left on device", "open <state>/snapshots/x: no space left on device"},
		{"exec " + srv.layout.Runtime + "/cu130/bin/python: permission denied", "exec <runtime>/cu130/bin/python: permission denied"},
		{"open /home/owner/data/x: denied", "open ~/data/x: denied"},
		{"/home/owner: denied, /home/owner2/x, /home/owner", "~: denied, /home/owner2/x, ~"},
		{"V4: aten.mm/1 of 2x3 and 4x5", "V4: aten.mm/1 of 2x3 and 4x5"},
	} {
		out.Reset()
		c.sendErr(1, pb.ErrorCode_ERROR_INTERNAL, tc[0])
		if got := lastError(t, out).Message; got != tc[1] || strings.Contains(got, root) {
			t.Errorf("%q, want %q", got, tc[1])
		}
	}
	// A layout without directories, as in a test server, changes nothing.
	t.Setenv("HOME", "/")
	if got := (&Server{}).hidePaths("a/b /c"); got != "a/b /c" {
		t.Errorf("%q", got)
	}
}

// A stranger that sends a well-formed Pair while identities.json cannot be
// read learns no more than that; the log and the audit record say why.
func TestPairWithABrokenStoreSaysLittle(t *testing.T) {
	s, logs, auditDir := unpairServer(t)
	file := filepath.Join(filepath.Dir(auditDir), "identities.json")
	if err := os.WriteFile(file, []byte("{broken"), 0o600); err != nil {
		t.Fatal(err)
	}
	w, r, _, done := dialPipe(t, s)
	pub, _, _ := ed25519.GenerateKey(rand.Reader)
	if err := w.Write(&pb.Envelope{RequestId: 2, Body: &pb.Envelope_Pair{Pair: &pb.Pair{
		InviteId: make([]byte, 16), PublicKey: pub, Mac: make([]byte, 32), Signature: make([]byte, ed25519.SignatureSize)}}}); err != nil {
		t.Fatal(err)
	}
	env := &pb.Envelope{}
	if err := r.Read(env); err != nil {
		t.Fatal(err)
	}
	const want = "this server cannot pair now; the Owner finds the reason in reflopd's log"
	if e := env.GetError(); e.GetCode() != pb.ErrorCode_ERROR_INVITE || e.GetMessage() != want {
		t.Fatalf("the peer was told %v", env)
	}
	<-done
	if !strings.Contains(logs.String(), file) {
		t.Fatalf("the log lacks the file:\n%s", logs.String())
	}
}

// Without a daemon the Guest reads the bridge's error through ssh.
func TestBridgeErrorsNameNoDirectory(t *testing.T) {
	dir := t.TempDir()
	err := bridgeStdio(paths.Layout{Run: dir}, strings.Repeat("a", 32), strings.NewReader(""), io.Discard)
	if err == nil || strings.Contains(err.Error(), dir) || !strings.Contains(err.Error(), "reflopd is not running") {
		t.Fatalf("got %v", err)
	}
	if errors.Unwrap(err) != nil {
		t.Fatalf("the error wraps %v", errors.Unwrap(err))
	}
}
