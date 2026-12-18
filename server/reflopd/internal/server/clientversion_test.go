// SPDX-License-Identifier: Apache-2.0

package server

import (
	"net"
	"path/filepath"
	"strings"
	"testing"
	"time"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/pkg/wire"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
)

func TestClientUpdateMessage(t *testing.T) {
	for _, tc := range []struct {
		kind, version string
		refused       bool
	}{
		{"python", "0.8.2", true},
		{"python", "0.8.5", true},
		{"python", "0.8.5.post1", true},
		{"python", "0.7.9", true},
		{"python", "0.8.6", false},
		{"python", "0.8.6rc1", false}, // a pre-release counts as its release
		{"python", "0.9.0", false},
		{"python", "0.9.0.dev3+g1234abc", false},
		{"python", "1.0.0", false},
		{"python", "0.10.0", false}, // numeric, not string, comparison
		{"c", "0.8.2", true},
		{"c", "0.9.0", false},
		{"python", "", false},        // no version: served as before
		{"python", "unknown", false}, // does not parse
		{"rust", "0.1.0", false},     // not one of reflop's clients
		{"", "0.8.2", false},         // no kind
		{"python", "99999999.0.0", false},
	} {
		msg := clientUpdateMessage(tc.kind, tc.version)
		if (msg != "") != tc.refused {
			t.Errorf("%s %q: refused=%v, want %v (%q)", tc.kind, tc.version, msg != "", tc.refused, msg)
		}
	}
	if got := clientUpdateMessage("python", "0.8.2"); !strings.Contains(got, "(0.8.2)") ||
		!strings.Contains(got, MinClientVersion+" or newer") || !strings.Contains(got, "pip install -U reflop") {
		t.Errorf("python message: %q", got)
	}
	if got := clientUpdateMessage("c", "0.8.2"); !strings.Contains(got, "libreflop (0.8.2)") ||
		!strings.Contains(got, "Update libreflop to "+MinClientVersion) {
		t.Errorf("c message: %q", got)
	}
	// The message echoes only the parsed release, never the rest of what the client sent.
	if got := clientUpdateMessage("python", "0.8.2\x1b[31mred"); strings.Contains(got, "\x1b") || !strings.Contains(got, "(0.8.2)") {
		t.Errorf("message carries the raw version: %q", got)
	}
}

// GH#356: a client older than MinClientVersion is told to update in the
// reply to Hello, before it reaches a message it cannot decode; a current one
// gets its HelloResponse.
func TestHelloRefusesAnOldClientWithAnUpdateMessage(t *testing.T) {
	dir := t.TempDir()
	s := testServer(8)
	var err error
	if s.key, err = auth.LoadOrCreateServerKey(filepath.Join(dir, "server.key"), filepath.Join(dir, "server.crt")); err != nil {
		t.Fatal(err)
	}
	hello := func(kind, version string) *pb.Envelope {
		client, srvSide := net.Pipe()
		defer client.Close()
		done := make(chan struct{})
		go func() {
			s.handleConn(srvSide, "tls", "10.0.0.1:1", "", nil)
			close(done)
		}()
		client.SetDeadline(time.Now().Add(5 * time.Second))
		w, r := wire.NewWriter(client, 1<<16), wire.NewReader(client, 1<<16)
		if err := w.Write(&pb.Envelope{RequestId: 1, Body: &pb.Envelope_Hello{Hello: &pb.Hello{
			ProtocolVersions: []uint32{ProtocolVersion}, OpsetVersions: []uint32{1},
			ClientKind: kind, ClientVersion: version}}}); err != nil {
			t.Fatal(err)
		}
		var env pb.Envelope
		if err := r.Read(&env); err != nil {
			t.Fatal(err)
		}
		client.Close()
		<-done
		return &env
	}

	env := hello("python", "0.8.2")
	e := env.GetError()
	if e == nil || e.Code != pb.ErrorCode_ERROR_UNSUPPORTED_VERSION || !strings.Contains(e.Message, "pip install -U reflop") {
		t.Fatalf("an 0.8.2 client got %v, want ERROR_UNSUPPORTED_VERSION with an update message", env)
	}
	if env := hello("c", "0.8.5"); env.GetError().GetCode() != pb.ErrorCode_ERROR_UNSUPPORTED_VERSION {
		t.Fatalf("an 0.8.5 libreflop got %v", env)
	}
	for _, v := range []string{MinClientVersion, "0.9.0", ""} {
		if env := hello("python", v); env.GetHelloResponse() == nil {
			t.Fatalf("client %q got %v, want a HelloResponse", v, env)
		}
	}
}
