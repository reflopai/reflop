// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"golang.org/x/crypto/ssh"
	"google.golang.org/protobuf/proto"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/pkg/wire"
)

// Threads sharing a session used to race on the request id and the one
// reader: replies went to the wrong caller or were skipped, and a caller
// waited forever. Each goroutine registers its own graph and checks it gets
// its own hash back.
func TestOneSessionFromManyThreads(t *testing.T) {
	c, _ := fakeServer(t)
	var wg sync.WaitGroup
	errs := make(chan error, 64)
	for w := range 8 {
		wg.Go(func() {
			for i := range 25 {
				n := int64(1 + w*100 + i)
				h, err := c.upload(&pb.TensorMeta{Dtype: pb.DType_DTYPE_UINT8, Shape: []int64{n}}, make([]byte, n))
				if err != nil {
					errs <- err
					return
				}
				if got, ok := c.size(h[:]); !ok || got != uint64(n) {
					errs <- fmt.Errorf("size %d, want %d", got, n)
					return
				}
				g := &pb.Graph{Inputs: []*pb.GraphInput{{Meta: &pb.TensorMeta{Shape: []int64{n}}}}}
				want, _ := proto.Marshal(g)
				sum := sha256.Sum256(want)
				got, err := c.register(g)
				if err != nil || !bytes.Equal(got, sum[:]) {
					errs <- fmt.Errorf("register got another caller's reply (%v)", err)
					return
				}
				if _, err := c.execute(got, [][]byte{h[:]}, 1); err != nil {
					errs <- err
					return
				}
				if err := c.free(h[:]); err != nil {
					errs <- err
					return
				}
			}
		})
	}
	done := make(chan struct{})
	go func() { wg.Wait(); close(done) }()
	select {
	case <-done:
	case <-time.After(60 * time.Second):
		t.Fatal("a caller is still waiting for its reply")
	}
	close(errs)
	for err := range errs {
		t.Error(err)
	}
}

// silentServer reads requests and never answers.
func silentServer(t *testing.T) *conn {
	t.Helper()
	cli, srv := net.Pipe()
	t.Cleanup(func() { cli.Close(); srv.Close() })
	go func() {
		r := wire.NewReader(srv, maxFrame+(1<<20))
		for r.Read(&pb.Envelope{}) == nil {
		}
	}()
	return &conn{rw: cli, r: wire.NewReader(cli, maxFrame+(1<<20)), w: wire.NewWriter(cli, maxFrame), chunk: 1 << 10}
}

// A server that stops answering used to block every call, reflop_close
// included, forever. Control requests now give up after their timeout, and
// the connection is unusable afterwards.
func TestControlRequestsTimeOut(t *testing.T) {
	old := controlTimeout
	controlTimeout = 200 * time.Millisecond
	t.Cleanup(func() { controlTimeout = old })

	c := silentServer(t)
	start := time.Now()
	err := c.free(make([]byte, 16))
	if err == nil || !strings.Contains(err.Error(), "did not answer within") {
		t.Fatalf("free: %v", err)
	}
	if time.Since(start) > 10*time.Second {
		t.Fatalf("free took %s", time.Since(start))
	}
	if _, err := c.fetch(make([]byte, 16)); err == nil || !strings.Contains(err.Error(), "did not answer within") {
		t.Fatalf("a call after the timeout: %v", err)
	}

	c = silentServer(t)
	start = time.Now()
	c.closeSession()
	if time.Since(start) > 10*time.Second {
		t.Fatalf("close took %s", time.Since(start))
	}
	if _, err := c.fetch(make([]byte, 16)); !errors.Is(err, errClosed) {
		t.Fatalf("a call after close: %v", err)
	}

	// A fetch has no time limit, but reflop_close from another thread
	// still ends it.
	c = silentServer(t)
	fetched := make(chan error, 1)
	go func() { _, err := c.fetch(make([]byte, 16)); fetched <- err }()
	time.Sleep(50 * time.Millisecond)
	start = time.Now()
	c.closeSession()
	if time.Since(start) > 10*time.Second {
		t.Fatalf("close behind a hung fetch took %s", time.Since(start))
	}
	select {
	case err := <-fetched:
		if !errors.Is(err, errClosed) {
			t.Fatalf("the hung fetch: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("the hung fetch did not end")
	}
}

func fakeSSH(t *testing.T, script string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "ssh")
	if err := os.WriteFile(p, []byte("#!/bin/sh\n"+script+"\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	return p
}

// libreflop never reaped ssh, leaving a zombie and a pipe per connection.
func TestSSHIsReaped(t *testing.T) {
	p, err := startSSH(fakeSSH(t, "exec sleep 60"), nil)
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	p.Close()
	if p.cmd.ProcessState == nil {
		t.Fatal("ssh was not reaped")
	}
	if time.Since(start) > 10*time.Second {
		t.Fatalf("close took %s", time.Since(start))
	}
	p.Close() // a second close is harmless
}

// ssh's stderr was discarded, so "Permission denied (publickey)" showed up
// as "connection lost: EOF". It is now part of the error, sanitized.
func TestSSHFailureSaysWhy(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("REFLOP_CLIENT_HOME", dir)
	t.Setenv("REFLOP_SERVER", "")
	t.Setenv("REFLOP_SSH_COMMAND", fakeSSH(t, `[ "$1" = -G ] && exit 0; printf 'me@gpu.example: Permission\007 denied (publickey).\r\n' >&2; exit 255`))
	e := &serverEntry{dir: dir, Name: "lab", Transport: "ssh", Addresses: []string{"me@gpu.example"}, Fingerprint: strings.Repeat("ab", 32)}
	data, err := json.Marshal(map[string]any{"default": "lab", "servers": map[string]*serverEntry{"lab": e}})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "servers.json"), data, 0o600); err != nil {
		t.Fatal(err)
	}
	_, priv, _ := ed25519.GenerateKey(rand.Reader)
	block, err := ssh.MarshalPrivateKey(priv, "test")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(e.keyPath(), pem.EncodeToMemory(block), 0o600); err != nil {
		t.Fatal(err)
	}
	_, err = connect("lab", "auto")
	if err == nil {
		t.Fatal("connect succeeded")
	}
	msg := err.Error()
	for _, want := range []string{"ssh to me@gpu.example closed before the reflop handshake",
		"(ssh: me@gpu.example: Permission denied (publickey).)", "reflop unpair lab"} {
		if !strings.Contains(msg, want) {
			t.Errorf("%q lacks %q", msg, want)
		}
	}
	if strings.ContainsAny(msg, "\r\a") {
		t.Errorf("control characters from ssh reached the error: %q", msg)
	}
}

// Server text reaching a libreflop caller drops the Unicode bidirectional
// controls, as the Python client does (sweep H-13).
func TestSanitizeDropsBidiControls(t *testing.T) {
	in := "a\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069b\x1b\u009b c\td\ne"
	if got := sanitize(in); got != "ab c\td e" {
		t.Fatalf("sanitize = %q", got)
	}
}
