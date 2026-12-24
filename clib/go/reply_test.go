// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"math/big"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"golang.org/x/crypto/ssh"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/pkg/wire"
)

// scripted is a server that answers each request with the frames reply
// returns, and counts the frames it could send.
func scripted(t *testing.T, reply func(env *pb.Envelope, send func(*pb.Envelope) bool)) *conn {
	t.Helper()
	cli, srv := net.Pipe()
	t.Cleanup(func() { cli.Close(); srv.Close() })
	go serve(srv, reply)
	return &conn{rw: cli, r: wire.NewReader(cli, maxFrame+(1<<20)), w: wire.NewWriter(cli, maxFrame), chunk: 1 << 10}
}

func serve(rw net.Conn, reply func(env *pb.Envelope, send func(*pb.Envelope) bool)) {
	r, w := wire.NewReader(rw, maxFrame+(1<<20)), wire.NewWriter(rw, maxFrame)
	for {
		env := &pb.Envelope{}
		if r.Read(env) != nil {
			return
		}
		reply(env, func(out *pb.Envelope) bool {
			out.RequestId = env.RequestId
			return w.Write(out) == nil
		})
	}
}

func chunk(off, n int, meta *pb.TensorMeta, end bool) *pb.Envelope {
	return &pb.Envelope{End: end, Body: &pb.Envelope_FetchChunk{FetchChunk: &pb.FetchChunk{
		Offset: uint64(off), Data: make([]byte, n), Meta: meta}}}
}

func u8(n int64) *pb.TensorMeta {
	return &pb.TensorMeta{Dtype: pb.DType_DTYPE_UINT8, Shape: []int64{n}}
}

// Only a fetch is answered with fetch chunks. Any other request ends at its
// first frame, which must be of the kind the request has, so its answer
// never takes more memory than one frame.
func TestOtherRequestsTakeOneFrame(t *testing.T) {
	calls := map[string]func(c *conn) error{
		"register": func(c *conn) error { _, err := c.register(&pb.Graph{}); return err },
		"execute":  func(c *conn) error { _, err := c.execute(make([]byte, 32), nil, 1); return err },
		"free":     func(c *conn) error { return c.free(make([]byte, 16)) },
		"clear":    func(c *conn) error { return c.clearGuard() },
		"upload":   func(c *conn) error { _, err := c.upload(u8(4), make([]byte, 4)); return err },
	}
	for name, call := range calls {
		t.Run(name, func(t *testing.T) {
			c := scripted(t, func(_ *pb.Envelope, send func(*pb.Envelope) bool) {
				for send(chunk(0, 1<<20, nil, false)) {
				}
			})
			got := make(chan error, 1)
			go func() { got <- call(c) }()
			select {
			case err := <-got:
				if err == nil || !strings.Contains(err.Error(), "unexpected response") {
					t.Fatalf("got %v", err)
				}
			case <-time.After(10 * time.Second):
				t.Fatal("the call is still reading")
			}
		})
	}
}

// A graph with reflop.guard is answered twice: when its guards held, and
// with its result. The result is what the call returns.
func TestAGuardedExecuteWaitsForItsResult(t *testing.T) {
	fail := false
	c := scripted(t, func(_ *pb.Envelope, send func(*pb.Envelope) bool) {
		send(&pb.Envelope{Body: &pb.Envelope_GuardsPassed{GuardsPassed: &pb.GuardsPassed{}}})
		if fail {
			send(&pb.Envelope{End: true, Body: &pb.Envelope_Error{Error: &pb.Error{Message: "after the guard"}}})
			return
		}
		send(&pb.Envelope{End: true, Body: &pb.Envelope_ExecuteResult{ExecuteResult: &pb.ExecuteResult{}}})
	})
	if _, err := c.execute(make([]byte, 32), nil, 1); err != nil {
		t.Fatal(err)
	}
	fail = true
	if _, err := c.execute(make([]byte, 32), nil, 1); err == nil || !strings.Contains(err.Error(), "after the guard") {
		t.Fatalf("an error after the guards held: %v", err)
	}
}

// After a failed guard the server refuses work until ClearGuardFence. That
// answer leaves the session, and what it knows of its tensors, as it was
// (GH#395).
func TestClearGuardLiftsTheFence(t *testing.T) {
	fenced, guard := false, true
	refuse := func(send func(*pb.Envelope) bool, code pb.ErrorCode) {
		send(&pb.Envelope{End: true, Body: &pb.Envelope_Error{Error: &pb.Error{Code: code, Message: "a guard"}}})
	}
	c := scripted(t, func(env *pb.Envelope, send func(*pb.Envelope) bool) {
		switch env.Body.(type) {
		case *pb.Envelope_UploadTensor:
			if env.GetUploadTensor().Final {
				send(&pb.Envelope{End: true, Body: &pb.Envelope_Uploaded{Uploaded: &pb.Uploaded{}}})
			}
		case *pb.Envelope_ClearGuardFence:
			fenced = false
			send(&pb.Envelope{End: true, Body: &pb.Envelope_GuardFenceCleared{GuardFenceCleared: &pb.GuardFenceCleared{}}})
		case *pb.Envelope_Execute:
			switch {
			case fenced:
				refuse(send, pb.ErrorCode_ERROR_GUARD_FENCED)
			case guard:
				fenced, guard = true, false
				refuse(send, pb.ErrorCode_ERROR_GUARD_FAILED)
			default:
				send(&pb.Envelope{End: true, Body: &pb.Envelope_ExecuteResult{ExecuteResult: &pb.ExecuteResult{}}})
			}
		}
	})
	h, err := c.upload(u8(4), make([]byte, 4))
	if err != nil {
		t.Fatal(err)
	}
	run := func() error { _, err := c.execute(make([]byte, 32), [][]byte{h[:]}, 1); return err }
	for _, want := range []string{"ERROR_GUARD_FAILED", "ERROR_GUARD_FENCED"} {
		if err := run(); err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("got %v, want %s", err, want)
		}
	}
	for range 2 { // the second finds no fence
		if err := c.clearGuard(); err != nil {
			t.Fatal(err)
		}
	}
	if err := run(); err != nil {
		t.Fatalf("after clearGuard: %v", err)
	}
	if n, ok := c.size(h[:]); !ok || n != 4 {
		t.Fatalf("the tensor from before: size %d, known %v", n, ok)
	}
}

// A fetch returns the tensor the handle holds. A shorter one used to
// succeed and leave the rest of the caller's buffer as it was.
func TestFetchedTensorIsTheHandles(t *testing.T) {
	f32 := func(shape ...int64) *pb.TensorMeta {
		return &pb.TensorMeta{Dtype: pb.DType_DTYPE_FLOAT32, Shape: shape}
	}
	// open uploads a tensor to a server that then answers a fetch with answer.
	open := func(answer *pb.TensorMeta) (*conn, [16]byte) {
		c := scripted(t, func(env *pb.Envelope, send func(*pb.Envelope) bool) {
			switch env.Body.(type) {
			case *pb.Envelope_UploadTensor:
				if env.GetUploadTensor().Final {
					send(&pb.Envelope{End: true, Body: &pb.Envelope_Uploaded{Uploaded: &pb.Uploaded{}}})
				}
			case *pb.Envelope_Fetch:
				n, _ := tensorBytes(answer)
				send(chunk(0, int(n), answer, true))
			}
		})
		h, err := c.upload(f32(2, 3), make([]byte, 24))
		if err != nil {
			t.Fatal(err)
		}
		return c, h
	}
	for _, bad := range []*pb.TensorMeta{f32(2), f32(3, 2), f32(6), {Dtype: pb.DType_DTYPE_INT32, Shape: []int64{2, 3}}, u8(8)} {
		c, h := open(bad)
		if _, err := c.fetch(h[:]); err == nil || !strings.Contains(err.Error(), "for a handle of") {
			t.Errorf("%v: %v", bad, err)
		}
	}
	c, h := open(f32(2, 3))
	if b, err := c.fetch(h[:]); err != nil || len(b) != 24 {
		t.Fatalf("the handle's own tensor: %d bytes, %v", len(b), err)
	}
	// Nothing is known about a handle of another connection.
	c, _ = open(u8(8))
	if b, err := c.fetch(make([]byte, 16)); err != nil || len(b) != 8 {
		t.Fatalf("an unknown handle: %d bytes, %v", len(b), err)
	}
}

// A free from another thread waits its turn: the fetch before it still
// knows what the handle holds.
func TestAFreeDoesNotUncheckAFetch(t *testing.T) {
	fetching, answer := make(chan struct{}), make(chan struct{})
	c := scripted(t, func(env *pb.Envelope, send func(*pb.Envelope) bool) {
		switch env.Body.(type) {
		case *pb.Envelope_Fetch:
			close(fetching)
			<-answer
			send(chunk(0, 8, u8(8), true))
		case *pb.Envelope_Free:
			send(&pb.Envelope{End: true, Body: &pb.Envelope_Freed{Freed: &pb.Freed{}}})
		}
	})
	h := c.newHandle()
	c.setMeta(h, u8(16))
	fetched, freed := make(chan error, 1), make(chan error, 1)
	go func() { _, err := c.fetch(h[:]); fetched <- err }()
	<-fetching
	go func() { freed <- c.free(h[:]) }()
	time.Sleep(50 * time.Millisecond) // the free is waiting for the fetch
	close(answer)
	if err := <-fetched; err == nil || !strings.Contains(err.Error(), "for a handle of") {
		t.Errorf("the fetch: %v", err)
	}
	// The refused answer ended the session.
	if err := <-freed; err == nil || !strings.Contains(err.Error(), "connection lost") {
		t.Errorf("the free: %v", err)
	}
}

func TestARefusedFreeKeepsTheHandle(t *testing.T) {
	c := scripted(t, func(env *pb.Envelope, send func(*pb.Envelope) bool) {
		send(&pb.Envelope{End: true, Body: &pb.Envelope_Error{Error: &pb.Error{Code: pb.ErrorCode_ERROR_BUSY, Message: "later"}}})
	})
	h := c.newHandle()
	c.setMeta(h, u8(16))
	if err := c.free(h[:]); err == nil {
		t.Fatal("the free succeeded")
	}
	if c.meta(h[:]) == nil {
		t.Fatal("a handle the server still has was forgotten")
	}
}

// Only an execute may be answered with the guards' frame first, and once.
func TestOnlyAnExecuteSkipsTheGuardsFrame(t *testing.T) {
	passed := func() *pb.Envelope {
		return &pb.Envelope{Body: &pb.Envelope_GuardsPassed{GuardsPassed: &pb.GuardsPassed{}}}
	}
	for name, call := range map[string]func(c *conn) error{
		"fetch":    func(c *conn) error { _, err := c.fetch(make([]byte, 16)); return err },
		"upload":   func(c *conn) error { _, err := c.upload(u8(4), make([]byte, 4)); return err },
		"register": func(c *conn) error { _, err := c.register(&pb.Graph{}); return err },
		"free":     func(c *conn) error { return c.free(make([]byte, 16)) },
		"execute":  func(c *conn) error { _, err := c.execute(make([]byte, 32), nil, 1); return err },
	} {
		c := scripted(t, func(_ *pb.Envelope, send func(*pb.Envelope) bool) {
			for send(passed()) && name == "execute" {
			} // the others get one, and nothing after it
		})
		got := make(chan error, 1)
		go func() { got <- call(c) }()
		select {
		case err := <-got:
			if err == nil {
				t.Errorf("%s succeeded", name)
			}
		case <-time.After(5 * time.Second):
			t.Fatalf("%s still waits", name)
		}
	}
}

// Once an answer is refused, the rest of it may still be coming: the session
// ends, and the next call says so instead of waiting for a server that is
// not reading. That holds for a size it knows, too.
func TestARefusedAnswerEndsTheSession(t *testing.T) {
	c := scripted(t, func(_ *pb.Envelope, send func(*pb.Envelope) bool) {
		meta := &pb.TensorMeta{Dtype: pb.DType_DTYPE_UINT8, Shape: []int64{2, 4 << 20}}
		for off := 0; send(chunk(off, 1<<20, meta, false)); off, meta = off+1<<20, nil {
		}
	})
	h := c.newHandle()
	c.setMeta(h, u8(8<<20))
	if _, known := c.size(h[:]); !known {
		t.Fatal("the size is not known")
	}
	if _, err := c.fetch(h[:]); err == nil || !strings.Contains(err.Error(), "for a handle of") {
		t.Fatalf("fetch: %v", err)
	}
	got := make(chan error, 1)
	go func() { _, err := c.upload(u8(8<<20), make([]byte, 8<<20)); got <- err }()
	select {
	case err := <-got:
		if err == nil || !strings.Contains(err.Error(), "connection lost: the server sent a tensor") {
			t.Fatalf("the next call: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the next call waits for the server")
	}
	if _, known := c.size(h[:]); known {
		t.Fatal("an ended session still answers a size query")
	}
}

// All bytes are there, but the answer does not end.
func TestAFetchEndsWithItsTensor(t *testing.T) {
	c := scripted(t, func(_ *pb.Envelope, send func(*pb.Envelope) bool) {
		if send(chunk(0, 8, u8(8), false)) {
			for send(chunk(8, 0, nil, false)) {
			}
		}
	})
	got := make(chan error, 1)
	go func() { _, err := c.fetch(make([]byte, 16)); got <- err }()
	select {
	case err := <-got:
		if err == nil || !strings.Contains(err.Error(), "goes on") {
			t.Fatalf("got %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the fetch still waits")
	}
}

func TestFetchChunksCarryData(t *testing.T) {
	for name, tc := range map[string]struct {
		sizes []int
		total int64
		ok    bool
	}{
		"empty chunks":   {[]int{0, 0, 0}, 8192, false},
		"small chunk":    {[]int{4095, 4097}, 8192, false},
		"smallest chunk": {[]int{4096, 4096}, 8192, true},
		"short last":     {[]int{4096, 1}, 4097, true},
		"empty tensor":   {[]int{0}, 0, true},
	} {
		c := scripted(t, func(_ *pb.Envelope, send func(*pb.Envelope) bool) {
			off := 0
			for i, n := range tc.sizes {
				var m *pb.TensorMeta
				if i == 0 {
					m = u8(tc.total)
				}
				if !send(chunk(off, n, m, i == len(tc.sizes)-1)) {
					return
				}
				off += n
			}
		})
		b, err := c.fetch(make([]byte, 16))
		if (err == nil) != tc.ok || (tc.ok && int64(len(b)) != tc.total) {
			t.Errorf("%s: %d bytes, %v", name, len(b), err)
		}
		c.rw.Close()
	}
}

// pairedWith writes a configuration paired with a TLS server that answers
// as reply does, and returns its directory.
func pairedWith(t *testing.T, reply func(env *pb.Envelope, fp []byte, send func(*pb.Envelope) bool)) string {
	dir, _ := pairedServer(t, reply)
	return dir
}

// pairedServer is pairedWith, and a function that waits until the server has
// read a connection to its end: then reply has seen every frame it carried.
func pairedServer(t *testing.T, reply func(env *pb.Envelope, fp []byte, send func(*pb.Envelope) bool)) (string, func() int64) {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	tmpl := &x509.Certificate{SerialNumber: big.NewInt(1), NotAfter: time.Now().Add(time.Hour)}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, pub, priv)
	if err != nil {
		t.Fatal(err)
	}
	cert, err := x509.ParseCertificate(der)
	if err != nil {
		t.Fatal(err)
	}
	fp := sha256.Sum256(cert.RawSubjectPublicKeyInfo)
	l, err := tls.Listen("tcp", "127.0.0.1:0", &tls.Config{MinVersion: tls.VersionTLS13, NextProtos: []string{"reflop/1"},
		Certificates: []tls.Certificate{{Certificate: [][]byte{der}, PrivateKey: priv}}})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { l.Close() })
	served := make(chan struct{}, 16)
	var got atomic.Int64
	go func() {
		for {
			c, err := l.Accept()
			if err != nil {
				return
			}
			go func() {
				defer c.Close()
				serve(counted{c, &got}, func(env *pb.Envelope, send func(*pb.Envelope) bool) { reply(env, fp[:], send) })
				served <- struct{}{}
			}()
		}
	}()

	dir := t.TempDir()
	e := &serverEntry{dir: dir, Name: "lab", Transport: "tls", Addresses: []string{l.Addr().String()},
		Fingerprint: hex.EncodeToString(fp[:])}
	data, err := json.Marshal(map[string]any{"default": "lab", "servers": map[string]*serverEntry{"lab": e}})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "servers.json"), data, 0o600); err != nil {
		t.Fatal(err)
	}
	block, err := ssh.MarshalPrivateKey(priv, "test")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(e.keyPath(), pem.EncodeToMemory(block), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("REFLOP_CLIENT_HOME", dir)
	t.Setenv("REFLOP_SERVER", "")
	return dir, func() int64 {
		t.Helper()
		select {
		case <-served:
		case <-time.After(20 * time.Second):
			t.Fatal("the client did not close its connection")
		}
		return got.Load()
	}
}

// counted adds up the bytes read from a connection, whole frames or not.
type counted struct {
	net.Conn
	n *atomic.Int64
}

func (c counted) Read(p []byte) (int, error) {
	n, err := c.Conn.Read(p)
	c.n.Add(int64(n))
	return n, err
}

// handshake answers a client that connects, with the given devices.
func handshake(devices []*pb.DeviceInfo) func(env *pb.Envelope, fp []byte, send func(*pb.Envelope) bool) {
	return func(env *pb.Envelope, fp []byte, send func(*pb.Envelope) bool) {
		out := &pb.Envelope{End: true}
		switch env.Body.(type) {
		case *pb.Envelope_Hello:
			out.Body = &pb.Envelope_HelloResponse{HelloResponse: &pb.HelloResponse{ServerKeyFingerprint: fp, ServerNonce: make([]byte, 32)}}
		case *pb.Envelope_Authenticate:
			out.Body = &pb.Envelope_AuthResult{AuthResult: &pb.AuthResult{Capabilities: &pb.ServerCapabilities{Devices: devices}}}
		case *pb.Envelope_OpenSession:
			out.Body = &pb.Envelope_SessionOpened{SessionOpened: &pb.SessionOpened{}}
		case *pb.Envelope_CloseSession:
			out.Body = &pb.Envelope_SessionClosed{SessionClosed: &pb.SessionClosed{}}
		}
		send(out)
	}
}

// A server whose key is not the pinned one gets nothing after the TLS
// handshake: not the Hello, and no signature.
func TestAServerWithAnotherKeyIsSentNothing(t *testing.T) {
	var frames atomic.Int32
	dir, wait := pairedServer(t, func(*pb.Envelope, []byte, func(*pb.Envelope) bool) { frames.Add(1) })
	path := filepath.Join(dir, "servers.json")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var cfg struct {
		Default string                  `json:"default"`
		Servers map[string]*serverEntry `json:"servers"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatal(err)
	}
	cfg.Servers["lab"].Fingerprint = strings.Repeat("07", 32)
	if data, err = json.Marshal(cfg); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := connect("", "auto"); err == nil || !strings.Contains(err.Error(), "a different key than the one pinned") {
		t.Fatalf("connected to a server with another key: %v", err)
	}
	if n := wait(); n != 0 || frames.Load() != 0 {
		t.Fatalf("the server received %d bytes, %d frames", n, frames.Load())
	}
}

// A server that passes the pin on TLS but names another key in the protocol
// is not authenticated to.
func TestAServerThatNamesAnotherKeyIsNotAuthenticatedTo(t *testing.T) {
	var after atomic.Int32
	var hello atomic.Int64
	_, wait := pairedServer(t, func(env *pb.Envelope, _ []byte, send func(*pb.Envelope) bool) {
		if env.GetHello() == nil {
			after.Add(1)
			return
		}
		var b bytes.Buffer
		if err := wire.NewWriter(&b, maxFrame).Write(env); err != nil {
			t.Error(err)
		}
		hello.Store(int64(b.Len()))
		send(&pb.Envelope{End: true, Body: &pb.Envelope_HelloResponse{HelloResponse: &pb.HelloResponse{
			ServerKeyFingerprint: make([]byte, 32), ServerNonce: make([]byte, 32)}}})
	})
	if _, err := connect("", "auto"); err == nil || !strings.Contains(err.Error(), "server key mismatch") {
		t.Fatalf("connected: %v", err)
	}
	if n := wait(); after.Load() != 0 || n != hello.Load() {
		t.Fatalf("the client sent %d bytes and %d frames after a Hello of %d", n, after.Load(), hello.Load())
	}
}

// A device entry without a device used to end the host program.
func TestDeviceEntriesMayLackADevice(t *testing.T) {
	cpu := &pb.DeviceInfo{Device: &pb.Device{Kind: pb.DeviceKind_DEVICE_CPU}}
	pairedWith(t, handshake([]*pb.DeviceInfo{{}, cpu, {}}))
	c, err := connect("", "auto")
	if err != nil {
		t.Fatal(err)
	}
	if c.device.GetKind() != pb.DeviceKind_DEVICE_CPU {
		t.Fatalf("device %v", c.device)
	}
	c.closeSession()

	pairedWith(t, handshake([]*pb.DeviceInfo{{}}))
	if _, err := connect("", "auto"); err == nil || !strings.Contains(err.Error(), "has no auto device") {
		t.Fatalf("no device at all: %v", err)
	}
}

// Go ends the program for a panic that leaves an exported function.
func TestPanicsBecomeErrors(t *testing.T) {
	rc := ok()
	func() {
		defer guard(&rc)
		panic("a\x1b[2Jb\nc")
	}()
	if rc != errGeneric {
		t.Fatalf("rc = %d", rc)
	}

	c := scripted(t, func(*pb.Envelope, func(*pb.Envelope) bool) {})
	func() {
		defer func() { recover() }()
		c.exchange(time.Minute, func(uint64) error { panic("x") })
	}()
	// The session is over, and its lock is free.
	got := make(chan error, 1)
	go func() { got <- c.free(make([]byte, 16)) }()
	select {
	case err := <-got:
		if err == nil || !strings.Contains(err.Error(), "earlier call failed") {
			t.Fatalf("got %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("the session is locked")
	}
}

// Without HOME the configuration was looked up under the current directory.
func TestConfigDirIsNeverTheCurrentOne(t *testing.T) {
	for _, k := range []string{"REFLOP_CLIENT_HOME", "XDG_CONFIG_HOME", "HOME"} {
		t.Setenv(k, "")
	}
	if dir, err := configDir(); err == nil && !filepath.IsAbs(dir) {
		t.Fatalf("configDir() = %q", dir)
	}
	t.Setenv("HOME", "somewhere")
	if dir, err := configDir(); err == nil {
		t.Fatalf("a relative HOME gave %q", dir)
	}
	t.Setenv("HOME", "/home/x")
	if dir, err := configDir(); err != nil || dir != "/home/x/.config/reflop" {
		t.Fatalf("configDir() = %q, %v", dir, err)
	}
	t.Setenv("REFLOP_CLIENT_HOME", "rel") // the user's own choice
	if dir, err := configDir(); err != nil || dir != "rel" {
		t.Fatalf("configDir() = %q, %v", dir, err)
	}
}
