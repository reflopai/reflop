// SPDX-License-Identifier: Apache-2.0

package server

import (
	"bytes"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/binary"
	"net"
	"runtime"
	"strings"
	"testing"
	"time"

	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/reflect/protoreflect"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/pkg/wire"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
)

// repeatedEmpty encodes n empty occurrences of field num.
func repeatedEmpty(num protowire.Number, n int) []byte {
	b := make([]byte, 0, 2*n)
	for i := 0; i < n; i++ {
		b = protowire.AppendTag(b, num, protowire.BytesType)
		b = protowire.AppendVarint(b, 0)
	}
	return b
}

func wrap(num protowire.Number, inner []byte) []byte {
	b := protowire.AppendTag(nil, num, protowire.BytesType)
	return protowire.AppendBytes(b, inner)
}

// envFrame is an Envelope{request_id: rid, <num>: body} as a client sends it.
func envFrame(rid uint64, num protowire.Number, body []byte) []byte {
	b := protowire.AppendTag(nil, 1, protowire.VarintType)
	b = protowire.AppendVarint(b, rid)
	return append(b, wrap(num, body)...)
}

// emptyNodesGraph is a RegisterGraph body of n empty nodes: two bytes each
// on the wire, a Node struct each once decoded.
func emptyNodesGraph(n int) []byte { return wrap(1, repeatedEmpty(4, n)) }

// authedPipe opens an authenticated connection to s.
func authedPipe(t *testing.T, s *Server) (*wire.Writer, *wire.Reader, net.Conn, chan struct{}) {
	t.Helper()
	pub, priv, _ := ed25519.GenerateKey(rand.Reader)
	if _, err := s.ids.AddKey("alice", pub, "tls", ""); err != nil {
		t.Fatal(err)
	}
	client, srvSide := net.Pipe()
	done := make(chan struct{})
	t.Cleanup(func() {
		client.Close()
		select {
		case <-done:
		case <-time.After(5 * time.Second):
			t.Error("the connection did not end after its client closed")
		}
	})
	go func() {
		s.handleConn(srvSide, "tls", "10.0.0.2:1", "", nil)
		close(done)
	}()
	client.SetDeadline(time.Now().Add(20 * time.Second))
	w, r := wire.NewWriter(client, 64<<20), wire.NewReader(client, 64<<20)
	if err := w.Write(&pb.Envelope{RequestId: 1, Body: &pb.Envelope_Hello{Hello: &pb.Hello{
		ProtocolVersions: []uint32{ProtocolVersion}, OpsetVersions: []uint32{1}}}}); err != nil {
		t.Fatal(err)
	}
	var env pb.Envelope
	if err := r.Read(&env); err != nil || env.GetHelloResponse() == nil {
		t.Fatalf("hello: %v %v", err, &env)
	}
	nonce := env.GetHelloResponse().ServerNonce
	fp := s.key.Fingerprint[:]
	if err := w.Write(&pb.Envelope{RequestId: 2, Body: &pb.Envelope_Authenticate{Authenticate: &pb.Authenticate{
		PublicKey: pub, Signature: ed25519.Sign(priv, auth.AuthMessage(nonce, fp, pub))}}}); err != nil {
		t.Fatal(err)
	}
	env.Reset()
	if err := r.Read(&env); err != nil || env.GetAuthResult() == nil {
		t.Fatalf("auth: %v %v", err, &env)
	}
	return w, r, client, done
}

// allocated runs f and returns the bytes the process allocated meanwhile.
func allocated(f func()) uint64 {
	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	f()
	runtime.ReadMemStats(&after)
	return after.TotalAlloc - before.TotalAlloc
}

// A frame used to be decoded in full before any check, and a frame of tiny
// repeated messages decodes to dozens of times its bytes: a 4 MiB one took
// about 255 MiB of reflopd's heap. Now a graph, execute or upload body is
// forwarded undecoded (here refused: no session), and any other body is
// refused before decoding when its decoded size would pass 4 × its bytes.
func TestFrameDecodeStaysNearTheFrameSize(t *testing.T) {
	s, _, _ := unpairServer(t)
	w, r, _, _ := authedPipe(t, s)
	const n = 2 << 20 // empty elements: a 4 MiB frame
	cases := []struct {
		name  string
		frame []byte
		code  pb.ErrorCode
		msg   string
	}{
		{"graph of empty nodes", envFrame(5, numRegister, emptyNodesGraph(n)), pb.ErrorCode_ERROR_UNKNOWN_SESSION, "open a session first"},
		{"execute of empty bindings", envFrame(6, numExecute, repeatedEmpty(2, n)), pb.ErrorCode_ERROR_UNKNOWN_SESSION, "open a session first"},
		// Snapshot's handles are decoded here: refused unread.
		{"snapshot of empty handles", envFrame(7, field(envDesc, "snapshot"), repeatedEmpty(2, n)), pb.ErrorCode_ERROR_PROTOCOL, "would decode to about"},
	}
	for _, c := range cases {
		var env pb.Envelope
		got := allocated(func() {
			if err := w.WriteFrame(c.frame); err != nil {
				t.Fatal(err)
			}
			if err := r.Read(&env); err != nil {
				t.Fatalf("%s: %v", c.name, err)
			}
		})
		if e := env.GetError(); e.GetCode() != c.code || !strings.Contains(e.GetMessage(), c.msg) {
			t.Fatalf("%s: reply %v, want %v %q", c.name, &env, c.code, c.msg)
		}
		// The frame itself is read into one buffer (and the test's reader
		// takes the reply); nothing near the decoded tree.
		if limit := 3 * uint64(len(c.frame)); got > limit {
			t.Errorf("%s: %d MiB allocated for a %d MiB frame (limit %d MiB)", c.name, got>>20, len(c.frame)>>20, limit>>20)
		}
	}
}

// Before authentication only Hello, Pair and Authenticate are decoded; any
// other body is refused without decoding it.
func TestPreAuthFramesOfOtherKindsAreNotDecoded(t *testing.T) {
	s, _, _ := unpairServer(t)
	client, srvSide := net.Pipe()
	done := make(chan struct{})
	go func() {
		s.handleConn(srvSide, "tls", "10.0.0.2:1", "", nil)
		close(done)
	}()
	defer func() { client.Close(); <-done }()
	client.SetDeadline(time.Now().Add(5 * time.Second))
	w, r := wire.NewWriter(client, 1<<20), wire.NewReader(client, 1<<20)
	// A graph (forwarded after authentication) and a snapshot (decoded
	// after authentication) are both refused unread.
	for _, frame := range [][]byte{
		envFrame(1, numRegister, emptyNodesGraph(30_000)),
		envFrame(1, field(envDesc, "snapshot"), repeatedEmpty(2, 1_000)),
	} {
		r, err := parseFrame(frame, true)
		if err != nil || r.env != nil {
			t.Fatalf("parsed before authentication: %+v %v", r, err)
		}
	}
	frame := envFrame(1, numRegister, emptyNodesGraph(30_000))
	var env pb.Envelope
	got := allocated(func() {
		if err := w.WriteFrame(frame); err != nil {
			t.Fatal(err)
		}
		if err := r.Read(&env); err != nil {
			t.Fatal(err)
		}
	})
	if !strings.Contains(env.GetError().GetMessage(), "expected Hello") {
		t.Fatalf("reply %v", &env)
	}
	if got > 1<<20 {
		t.Errorf("%d KiB allocated for a %d KiB frame before authentication", got>>10, len(frame)>>10)
	}
}

// An execute's dataset ids are read as decoding reads them: the last
// dataset_id of a binding, nothing when a later value replaces the
// dataset, and every binding's.
func TestExecuteDatasetsFollowDecoding(t *testing.T) {
	ds := func(id string) []byte { return wrap(1, []byte(id))[0:] }
	dsField := func(inner ...[]byte) []byte { return wrap(4, bytes.Join(inner, nil)) }
	bindings := [][]byte{
		dsField(ds("first"), ds("second")),                   // last id wins
		append(dsField(ds("gone")), wrap(1, []byte("h"))...), // a handle replaces it
		append(dsField(ds("a")), dsField()...),               // merged: keeps "a"
		append(wrap(1, []byte("h")), dsField(ds("b"))...),    // a dataset replaces a handle
	}
	var body []byte
	for _, b := range bindings {
		body = append(body, wrap(2, b)...)
	}
	_, got, err := executeInfo(body)
	if err != nil {
		t.Fatal(err)
	}
	var ex pb.Execute
	if err := proto.Unmarshal(body, &ex); err != nil {
		t.Fatal(err)
	}
	var want []string
	for _, b := range ex.Bindings {
		if d := b.GetDataset(); d != nil {
			want = append(want, string(d.DatasetId))
		}
	}
	var gotS []string
	for _, g := range got {
		gotS = append(gotS, string(g))
	}
	if strings.Join(gotS, ",") != strings.Join(want, ",") || strings.Join(want, ",") != "second,a,b" {
		t.Fatalf("walked %q, decoded %q", gotS, want)
	}
}

// A decoded request held during a pause is charged its estimated decoded
// size, not its bytes.
func TestHeldDecodedRequestsChargeTheirDecodedSize(t *testing.T) {
	srv, sess, c, _ := snapFixture(t)
	c.session = sess
	srv.paused.Store(true)
	frame := envFrame(5, field(envDesc, "snapshot"), repeatedEmpty(2, 1_000))
	r, err := parseFrame(frame, false)
	if err != nil || r.env == nil {
		t.Fatalf("%+v %v", r, err)
	}
	if err := c.routeRequest(r); err != nil {
		t.Fatal(err)
	}
	if len(sess.held) != 1 || sess.heldBytes != r.cost || r.cost < 10*int64(len(frame)) {
		t.Fatalf("held %d, charged %d for a frame of %d (cost %d)", len(sess.held), sess.heldBytes, len(frame), r.cost)
	}
}

// Once a frame has started, its bytes must keep coming: a peer that sends
// part of a frame and stops is cut off after readStall. Between frames an
// authenticated connection may stay quiet.
func TestStartedFrameMustKeepArriving(t *testing.T) {
	old := readStall
	readStall = 300 * time.Millisecond
	t.Cleanup(func() { readStall = old })
	s, _, _ := unpairServer(t)
	w, r, client, done := authedPipe(t, s)
	time.Sleep(3 * readStall) // quiet between frames: still open
	if err := w.Write(&pb.Envelope{RequestId: 3, Body: &pb.Envelope_Ping{Ping: &pb.Ping{Nonce: 9}}}); err != nil {
		t.Fatal(err)
	}
	var env pb.Envelope
	if err := r.Read(&env); err != nil || env.GetPong().GetNonce() != 9 {
		t.Fatalf("ping after a quiet spell: %v %v", err, &env)
	}
	var hdr [4]byte
	binary.BigEndian.PutUint32(hdr[:], 1<<20)
	if _, err := client.Write(append(hdr[:], make([]byte, 100)...)); err != nil {
		t.Fatal(err)
	}
	select {
	case <-done:
	case <-time.After(10 * readStall):
		t.Fatal("a connection that stopped inside a frame is still open")
	}
}

func TestParseFrameIsStrictAtTheTop(t *testing.T) {
	ok := envFrame(1, numExecute, nil)
	if _, err := parseFrame(ok, false); err != nil {
		t.Fatal(err)
	}
	bad := map[string][]byte{
		"unknown field":    append(bytes.Clone(ok), protowire.AppendVarint(protowire.AppendTag(nil, 99, protowire.VarintType), 1)...),
		"two bodies":       append(bytes.Clone(ok), wrap(numUpload, nil)...),
		"request id twice": append(protowire.AppendVarint(protowire.AppendTag(nil, 1, protowire.VarintType), 2), ok...),
		"end out of range": append(protowire.AppendVarint(protowire.AppendTag(nil, 2, protowire.VarintType), 2), ok...),
		"body as varint":   protowire.AppendVarint(protowire.AppendTag(nil, numExecute, protowire.VarintType), 1),
		"truncated":        ok[:len(ok)-1],
		"group":            protowire.AppendTag(nil, 3, protowire.StartGroupType),
	}
	for name, b := range bad {
		if _, err := parseFrame(b, false); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

// A forwarded body reaches the worker as the decoded envelope would have,
// and the fields reflopd reads from it by walking agree with decoding.
func TestForwardedBodiesMatchDecoding(t *testing.T) {
	envs := []*pb.Envelope{
		{RequestId: 7, Body: &pb.Envelope_RegisterGraph{RegisterGraph: &pb.RegisterGraph{Graph: &pb.Graph{
			Inputs: []*pb.GraphInput{{}, {}},
			Nodes:  []*pb.Node{{OpId: 3, Args: []*pb.Arg{{}, {}}}, {OpId: 3}, {OpId: 17}}}}}},
		{RequestId: 8, End: true, Body: &pb.Envelope_Execute{Execute: &pb.Execute{GraphHash: []byte("hash"),
			Bindings: []*pb.Binding{{Value: &pb.Binding_Handle{Handle: []byte("h")}},
				{Value: &pb.Binding_Dataset{Dataset: &pb.DatasetBinding{DatasetId: []byte("d1"), Tensor: "x"}}},
				{Value: &pb.Binding_Dataset{Dataset: &pb.DatasetBinding{DatasetId: []byte("d2")}}}}}}},
		{RequestId: 9, Body: &pb.Envelope_UploadTensor{UploadTensor: &pb.UploadTensor{Data: []byte("abc"), Final: true}}},
		{RequestId: 10, Body: &pb.Envelope_Fetch{Fetch: &pb.Fetch{Handles: [][]byte{[]byte("a")}}}},
	}
	for _, env := range envs {
		b, err := proto.Marshal(env)
		if err != nil {
			t.Fatal(err)
		}
		r, err := parseFrame(b, false)
		if err != nil || r.env != nil || r.rid != env.RequestId || r.end != env.End {
			t.Fatalf("%v: parsed %+v, %v", env, r, err)
		}
		var got pb.WorkerEnvelope
		if err := proto.Unmarshal(r.workerFrame(42)[4:], &got); err != nil {
			t.Fatal(err)
		}
		want := &pb.WorkerEnvelope{Body: &pb.WorkerEnvelope_Client{Client: &pb.Envelope{RequestId: 42, End: env.End, Body: env.Body}}}
		if !proto.Equal(&got, want) {
			t.Errorf("worker frame %v, want %v", &got, want)
		}
		switch body := env.Body.(type) {
		case *pb.Envelope_RegisterGraph:
			g, err := graphOps(r.body)
			if err != nil || g.nodes != 3 || g.inputs != 2 || g.ops[3] != 2 || g.ops[17] != 1 {
				t.Errorf("graphOps %+v %v", g, err)
			}
		case *pb.Envelope_Execute:
			hash, ds, err := executeInfo(r.body)
			if err != nil || string(hash) != "hash" || len(ds) != 2 || string(ds[0]) != "d1" || string(ds[1]) != "d2" {
				t.Errorf("executeInfo %q %q %v", hash, ds, err)
			}
		case *pb.Envelope_UploadTensor:
			if final, err := uploadFinal(r.body); err != nil || final != body.UploadTensor.Final {
				t.Errorf("uploadFinal %v %v", final, err)
			}
		}
	}
}

// The field numbers the walks use are the schema's.
func TestWalkedFieldNumbers(t *testing.T) {
	num := func(m proto.Message, name string) protowire.Number {
		return m.ProtoReflect().Descriptor().Fields().ByName(protoreflectName(name)).Number()
	}
	for _, c := range []struct {
		got  protowire.Number
		want protowire.Number
	}{
		{num(&pb.Execute{}, "graph_hash"), 1}, {num(&pb.Execute{}, "bindings"), 2},
		{num(&pb.Binding{}, "dataset"), 4}, {num(&pb.DatasetBinding{}, "dataset_id"), 1},
		{num(&pb.RegisterGraph{}, "graph"), 1}, {num(&pb.Graph{}, "inputs"), 3}, {num(&pb.Graph{}, "nodes"), 4},
		{num(&pb.Node{}, "op_id"), 1}, {num(&pb.UploadTensor{}, "final"), 5},
		{num(&pb.Envelope{}, "request_id"), 1}, {num(&pb.Envelope{}, "end"), 2},
	} {
		if c.got != c.want {
			t.Errorf("field number %d, the walks use %d", c.got, c.want)
		}
	}
}

// While paused, a held request is counted by the memory it takes: a
// forwarded body by its bytes, which is what is held, not a decoded tree
// many times larger. Its bytes are its own, not the read buffer's.
func TestHeldRequestsHoldTheirBytes(t *testing.T) {
	srv, sess, c, _ := snapFixture(t)
	srv.paused.Store(true)
	frame := envFrame(5, numExecute, repeatedEmpty(2, 1<<20))
	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	for i := 0; i < 3; i++ {
		buf := bytes.Clone(frame)
		r, err := parseFrame(buf, false)
		if err != nil {
			t.Fatal(err)
		}
		if err := sess.forwardRequest(c, r); err != nil {
			t.Fatal(err)
		}
		clear(buf) // the next read would overwrite it
	}
	runtime.GC()
	runtime.ReadMemStats(&after)
	if len(sess.held) != 3 {
		t.Fatalf("held %d", len(sess.held))
	}
	retained := int64(after.HeapAlloc) - int64(before.HeapAlloc)
	if retained > 2*sess.heldBytes || sess.heldBytes < 3*int64(len(frame))-3*64 {
		t.Fatalf("held %d bytes counted, %d retained, for 3 frames of %d", sess.heldBytes, retained, len(frame))
	}
	for _, h := range sess.held {
		if !bytes.Equal(h.req.body, repeatedEmpty(2, 1<<20)) {
			t.Fatal("a held body changed with the read buffer")
		}
	}
	runtime.KeepAlive(frame)
}

func protoreflectName(s string) protoreflect.Name { return protoreflect.Name(s) }

// FuzzParseFrame: parsing any bytes never panics; what it accepts agrees
// with a full decode (request id, end flag, body kind); and a body it
// decodes stays within its cost limit.
func FuzzParseFrame(f *testing.F) {
	for _, env := range []*pb.Envelope{
		{RequestId: 1, Body: &pb.Envelope_Ping{Ping: &pb.Ping{Nonce: 3}}},
		{RequestId: 2, End: true, Body: &pb.Envelope_Execute{Execute: &pb.Execute{GraphHash: []byte("h"),
			Bindings: []*pb.Binding{{Value: &pb.Binding_Dataset{Dataset: &pb.DatasetBinding{DatasetId: []byte("d")}}}}}}},
		{RequestId: 3, Body: &pb.Envelope_Snapshot{Snapshot: &pb.Snapshot{Handles: [][]byte{[]byte("a")}, Keys: []string{"k"}}}},
	} {
		b, _ := proto.Marshal(env)
		f.Add(b)
	}
	f.Add(envFrame(4, numRegister, emptyNodesGraph(100)))
	f.Fuzz(func(t *testing.T, b []byte) {
		r, err := parseFrame(b, false)
		_, _, _ = executeInfo(b)
		_, _ = graphOps(b)
		if err != nil {
			return
		}
		var env pb.Envelope
		if proto.Unmarshal(b, &env) != nil {
			if r.env != nil {
				t.Fatal("decoded a frame proto.Unmarshal refuses")
			}
			return // a forwarded body the worker will refuse
		}
		if env.RequestId != r.rid || env.End != r.end {
			t.Fatalf("parsed rid %d end %v, decoded %d %v", r.rid, r.end, env.RequestId, env.End)
		}
		if r.env == nil {
			fd := env.ProtoReflect().WhichOneof(envDesc.Oneofs().ByName("body"))
			if fd == nil || fd.Number() != r.kind {
				t.Fatalf("parsed kind %d, decoded %v", r.kind, fd)
			}
		} else if r.cost > 4*int64(len(b))+decodeSlack {
			t.Fatalf("decoded a frame of %d bytes with cost %d", len(b), r.cost)
		}
	})
}

// A forwarded body reflopd cannot walk is a malformed frame: refused with
// ERROR_PROTOCOL and the connection closed, as when every frame was
// decoded, so no half-finished upload stream outlives it.
func TestMalformedForwardedBodyEndsTheConnection(t *testing.T) {
	for _, kind := range []protowire.Number{numExecute, numRegister, numUpload} {
		s, _, _ := unpairServer(t)
		w, r, _, done := authedPipe(t, s)
		if err := w.WriteFrame(envFrame(5, kind, []byte{0x0a, 0x05, 'x'})); err != nil {
			t.Fatal(err)
		}
		var env pb.Envelope
		if err := r.Read(&env); err != nil || env.GetError().GetCode() != pb.ErrorCode_ERROR_PROTOCOL {
			t.Fatalf("kind %d: reply %v %v", kind, &env, err)
		}
		select {
		case <-done:
		case <-time.After(5 * time.Second):
			t.Fatalf("kind %d: the connection stayed open", kind)
		}
	}
}

// A held forwarded request keeps only its bytes: what reflopd walked out of
// it is dropped until dispatch walks the held copy again.
func TestHeldRequestsKeepOnlyTheirBytes(t *testing.T) {
	srv, sess, c, _ := snapFixture(t)
	srv.paused.Store(true)
	var body []byte
	for i := 0; i < 1000; i++ {
		body = append(body, wrap(2, wrap(4, wrap(1, []byte{byte(i)})))...)
	}
	r, err := parseFrame(envFrame(5, numExecute, body), false)
	if err != nil || len(r.datasets) != 1000 {
		t.Fatalf("%v %d", err, len(r.datasets))
	}
	if err := sess.forwardRequest(c, r); err != nil {
		t.Fatal(err)
	}
	h := sess.held[0].req
	if h.datasets != nil || h.scanned || !bytes.Equal(h.body, body) {
		t.Fatalf("held request kept %d dataset ids, scanned %v", len(h.datasets), h.scanned)
	}
}
