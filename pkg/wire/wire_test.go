// SPDX-License-Identifier: Apache-2.0

package wire

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"reflect"
	"runtime"
	"testing"

	"google.golang.org/protobuf/encoding/protowire"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
)

func TestRoundTrip(t *testing.T) {
	var buf bytes.Buffer
	w := NewWriter(&buf, 1<<20)
	if err := w.Write(&pb.Envelope{RequestId: 7, Body: &pb.Envelope_Ping{Ping: &pb.Ping{Nonce: 9}}}); err != nil {
		t.Fatal(err)
	}
	r := NewReader(&buf, 1<<20)
	env := &pb.Envelope{}
	if err := r.Read(env); err != nil {
		t.Fatal(err)
	}
	if env.RequestId != 7 || env.GetPing().Nonce != 9 {
		t.Fatalf("got %v", env)
	}
}

func TestRejectsUnknownFieldsAtDepth(t *testing.T) {
	inner := protowire.AppendTag(nil, 99, protowire.VarintType)
	inner = protowire.AppendVarint(inner, 1)
	ping := protowire.AppendTag(nil, 28, protowire.BytesType) // Envelope.ping
	ping = protowire.AppendBytes(ping, inner)
	if err := Unmarshal(ping, &pb.Envelope{}); !errors.Is(err, ErrUnknownField) {
		t.Fatalf("want ErrUnknownField, got %v", err)
	}
	top := protowire.AppendTag(nil, 500, protowire.VarintType)
	top = protowire.AppendVarint(top, 3)
	if err := Unmarshal(top, &pb.Envelope{}); !errors.Is(err, ErrUnknownField) {
		t.Fatalf("want ErrUnknownField at top level, got %v", err)
	}
}

func TestRejectsUnknownEnum(t *testing.T) {
	g := &pb.Graph{Device: &pb.Device{Kind: pb.DeviceKind(77)}}
	if err := CheckEnums(g.ProtoReflect()); err == nil {
		t.Fatal("unknown enum accepted")
	}
}

func TestFrameLimit(t *testing.T) {
	var buf bytes.Buffer
	buf.Write([]byte{0x7f, 0xff, 0xff, 0xff})
	r := NewReader(&buf, 1<<20)
	if _, err := r.ReadFrame(); !errors.Is(err, ErrFrameTooLarge) {
		t.Fatalf("want ErrFrameTooLarge, got %v", err)
	}
}

// maxCostRatio is how far DecodedCost may be below the real size: it counts
// every message as 128 bytes, and the largest ones are bigger.
const maxCostRatio = 4

func FuzzUnmarshalEnvelope(f *testing.F) {
	b, _ := Marshal(&pb.Envelope{RequestId: 1, Body: &pb.Envelope_Hello{Hello: &pb.Hello{ProtocolVersions: []uint32{1}}}})
	f.Add(b)
	f.Fuzz(func(t *testing.T, data []byte) {
		env := &pb.Envelope{}
		if Unmarshal(data, env) == nil {
			_ = CheckEnums(env.ProtoReflect())
		}
	})
}

// SEC_SWEEP M1: a declared frame length is not allocated up front, so a
// peer that sends only a header costs almost nothing.
func TestLargeDeclaredFrameNotPreallocated(t *testing.T) {
	var hdr [4]byte
	binary.BigEndian.PutUint32(hdr[:], 512<<20)
	r := NewReader(io.MultiReader(bytes.NewReader(hdr[:]), bytes.NewReader([]byte("short"))), 1<<30)
	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	_, err := r.ReadFrame()
	runtime.ReadMemStats(&after)
	if !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatalf("got %v, want ErrUnexpectedEOF", err)
	}
	if d := after.TotalAlloc - before.TotalAlloc; d > 8<<20 {
		t.Fatalf("allocated %d bytes for a 5-byte body of a 512 MiB frame", d)
	}
	// Frames still round-trip across the eager-allocation threshold.
	for _, n := range []int{0, 1, eagerAlloc, eagerAlloc + 1, 3*eagerAlloc + 7} {
		var b bytes.Buffer
		w := NewWriter(&b, 1<<30)
		payload := bytes.Repeat([]byte{0xab}, n)
		if err := w.WriteFrame(payload); err != nil {
			t.Fatal(err)
		}
		got, err := NewReader(&b, 1<<30).ReadFrame()
		if err != nil || !bytes.Equal(got, payload) {
			t.Fatalf("n=%d: %v", n, err)
		}
	}
	r2 := NewReader(bytes.NewReader([]byte{0, 0, 1, 0}), 1<<20)
	r2.SetMax(16)
	if _, err := r2.ReadFrame(); !errors.Is(err, ErrFrameTooLarge) {
		t.Fatalf("SetMax not applied: %v", err)
	}
}

// GH#182: ReadFrameReused reads into one buffer per reader, kept only once a
// frame has filled it and never above reuseMax.
func TestReadFrameReused(t *testing.T) {
	var b bytes.Buffer
	w := NewWriter(&b, 1<<30)
	sizes := []int{10, 3*eagerAlloc + 5, 7, 3 * eagerAlloc, 0, reuseMax + 1, 2 * eagerAlloc, eagerAlloc}
	for i, n := range sizes {
		if err := w.WriteFrame(bytes.Repeat([]byte{byte(i + 1)}, n)); err != nil {
			t.Fatal(err)
		}
	}
	r := NewReader(&b, 1<<30)
	var prev []byte
	for i, n := range sizes {
		got, err := r.ReadFrameReused()
		if err != nil || !bytes.Equal(got, bytes.Repeat([]byte{byte(i + 1)}, n)) {
			t.Fatalf("frame %d (%d bytes): %v", i, n, err)
		}
		switch {
		case n > reuseMax:
			if cap(r.buf) > reuseMax {
				t.Fatalf("kept a %d-byte buffer (limit %d)", cap(r.buf), reuseMax)
			}
		case i == 3 && n > 0:
			// A frame no larger than the kept buffer is read into it.
			if &got[0] != &prev[:1][0] {
				t.Fatalf("frame %d did not reuse the buffer", i)
			}
		}
		if n > 0 && i == 1 {
			prev = got
		}
	}
	if cap(r.buf) < 3*eagerAlloc+5 {
		t.Fatalf("buffer of %d bytes; the largest frame kept was %d", cap(r.buf), 3*eagerAlloc+5)
	}
}

// A declared length alone still allocates nothing, with a reused buffer in
// place too (SEC_SWEEP M1).
func TestReadFrameReusedDeclaredFrameNotPreallocated(t *testing.T) {
	var b bytes.Buffer
	NewWriter(&b, 1<<30).WriteFrame(bytes.Repeat([]byte{1}, eagerAlloc+3))
	var hdr [4]byte
	binary.BigEndian.PutUint32(hdr[:], 512<<20)
	r := NewReader(io.MultiReader(&b, bytes.NewReader(hdr[:]), bytes.NewReader([]byte("short"))), 1<<30)
	if _, err := r.ReadFrameReused(); err != nil {
		t.Fatal(err)
	}
	keep := cap(r.buf)
	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	_, err := r.ReadFrameReused()
	runtime.ReadMemStats(&after)
	if !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatalf("got %v, want ErrUnexpectedEOF", err)
	}
	if d := after.TotalAlloc - before.TotalAlloc; d > 8<<20 {
		t.Fatalf("allocated %d bytes for a 5-byte body of a 512 MiB frame", d)
	}
	if cap(r.buf) != keep {
		t.Fatalf("a frame cut short changed the kept buffer (%d -> %d)", keep, cap(r.buf))
	}
}

// Write and WriteFrame put the same bytes on the wire as header + Marshal,
// above and below the size at which WriteFrame stops joining them.
func TestWriteBytesUnchanged(t *testing.T) {
	for _, n := range []int{0, 5, joinBelow - 40, joinBelow, 3 << 20, reuseMax + 1} {
		m := &pb.Envelope{RequestId: uint64(n) + 1, Body: &pb.Envelope_UploadTensor{UploadTensor: &pb.UploadTensor{
			Handle: bytes.Repeat([]byte{2}, 16), Data: bytes.Repeat([]byte{3}, n), Final: true}}}
		body, err := Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		want := binary.BigEndian.AppendUint32(nil, uint32(len(body)))
		want = append(want, body...)
		for round := 0; round < 3; round++ { // the second and third reuse pooled buffers
			var a, c bytes.Buffer
			if err := NewWriter(&a, 1<<30).Write(m); err != nil {
				t.Fatal(err)
			}
			if err := NewWriter(&c, 1<<30).WriteFrame(body); err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(a.Bytes(), want) || !bytes.Equal(c.Bytes(), want) {
				t.Fatalf("n=%d round %d: frame bytes differ", n, round)
			}
		}
	}
	m := &pb.Envelope{Body: &pb.Envelope_UploadTensor{UploadTensor: &pb.UploadTensor{Data: make([]byte, 100)}}}
	if err := NewWriter(io.Discard, 50).Write(m); !errors.Is(err, ErrFrameTooLarge) {
		t.Fatalf("want ErrFrameTooLarge, got %v", err)
	}
}

// Writers on several goroutines share framePool; every frame stays whole.
func TestWriteConcurrent(t *testing.T) {
	pr, pw := io.Pipe()
	w := NewWriter(pw, 1<<30)
	const writers, each = 8, 50
	done := make(chan error, writers)
	for g := 0; g < writers; g++ {
		go func(g int) {
			for i := 0; i < each; i++ {
				n := (g*each + i) * 997 % (200 << 10)
				m := &pb.Envelope{RequestId: uint64(g*each + i), Body: &pb.Envelope_UploadTensor{UploadTensor: &pb.UploadTensor{
					Data: bytes.Repeat([]byte{byte(g*each + i)}, n)}}}
				if err := w.Write(m); err != nil {
					done <- err
					return
				}
			}
			done <- nil
		}(g)
	}
	go func() {
		for g := 0; g < writers; g++ {
			if err := <-done; err != nil {
				pw.CloseWithError(err)
				return
			}
		}
		pw.Close()
	}()
	r := NewReader(pr, 1<<30)
	seen := 0
	for {
		env := &pb.Envelope{}
		if err := r.Read(env); err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			t.Fatal(err)
		}
		id := int(env.RequestId)
		want := bytes.Repeat([]byte{byte(id)}, id*997%(200<<10))
		if !bytes.Equal(env.GetUploadTensor().GetData(), want) {
			t.Fatalf("frame %d corrupted", id)
		}
		seen++
	}
	if seen != writers*each {
		t.Fatalf("read %d frames, want %d", seen, writers*each)
	}
}

// decodedSize is the memory a decoded message holds: every struct, slice,
// string and byte slice reachable from it.
func decodedSize(v reflect.Value) int64 {
	switch v.Kind() {
	case reflect.Pointer, reflect.Interface:
		if v.IsNil() {
			return 0
		}
		e := v.Elem()
		if v.Kind() == reflect.Interface {
			return decodedSize(e)
		}
		return int64(e.Type().Size()) + decodedSize(e)
	case reflect.Struct:
		var n int64
		for i := range v.NumField() {
			// Not protobuf's own state, which points at shared type data.
			if f := v.Type().Field(i); f.Name != "state" && f.Name != "sizeCache" && f.Name != "extensionFields" {
				n += decodedSize(v.Field(i))
			}
		}
		return n
	case reflect.Slice:
		n := int64(v.Cap()) * int64(v.Type().Elem().Size())
		switch v.Type().Elem().Kind() {
		case reflect.Pointer, reflect.Slice, reflect.String:
			for i := range v.Len() {
				n += decodedSize(v.Index(i))
			}
		}
		return n
	case reflect.String:
		return int64(v.Len())
	}
	return 0
}

// FuzzDecodedCost: what a decoded message really holds stays within a fixed
// multiple of the estimate frames are refused by.
func FuzzDecodedCost(f *testing.F) {
	for _, env := range []*pb.Envelope{
		{Body: &pb.Envelope_Snapshot{Snapshot: &pb.Snapshot{Handles: [][]byte{nil, {1}}, Keys: []string{"", "k"}}}},
		{Body: &pb.Envelope_Snapshot{Snapshot: &pb.Snapshot{Handles: make([][]byte, 100)}}},
		{Body: &pb.Envelope_SessionRuntime{SessionRuntime: &pb.SessionRuntime{ReleasedPools: []uint64{1, 2, 3}}}},
		{Body: &pb.Envelope_RegisterGraph{RegisterGraph: &pb.RegisterGraph{Graph: &pb.Graph{Nodes: []*pb.Node{{}, {}}}}}},
		{Body: &pb.Envelope_AuthResult{AuthResult: &pb.AuthResult{Capabilities: &pb.ServerCapabilities{Devices: []*pb.DeviceInfo{{}, {}}}}}},
	} {
		b, err := Marshal(env)
		if err != nil {
			f.Fatal(err)
		}
		f.Add(b)
	}
	md := (&pb.Envelope{}).ProtoReflect().Descriptor()
	f.Fuzz(func(t *testing.T, b []byte) {
		env := &pb.Envelope{}
		if Unmarshal(b, env) != nil {
			return
		}
		cost, err := DecodedCost(b, md)
		if err != nil {
			t.Fatalf("a message that decodes has no cost: %v", err)
		}
		if got := decodedSize(reflect.ValueOf(env)); got > maxCostRatio*cost {
			t.Fatalf("%d bytes decode to %d, estimated as %d", len(b), got, cost)
		}
	})
}
