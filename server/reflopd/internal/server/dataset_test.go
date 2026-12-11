// SPDX-License-Identifier: Apache-2.0

package server

import (
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"strings"
	"sync/atomic"
	"testing"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/config"
	"github.com/reflopai/reflop/server/reflopd/internal/store"
)

// GH#206: a dataset chunk is stored off the connection's read loop, so the
// connection keeps reading (the next chunk, or anything else) while one is
// hashed and written. Chunks longer than the store's chunk size are refused
// before they are queued.
func TestDatasetChunksAreStoredOffTheReadLoop(t *testing.T) {
	s, _, _ := unpairServer(t)
	var gate atomic.Pointer[chan struct{}]
	s.store = store.New(t.TempDir(), 4, 1<<40, func() config.Rails {
		if g := gate.Load(); g != nil {
			<-*g // PutChunk checks the disk rail before writing: hold it there
		}
		return config.Rails{}
	}, func(string) uint64 { return 0 })
	pub, priv, _ := ed25519.GenerateKey(rand.Reader)
	if _, err := s.ids.AddKey("alice", pub, "tls", ""); err != nil {
		t.Fatal(err)
	}
	w, r, nonce, _ := dialPipe(t, s)
	fp := s.key.Fingerprint[:]
	if err := w.Write(&pb.Envelope{RequestId: 2, Body: &pb.Envelope_Authenticate{Authenticate: &pb.Authenticate{
		PublicKey: pub, Signature: ed25519.Sign(priv, auth.AuthMessage(nonce, fp, pub))}}}); err != nil {
		t.Fatal(err)
	}
	var env pb.Envelope
	if err := r.Read(&env); err != nil || env.GetAuthResult() == nil {
		t.Fatalf("auth: %v %v", err, &env)
	}

	shard := []byte("twelve bytes")
	sum := sha256.Sum256(shard)
	m, _ := json.Marshal(store.Manifest{FormatVersion: 1, NumSamples: 4,
		Tensors: []store.ManifestTensor{{Name: "x", DType: "uint8", Shape: []int64{4, 2}}},
		Shards: []store.ManifestShard{{File: "shard-00000.safetensors", SHA256: hex.EncodeToString(sum[:]),
			SizeBytes: int64(len(shard)), NumSamples: 4}}})
	if err := w.Write(&pb.Envelope{RequestId: 3, Body: &pb.Envelope_PackBegin{PackBegin: &pb.PackBegin{
		Name: "toy", Manifest: m}}}); err != nil {
		t.Fatal(err)
	}
	env.Reset()
	if err := r.Read(&env); err != nil || env.GetPackStatus() == nil {
		t.Fatalf("pack begin: %v %v", err, &env)
	}
	packID := env.GetPackStatus().PackId

	g := make(chan struct{})
	gate.Store(&g)
	chunk := func(rid uint64, c uint32, data []byte) *pb.Envelope {
		h := sha256.Sum256(data)
		return &pb.Envelope{RequestId: rid, Body: &pb.Envelope_PackChunk{PackChunk: &pb.PackChunk{
			PackId: packID, Shard: 0, Chunk: c, Data: data, Sha256: h[:]}}}
	}
	// net.Pipe has no buffer: write from another goroutine while this one reads.
	send := func(envs ...*pb.Envelope) {
		go func() {
			for _, e := range envs {
				if err := w.Write(e); err != nil {
					t.Error(err)
					return
				}
			}
		}()
	}
	send(chunk(4, 0, shard[:4]),
		chunk(5, 1, shard[4:]), // longer than the 4-byte chunk size
		&pb.Envelope{RequestId: 6, Body: &pb.Envelope_Ping{Ping: &pb.Ping{Nonce: 7}}})
	// Chunk 0 is held in the store; the oversized chunk and the ping are
	// answered anyway (dialPipe's 5 s deadline fails the read otherwise).
	env.Reset()
	if err := r.Read(&env); err != nil || env.RequestId != 5 || env.GetError().GetCode() != pb.ErrorCode_ERROR_DATASET {
		t.Fatalf("oversized chunk: %v %v", err, &env)
	}
	env.Reset()
	if err := r.Read(&env); err != nil || env.GetPong().GetNonce() != 7 {
		t.Fatalf("ping while a chunk is stored: %v %v", err, &env)
	}
	close(g)
	gate.Store(nil)
	env.Reset()
	if err := r.Read(&env); err != nil || env.RequestId != 4 || env.GetFreed() == nil {
		t.Fatalf("chunk 0: %v %v", err, &env)
	}
	send(chunk(8, 1, shard[4:8]), chunk(9, 2, shard[8:]),
		&pb.Envelope{RequestId: 10, Body: &pb.Envelope_PackCommit{PackCommit: &pb.PackCommit{PackId: packID}}})
	env.Reset()
	for rid := uint64(8); rid <= 9; rid++ {
		env.Reset()
		if err := r.Read(&env); err != nil || env.RequestId != rid || env.GetFreed() == nil {
			t.Fatalf("chunk reply %d: %v %v", rid, err, &env)
		}
	}
	// The commit runs after the chunks sent before it: the shard is complete
	// (no "missing chunk"), and only its safetensors check fails.
	env.Reset()
	if err := r.Read(&env); err != nil || env.RequestId != 10 ||
		env.GetError().GetCode() != pb.ErrorCode_ERROR_DATASET || strings.Contains(env.GetError().GetMessage(), "missing") {
		t.Fatalf("commit: %v %v", err, &env)
	}
}
