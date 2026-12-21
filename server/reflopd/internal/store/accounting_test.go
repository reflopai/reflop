// SPDX-License-Identifier: Apache-2.0

package store

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/server/reflopd/internal/config"
)

// toyShard is a valid shard of rows×2 uint8 samples and its manifest entry.
func toyShard(rows int, i int) ([]byte, ManifestShard) {
	hdr := fmt.Sprintf(`{"x":{"dtype":"U8","shape":[%d,2],"data_offsets":[0,%d]}}`, rows, 2*rows)
	for (len(hdr)+8)%8 != 0 {
		hdr += " "
	}
	data := make([]byte, 2*rows)
	for j := range data {
		data[j] = byte(j*7 + i)
	}
	f := stFile(hdr, data)
	sum := sha256.Sum256(f)
	return f, ManifestShard{File: fmt.Sprintf("shard-%05d.safetensors", i), SHA256: hex.EncodeToString(sum[:]),
		SizeBytes: int64(len(f)), NumSamples: uint64(rows)}
}

func upload(t *testing.T, s *Store, id string, st *pb.PackStatus, shard int, f []byte) {
	t.Helper()
	for c := 0; int64(c)*s.Chunk < int64(len(f)); c++ {
		d := f[int64(c)*s.Chunk : min(int64(c+1)*s.Chunk, int64(len(f)))]
		h := sha256.Sum256(d)
		if err := s.PutChunk(id, &pb.PackChunk{PackId: st.PackId, Shard: uint32(shard), Chunk: uint32(c), Data: d, Sha256: h[:]}); err != nil {
			t.Fatalf("chunk %d: %v", c, err)
		}
	}
}

// Two shards with one sha256 must declare one size: a small second size
// once reserved one byte count for a large first shard (ADR-188).
func TestManifestDuplicateShaSizes(t *testing.T) {
	_, a := toyShard(8, 0)
	b := a
	b.File = "shard-00001.safetensors"
	if _, err := ParseManifest(manifest(t, a, b), 1<<40); err != nil {
		t.Fatalf("two shards with the same content: %v", err)
	}
	b.SizeBytes = 9
	if _, err := ParseManifest(manifest(t, a, b), 1<<40); err == nil {
		t.Fatal("one sha256 with two sizes accepted")
	}
}

// A stored blob is the shard's content: a manifest that names it with
// another size does not commit.
func TestCommitChecksAnExistingBlobsSize(t *testing.T) {
	s := New(t.TempDir(), 4096, 1<<40, func() config.Rails { return config.Rails{} }, func(string) uint64 { return 0 })
	f, sh := toyShard(64, 0)
	st, err := s.Begin("id1", &pb.PackBegin{Name: "d", Manifest: manifest(t, sh)}, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	upload(t, s, "id1", st, 0, f)
	if _, err := s.Commit("id1", st.PackId); err != nil {
		t.Fatal(err)
	}
	other := sh
	other.SizeBytes = 9
	m2 := manifest(t, other)
	// Refused at Begin, before it takes a pending slot.
	if _, err := s.Begin("id1", &pb.PackBegin{Name: "e", Manifest: m2}, 1<<20); err == nil || !strings.Contains(err.Error(), "declared") {
		t.Fatalf("a wrong size for a stored blob: %v", err)
	}
	if n := s.pendingCount("id1"); n != 0 {
		t.Fatalf("%d pending uploads after a refused Begin", n)
	}
}

// .begin files are bounded in number, count against the quota and the disk
// floor, and are written even when every shard is stored only if the floor
// allows it.
func TestBeginFilesBounded(t *testing.T) {
	dir := t.TempDir()
	strict := false
	rails := func() config.Rails {
		if strict {
			return config.Rails{DiskFreeFloorPercent: 90, DiskFreeFloorBytes: 1 << 62}
		}
		return config.Rails{}
	}
	s := New(dir, 4096, 1<<40, rails, func(string) uint64 { return 0 })
	f, sh := toyShard(64, 0)
	st, _ := s.Begin("id1", &pb.PackBegin{Name: "seed", Manifest: manifest(t, sh)}, 1<<20)
	upload(t, s, "id1", st, 0, f)
	if _, err := s.Commit("id1", st.PackId); err != nil {
		t.Fatal(err)
	}
	strict = true
	if _, err := s.Begin("id1", &pb.PackBegin{Name: "pad", Manifest: append(manifest(t, sh), ' ')}, 1<<20); err == nil {
		t.Fatal("a Begin whose shards are all stored wrote a .begin file past the disk floor")
	}
	strict = false
	for i := 0; i < MaxPendingUploads; i++ {
		m := append(manifest(t, sh), []byte(strings.Repeat(" ", i+1))...)
		if _, err := s.Begin("id1", &pb.PackBegin{Name: "pad", Manifest: m}, 1<<20); err != nil {
			t.Fatalf("pending upload %d refused: %v", i, err)
		}
	}
	m := append(manifest(t, sh), []byte(strings.Repeat(" ", MaxPendingUploads+5))...)
	if _, err := s.Begin("id1", &pb.PackBegin{Name: "pad", Manifest: m}, 1<<20); err == nil {
		t.Fatal("more than MaxPendingUploads uploads in progress")
	}
	// Resuming one that exists is not a new one.
	m = append(manifest(t, sh), ' ')
	if _, err := s.Begin("id1", &pb.PackBegin{Name: "pad", Manifest: m}, 1<<20); err != nil {
		t.Fatalf("resuming an upload in progress: %v", err)
	}
	if got := s.Reserved("id1"); got < uint64(len(f))+uint64(MaxPendingUploads)*uint64(len(m)) {
		t.Fatalf("Reserved %d does not count the .begin files", got)
	}
}

// A chunk that does not validate is not progress: it does not keep an
// upload from expiring.
func TestBadChunkKeepsNoUploadAlive(t *testing.T) {
	dir := t.TempDir()
	s := New(dir, 4096, 1<<40, func() config.Rails { return config.Rails{} }, func(string) uint64 { return 0 })
	_, sh := toyShard(64, 0)
	st, err := s.Begin("id1", &pb.PackBegin{Name: "d", Manifest: manifest(t, sh)}, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	begin := filepath.Join(dir, "id1", "uploads", hex.EncodeToString(st.PackId)+".begin")
	old := time.Now().Add(-48 * time.Hour)
	os.Chtimes(begin, old, old)
	s.PutChunk("id1", &pb.PackChunk{PackId: st.PackId, Shard: 0, Chunk: 0, Data: []byte("garbage"), Sha256: make([]byte, 32)})
	if fi, _ := os.Stat(begin); fi.ModTime().After(old.Add(time.Minute)) {
		t.Fatal("a rejected chunk refreshed the upload's age")
	}
}

// The chunks a Begin may still need are bounded before any list is built:
// huge declared shards are refused without allocating per chunk.
func TestBeginBoundsChunksBeforeLists(t *testing.T) {
	s := New(t.TempDir(), 4096, 1<<40, func() config.Rails { return config.Rails{} }, func(string) uint64 { return 0 })
	var sb strings.Builder
	sb.WriteString(`{"format_version":1,"num_samples":0,"tensors":[{"name":"x","dtype":"uint8","shape":[0]}],"shards":[`)
	for i := 0; i < 50; i++ {
		if i > 0 {
			sb.WriteByte(',')
		}
		fmt.Fprintf(&sb, `{"file":"shard-%05d.safetensors","sha256":"%064x","size_bytes":1099511627776,"num_samples":0}`, i, i)
	}
	sb.WriteString(`]}`)
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	_, err := s.Begin("id1", &pb.PackBegin{Name: "bomb", Manifest: []byte(sb.String())}, 1<<20)
	runtime.ReadMemStats(&after)
	if err == nil {
		t.Fatal("50 TiB of 4 KiB chunks accepted")
	}
	if a := after.TotalAlloc - before.TotalAlloc; a > 64<<20 {
		t.Fatalf("Begin allocated %d MiB before refusing", a>>20)
	}
}

// Both halves of the storage quota count each other (ADR-188).
func TestQuotaCountsOther(t *testing.T) {
	s := New(t.TempDir(), 4096, 1<<40, func() config.Rails { return config.Rails{} }, func(string) uint64 { return 10_000 })
	s.Other = func(string) uint64 { return 9_500 } // snapshots and checkpoints
	_, sh := toyShard(512, 0)
	if _, err := s.Begin("id1", &pb.PackBegin{Name: "d", Manifest: manifest(t, sh)}, 1<<20); err == nil {
		t.Fatal("an upload fit beside snapshots that fill the quota")
	}
}

// The Go parser is never more lenient than the worker's (ADR-188): each of
// these is refused by both. tests/security/corpus/test_safetensors_parity.py
// runs the same headers through the worker's parser.
func TestSafetensorsAgreesWithTheWorker(t *testing.T) {
	ok := `"x":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}`
	refuse := map[string]string{
		"null in shape":         `{"x":{"dtype":"U8","shape":[null,2],"data_offsets":[0,0]}}`,
		"null in offsets":       `{"x":{"dtype":"U8","shape":[2],"data_offsets":[null,2]}}`,
		"float in shape":        `{"x":{"dtype":"U8","shape":[2.0],"data_offsets":[0,2]}}`,
		"bool in shape":         `{"x":{"dtype":"U8","shape":[true],"data_offsets":[0,1]}}`,
		"duplicate inner key":   `{"x":{"dtype":"U8","shape":[2],"shape":[2],"data_offsets":[0,2]}}`,
		"duplicate metadata":    `{"__metadata__":{},"__metadata__":{},` + ok + `}`,
		"metadata not object":   `{"__metadata__":[1],` + ok + `}`,
		"metadata number value": `{"__metadata__":{"a":1},` + ok + `}`,
		"metadata dup key":      `{"__metadata__":{"a":"b","a":"c"},` + ok + `}`,
		"long name":             `{"` + strings.Repeat("n", 257) + `":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}`,
		"lone high surrogate":   `{"x\ud800":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}`,
		"lone low surrogate":    `{"x\udc00":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}`,
		"zero beside huge dims": `{"x":{"dtype":"U8","shape":[3,0,4611686018427387904],"data_offsets":[0,0]},"y":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}`,
	}
	for name, hdr := range refuse {
		if err := parse(t, stFile(hdr, make([]byte, 2))); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	bad := stFile(`{`+ok+`}`, make([]byte, 2))
	copy(bad[10:], []byte{0xff}) // invalid UTF-8 inside the name
	if err := parse(t, bad); err == nil {
		t.Error("invalid UTF-8: accepted")
	}
	for name, hdr := range map[string]string{
		"paired surrogates":     `{"x\ud83d\ude00":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}`,
		"tab and newline":       `{` + ok + "}\t\n\r ",
		"escaped backslash u":   `{"x\\ud800":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}`,
		"surrogate in metadata": `{"__metadata__":{"note\ud800":"\udc00"},` + ok + `}`,
	} {
		if err := parse(t, stFile(hdr, make([]byte, 2))); err != nil {
			t.Errorf("%s: refused: %v", name, err)
		}
	}
}

// Reserved counts a pending shard at the largest size declared for it or
// the bytes already in its partial file, and the committed pack records.
func TestReservedCountsPartialsAndPacks(t *testing.T) {
	dir := t.TempDir()
	s := New(dir, 4096, 1<<40, func() config.Rails { return config.Rails{} }, func(string) uint64 { return 0 })
	sha := strings.Repeat("c", 64)
	small := ManifestShard{File: "shard-00000.safetensors", SHA256: sha, SizeBytes: 100, NumSamples: 2}
	big := small
	big.SizeBytes = 10_000
	if _, err := s.Begin("id1", &pb.PackBegin{Name: "a", Manifest: manifest(t, small)}, 1<<20); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Begin("id1", &pb.PackBegin{Name: "b", Manifest: manifest(t, big)}, 1<<20); err != nil {
		t.Fatal(err)
	}
	r := s.Reserved("id1")
	if r < 10_000 {
		t.Fatalf("Reserved %d counts the smaller declared size", r)
	}
	os.WriteFile(filepath.Join(dir, "id1", "uploads", sha+".part"), make([]byte, 50_000), 0o600)
	if got := s.Reserved("id1"); got < r-10_000+50_000 {
		t.Fatalf("Reserved %d does not count the partial file's 50000 bytes", got)
	}
	os.WriteFile(filepath.Join(dir, "id1", "packs", "x.json"), make([]byte, 7000), 0o600)
	if got := s.Reserved("id1"); got < r-10_000+50_000+7000 {
		t.Fatalf("Reserved %d does not count a pack record", got)
	}
}

// The chunk bound counts every shard's list, a repeated content's too.
func TestBeginBoundsRepeatedShards(t *testing.T) {
	s := New(t.TempDir(), 4<<20, 1<<40, func() config.Rails { return config.Rails{} }, func(string) uint64 { return 0 })
	var sb strings.Builder
	sb.WriteString(`{"format_version":1,"num_samples":0,"tensors":[{"name":"x","dtype":"uint8","shape":[0]}],"shards":[`)
	for i := 0; i < 64; i++ { // one 1 TiB content, 64 times: 16M chunks in lists
		if i > 0 {
			sb.WriteByte(',')
		}
		fmt.Fprintf(&sb, `{"file":"shard-%05d.safetensors","sha256":"%s","size_bytes":1099511627776,"num_samples":0}`, i, strings.Repeat("d", 64))
	}
	sb.WriteString(`]}`)
	if _, err := s.Begin("id1", &pb.PackBegin{Name: "rep", Manifest: []byte(sb.String())}, 1<<20); err == nil || !strings.Contains(err.Error(), "chunks") {
		t.Fatalf("64 lists of one 1 TiB content: %v", err)
	}
}
