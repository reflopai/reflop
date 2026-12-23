// SPDX-License-Identifier: Apache-2.0

package store

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/server/reflopd/internal/config"
)

func stFile(hdr string, data []byte) []byte {
	var b bytes.Buffer
	binary.Write(&b, binary.LittleEndian, uint64(len(hdr)))
	b.WriteString(hdr)
	b.Write(data)
	return b.Bytes()
}

func parse(t *testing.T, f []byte) error {
	t.Helper()
	_, err := ParseSafetensors(bytes.NewReader(f), int64(len(f)), 1<<40)
	return err
}

func TestSafetensorsValid(t *testing.T) {
	f := stFile(`{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"__metadata__":{"a":"b"}}`, make([]byte, 8))
	if err := parse(t, f); err != nil {
		t.Fatal(err)
	}
}

// An empty tensor may share its offset with the next one, whichever order
// the header lists them in: the check used to depend on the sort order.
func TestSafetensorsEmptyTensorAtAnOffset(t *testing.T) {
	for _, hdr := range []string{
		`{"e":{"dtype":"U8","shape":[0],"data_offsets":[2,2]},"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[2],"data_offsets":[2,4]}}`,
		`{"b":{"dtype":"U8","shape":[2],"data_offsets":[2,4]},"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"e":{"dtype":"U8","shape":[0],"data_offsets":[2,2]}}`,
	} {
		for i := 0; i < 20; i++ {
			if err := parse(t, stFile(hdr, make([]byte, 4))); err != nil {
				t.Fatalf("%s: %v", hdr, err)
			}
		}
	}
}

func TestSafetensorsCorpus(t *testing.T) {
	cases := map[string][]byte{
		"header bomb":     append([]byte{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x0f}, []byte("{}")...),
		"past end":        stFile(`{"x":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}`, make([]byte, 8)),
		"size mismatch":   stFile(`{"x":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}`, make([]byte, 8)),
		"overlap":         stFile(`{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}}`, make([]byte, 6)),
		"trailing":        stFile(`{"x":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}`, make([]byte, 5)),
		"gap":             stFile(`{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[2],"data_offsets":[4,6]}}`, make([]byte, 6)),
		"gap at start":    stFile(`{"x":{"dtype":"U8","shape":[2],"data_offsets":[2,4]}}`, make([]byte, 4)),
		"bad dtype":       stFile(`{"x":{"dtype":"PY_OBJECT","shape":[1],"data_offsets":[0,1]}}`, make([]byte, 1)),
		"negative dim":    stFile(`{"x":{"dtype":"U8","shape":[-1],"data_offsets":[0,0]}}`, nil),
		"numel overflow":  stFile(`{"x":{"dtype":"U8","shape":[1099511627776,1099511627776],"data_offsets":[0,0]}}`, nil),
		"extra field":     stFile(`{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1],"evil":1}}`, make([]byte, 1)),
		"duplicate key":   stFile(`{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}`, make([]byte, 1)),
		"not object":      stFile(`[1,2,3]`, nil),
		"truncated":       []byte{1, 2, 3},
		"negative offset": stFile(`{"x":{"dtype":"U8","shape":[1],"data_offsets":[-1,0]}}`, make([]byte, 1)),
	}
	for name, f := range cases {
		if err := parse(t, f); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func manifest(t *testing.T, shards ...ManifestShard) []byte {
	var n uint64
	for _, s := range shards {
		n += s.NumSamples
	}
	b, _ := json.Marshal(Manifest{FormatVersion: 1, NumSamples: n,
		Tensors: []ManifestTensor{{Name: "x", DType: "uint8", Shape: []int64{int64(n), 2}}}, Shards: shards})
	return b
}

func TestManifestCorpus(t *testing.T) {
	good := ManifestShard{File: "shard-00000.safetensors", SHA256: strings.Repeat("a", 64), SizeBytes: 100, NumSamples: 2}
	if _, err := ParseManifest(manifest(t, good), 1<<40); err != nil {
		t.Fatal(err)
	}
	bad := map[string][]byte{
		"path traversal file": manifest(t, ManifestShard{File: "../../etc/passwd", SHA256: good.SHA256, SizeBytes: 100, NumSamples: 2}),
		"slash in file":       manifest(t, ManifestShard{File: "a/shard-00000.safetensors", SHA256: good.SHA256, SizeBytes: 100, NumSamples: 2}),
		"bad sha":             manifest(t, ManifestShard{File: good.File, SHA256: "xyz", SizeBytes: 100, NumSamples: 2}),
		"unknown field":       []byte(`{"format_version":1,"num_samples":0,"tensors":[],"shards":[],"evil":1}`),
		"bad tensor name":     []byte(`{"format_version":1,"num_samples":1,"tensors":[{"name":"../x","dtype":"uint8","shape":[1]}],"shards":[{"file":"shard-00000.safetensors","sha256":"` + good.SHA256 + `","size_bytes":100,"num_samples":1}]}`),
		// The shard counts wrap a uint64 sum to num_samples (GH#274).
		"count overflow": []byte(`{"format_version":1,"num_samples":1,"tensors":[{"name":"x","dtype":"uint8","shape":[1]}],"shards":[` +
			`{"file":"shard-00000.safetensors","sha256":"` + good.SHA256 + `","size_bytes":100,"num_samples":18446744073709551615},` +
			`{"file":"shard-00001.safetensors","sha256":"` + good.SHA256 + `","size_bytes":100,"num_samples":2}]}`),
		"count mismatch": []byte(`{"format_version":1,"num_samples":5,"tensors":[{"name":"x","dtype":"uint8","shape":[5]}],"shards":[{"file":"shard-00000.safetensors","sha256":"` + good.SHA256 + `","size_bytes":100,"num_samples":1}]}`),
	}
	for name, m := range bad {
		if _, err := ParseManifest(m, 1<<40); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestUploadResumeAndValidate(t *testing.T) {
	dir := t.TempDir()
	s := New(dir, 4, 1<<40, func() config.Rails { return config.Rails{} }, func(string) uint64 { return 0 })
	data := make([]byte, 6)
	shard := stFile(`{"x":{"dtype":"U8","shape":[3,2],"data_offsets":[0,6]}}  `, data)
	sum := sha256.Sum256(shard)
	m := manifest(t, ManifestShard{File: "shard-00000.safetensors", SHA256: hex.EncodeToString(sum[:]), SizeBytes: int64(len(shard)), NumSamples: 3})
	st, err := s.Begin("id1", &pb.PackBegin{Name: "toy", Manifest: m}, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	n := len(st.Shards[0].MissingChunks)
	put := func(c int) error {
		end := (c + 1) * 4
		if end > len(shard) {
			end = len(shard)
		}
		d := shard[c*4 : end]
		h := sha256.Sum256(d)
		return s.PutChunk("id1", &pb.PackChunk{PackId: st.PackId, Shard: 0, Chunk: uint32(c), Data: d, Sha256: h[:]})
	}
	if err := put(0); err != nil {
		t.Fatal(err)
	}
	// "Reconnect": Begin again reports only the remaining chunks.
	st2, err := s.Begin("id1", &pb.PackBegin{Name: "toy", Manifest: m}, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	if got := len(st2.Shards[0].MissingChunks); got != n-1 {
		t.Fatalf("resume: %d missing, want %d", got, n-1)
	}
	if _, err := s.Commit("id1", st.PackId); err == nil {
		t.Fatal("commit with missing chunks succeeded")
	}
	for c := 1; c < n; c++ {
		if err := put(c); err != nil {
			t.Fatal(err)
		}
	}
	bad := sha256.Sum256([]byte("nope"))
	if err := s.PutChunk("id1", &pb.PackChunk{PackId: st.PackId, Chunk: 0, Data: shard[:4], Sha256: bad[:]}); err == nil {
		t.Fatal("bad chunk checksum accepted")
	}
	info, err := s.Commit("id1", st.PackId)
	if err != nil {
		t.Fatal(err)
	}
	if info.NumSamples != 3 || info.Name != "toy" {
		t.Fatalf("info %+v", info)
	}
	if _, err := os.Stat(filepath.Join(dir, "id1", "blobs", hex.EncodeToString(sum[:]))); err != nil {
		t.Fatal("blob not stored content-addressed")
	}
	if len(s.List("id2")) != 0 {
		t.Fatal("dataset visible to another identity")
	}
	if _, err := s.Get("id2", st.PackId); err == nil {
		t.Fatal("cross-identity Get succeeded")
	}
}

func TestDiskRailRefusesUpload(t *testing.T) {
	dir := t.TempDir()
	s := New(dir, 4, 1<<40, func() config.Rails { return config.Rails{DiskFreeFloorPercent: 90, DiskFreeFloorBytes: 1 << 62} },
		func(string) uint64 { return 0 })
	m := manifest(t, ManifestShard{File: "shard-00000.safetensors", SHA256: strings.Repeat("a", 64), SizeBytes: 100, NumSamples: 2})
	_, err := s.Begin("id1", &pb.PackBegin{Name: "big", Manifest: m}, 1<<20)
	var se *Error
	if err == nil || !errorsAs(err, &se) || se.Code != pb.ErrorCode_ERROR_SAFETY_RAIL {
		t.Fatalf("want SAFETY_RAIL, got %v", err)
	}
}

func errorsAs(err error, target **Error) bool {
	e, ok := err.(*Error)
	if ok {
		*target = e
	}
	return ok
}

func FuzzSafetensors(f *testing.F) {
	f.Add(stFile(`{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}`, make([]byte, 8)))
	f.Fuzz(func(t *testing.T, data []byte) {
		ParseSafetensors(bytes.NewReader(data), int64(len(data)), 1<<40)
	})
}

func FuzzManifest(f *testing.F) {
	f.Add([]byte(`{"format_version":1}`))
	f.Fuzz(func(t *testing.T, data []byte) { ParseManifest(data, 1<<40) })
}

// FuzzPackBegin begins and fills uploads whose manifests list shards of any
// size, with repeated and stored contents. An accepted PackBegin stays
// within the quota, the pending uploads and the chunks it may list; its
// lists name each missing chunk once and no other; a refused one reserves
// nothing.
func FuzzPackBegin(f *testing.F) {
	f.Add([]byte{0, 1, 1, 10, 0, 1, 1, 10})
	f.Add([]byte{0, 3, 1, 10, 1, 10, 2, 200, 1, 0, 0, 0, 1, 0, 1, 0})
	f.Add([]byte{0, 1, 1, 251, 0, 1, 2, 252, 0, 2, 3, 253, 4, 253})
	// Two shards sent and committed; begun again, they are stored already.
	f.Add([]byte{0, 1, 9, 10, 7, 20, 1, 0, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1, 9, 10, 7, 20, 2, 1})
	f.Fuzz(func(t *testing.T, b []byte) {
		if len(b) > 512 {
			return
		}
		const quota, chunk = 1 << 20, 8
		next := func() int {
			if len(b) == 0 {
				return 0
			}
			v := b[0]
			b = b[1:]
			return int(v)
		}
		s := New(t.TempDir(), chunk, 1<<40, func() config.Rails { return config.Rails{} }, func(string) uint64 { return quota })
		type upload struct {
			id []byte
			m  *Manifest
		}
		var ups []upload
		content := map[string][]byte{} // sha256 -> bytes, for the shards that can be stored
		type chunkOf struct {
			sha string
			c   int
		}
		sent := map[chunkOf]bool{}
		unsure := map[string]bool{} // in a refused Commit since: the store may have dropped its chunks
		stored := func(sha string) bool {
			_, err := os.Stat(s.dir("id1", "blobs", sha))
			return err == nil
		}
		for len(b) > 0 {
			switch next() % 3 {
			case 0:
				var shards []ManifestShard
				for i := range next()%6 + 1 {
					c, v := next(), next()
					size, samples := int64(v)+9, v%4+1
					sum := sha256.Sum256([]byte{byte(c), byte(v)})
					switch {
					case v >= 250: // around the limits
						size = []int64{chunk * MaxBeginChunks, chunk*MaxBeginChunks + 1, 1 << 40, quota, quota - 2000, 1<<40 - 1}[v-250]
					case c%2 == 1: // a real file
						data := stFile(fmt.Sprintf(`{"x":{"dtype":"U8","shape":[%d,2],"data_offsets":[0,%d]}}`, samples, 2*samples),
							bytes.Repeat([]byte{byte(c)}, 2*samples))
						sum, size = sha256.Sum256(data), int64(len(data))
						content[hex.EncodeToString(sum[:])] = data
						if v%16 == 15 {
							size++ // declared wrong
						}
					}
					shards = append(shards, ManifestShard{File: fmt.Sprintf("shard-%05d.safetensors", i),
						SHA256: hex.EncodeToString(sum[:]), SizeBytes: size, NumSamples: uint64(samples)})
				}
				raw := manifest(t, shards...)
				before := s.Reserved("id1")
				st, err := s.Begin("id1", &pb.PackBegin{Name: "d", Manifest: raw}, 1<<20)
				if err != nil {
					if got := s.Reserved("id1"); got != before {
						t.Fatalf("a refused PackBegin (%v) changed what is reserved from %d to %d", err, before, got)
					}
					continue
				}
				if got := s.Reserved("id1"); got > quota {
					t.Fatalf("%d bytes reserved, the quota is %d", got, quota)
				}
				if n := s.pendingCount("id1"); n > MaxPendingUploads {
					t.Fatalf("%d uploads pending", n)
				}
				missing := make([]map[int]bool, len(shards))
				listed, last := 0, -1
				for _, ss := range st.Shards {
					if int(ss.Shard) <= last || int(ss.Shard) >= len(shards) || len(ss.MissingChunks) == 0 {
						t.Fatalf("bad shard list: %v after %d of %d", ss.Shard, last, len(shards))
					}
					last = int(ss.Shard)
					n := s.chunks(shards[last].SizeBytes)
					missing[last] = map[int]bool{}
					for i, c := range ss.MissingChunks {
						if int(c) >= n || i > 0 && c <= ss.MissingChunks[i-1] {
							t.Fatalf("shard %d of %d chunks lists chunk %d", last, n, c)
						}
						missing[last][int(c)] = true
					}
					listed += len(ss.MissingChunks)
				}
				if listed > MaxBeginChunks {
					t.Fatalf("%d chunks listed", listed)
				}
				for i, sh := range shards {
					blob := stored(sh.SHA256)
					for c := range s.chunks(sh.SizeBytes) {
						k := chunkOf{sh.SHA256, c}
						have := blob || sent[k]
						if missing[i][c] == have && !(have && !blob && unsure[sh.SHA256]) {
							t.Fatalf("shard %d chunk %d: listed as missing %v, the store has it %v", i, c, missing[i][c], have)
						}
					}
				}
				for i, sh := range shards { // what it lists is what it has from here on
					for c := range missing[i] {
						delete(sent, chunkOf{sh.SHA256, c})
					}
					delete(unsure, sh.SHA256)
				}
				m, err := ParseManifest(raw, 1<<40)
				if err != nil {
					t.Fatal(err)
				}
				ups = append(ups, upload{st.PackId, m})
			case 1: // send one shard's chunks, or all but the last
				u, shard, skip := next(), next(), next()
				if len(ups) == 0 {
					continue
				}
				up := ups[u%len(ups)]
				shard %= len(up.m.Shards)
				sh := up.m.Shards[shard]
				data := content[sh.SHA256]
				n := s.chunks(sh.SizeBytes)
				if data == nil || int64(len(data)) != sh.SizeBytes {
					continue
				}
				for c := range n {
					if skip%4 == 3 && c == n-1 {
						break
					}
					d := data[c*chunk : min((c+1)*chunk, len(data))]
					h := sha256.Sum256(d)
					if s.PutChunk("id1", &pb.PackChunk{PackId: up.id, Shard: uint32(shard), Chunk: uint32(c), Data: d, Sha256: h[:]}) == nil &&
						!stored(sh.SHA256) {
						sent[chunkOf{sh.SHA256, c}] = true
					}
				}
			case 2:
				if u := next(); len(ups) > 0 {
					_, err := s.Commit("id1", ups[u%len(ups)].id)
					for _, sh := range ups[u%len(ups)].m.Shards {
						unsure[sh.SHA256] = err != nil
						for c := 0; err == nil && c < s.chunks(sh.SizeBytes); c++ {
							delete(sent, chunkOf{sh.SHA256, c}) // a blob now
						}
					}
					if err == nil {
						for _, sh := range ups[u%len(ups)].m.Shards {
							if got, err := os.ReadFile(s.dir("id1", "blobs", sh.SHA256)); err != nil || !bytes.Equal(got, content[sh.SHA256]) {
								t.Fatalf("a committed shard is not stored as sent: %v", err)
							}
						}
					}
				}
			}
			if got := s.Reserved("id1"); got > quota {
				t.Fatalf("%d bytes reserved, the quota is %d", got, quota)
			}
		}
	})
}

// SEC_SWEEP L4: parallel uploads used to be checked one at a time against
// the quota, so N of them could reach N x quota. Pending uploads now
// reserve their full size at PackBegin.
func TestQuotaCountsPendingUploads(t *testing.T) {
	dir := t.TempDir()
	// 150 kB: one 100 kB upload and its .begin files fit, two do not.
	s := New(dir, 4, 1<<40, func() config.Rails { return config.Rails{} }, func(string) uint64 { return 150_000 })
	begin := func(name, sha string) error {
		m := manifest(t, ManifestShard{File: "shard-00000.safetensors", SHA256: sha, SizeBytes: 100_000, NumSamples: 2})
		_, err := s.Begin("id1", &pb.PackBegin{Name: name, Manifest: m}, 1<<20)
		return err
	}
	if err := begin("a", strings.Repeat("a", 64)); err != nil {
		t.Fatalf("first upload within quota: %v", err)
	}
	if err := begin("a", strings.Repeat("a", 64)); err != nil {
		t.Fatalf("resuming the same upload must not count it twice: %v", err)
	}
	err := begin("b", strings.Repeat("b", 64))
	var se *Error
	if err == nil || !errorsAs(err, &se) || se.Code != pb.ErrorCode_ERROR_QUOTA {
		t.Fatalf("second parallel upload: want QUOTA, got %v", err)
	}
	// The same shard in another manifest is stored once, so it fits.
	if err := begin("c", strings.Repeat("a", 64)); err != nil {
		t.Fatalf("shared shard counted twice: %v", err)
	}
}

// SEC_SWEEP L4: abandoned uploads are removed after UploadTTL without
// progress; live ones and their partial files stay.
func TestSweepStaleUploads(t *testing.T) {
	dir := t.TempDir()
	s := New(dir, 4, 1<<40, func() config.Rails { return config.Rails{} }, func(string) uint64 { return 0 })
	shaOld, shaNew := strings.Repeat("a", 64), strings.Repeat("b", 64)
	var ids [2][]byte
	for i, sha := range []string{shaOld, shaNew} {
		m := manifest(t, ManifestShard{File: "shard-00000.safetensors", SHA256: sha, SizeBytes: 100, NumSamples: 2})
		st, err := s.Begin("id1", &pb.PackBegin{Name: "d", Manifest: m}, 1<<20)
		if err != nil {
			t.Fatal(err)
		}
		ids[i] = st.PackId
		up := filepath.Join(dir, "id1", "uploads")
		os.WriteFile(filepath.Join(up, sha+".part"), []byte("x"), 0o600)
		os.WriteFile(filepath.Join(up, sha+".chunks"), []byte{1}, 0o600)
	}
	up := filepath.Join(dir, "id1", "uploads")
	old := time.Now().Add(-UploadTTL - time.Hour)
	os.Chtimes(filepath.Join(up, hex.EncodeToString(ids[0])+".begin"), old, old)
	os.WriteFile(filepath.Join(up, strings.Repeat("c", 64)+".part"), []byte("orphan"), 0o600)
	s.SweepStale(UploadTTL)
	exists := func(n string) bool { _, err := os.Stat(filepath.Join(up, n)); return err == nil }
	for _, n := range []string{hex.EncodeToString(ids[0]) + ".begin", shaOld + ".part", shaOld + ".chunks", strings.Repeat("c", 64) + ".part"} {
		if exists(n) {
			t.Errorf("%s survived the sweep", n)
		}
	}
	for _, n := range []string{hex.EncodeToString(ids[1]) + ".begin", shaNew + ".part", shaNew + ".chunks"} {
		if !exists(n) {
			t.Errorf("%s of a live upload was removed", n)
		}
	}
}
