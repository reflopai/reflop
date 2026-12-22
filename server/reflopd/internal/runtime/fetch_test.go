// SPDX-License-Identifier: Apache-2.0

package runtime

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// A download writes no more than lock.json says, however much the server
// sends or offers.
func TestADownloadStopsAtTheLocksSize(t *testing.T) {
	var sent atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/offer" {
			w.Header().Set("Content-Length", strconv.Itoa(1<<30))
			return
		}
		chunk := make([]byte, 64<<10)
		for sent.Load() < 256<<20 {
			if _, err := w.Write(chunk); err != nil {
				return
			}
			sent.Add(int64(len(chunk)))
		}
	}))
	defer srv.Close()
	for path, want := range map[string]string{"/offer": "lock.json says 1000", "/flood": "more than the 1000 bytes"} {
		part := filepath.Join(t.TempDir(), "part")
		err := fetchOnce(context.Background(), srv.URL+path, part, 1000)
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("%s: %v", path, err)
		}
		if fi, err := os.Stat(part); err != nil || fi.Size() > 1000 {
			t.Fatalf("%s: wrote %v %v", path, fi, err)
		}
	}
	if n := sent.Load(); n > 64<<20 {
		t.Fatalf("read %d bytes of the flood", n)
	}
}

// A download goes on where it stopped, also when the server does not support
// ranges, and a part that cannot be right starts over.
func TestADownloadResumes(t *testing.T) {
	body := bytes.Repeat([]byte("0123456789"), 100)
	sum := sha256.Sum256(body)
	var ranges atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !ranges.Load() {
			r.Header.Del("Range")
			w.Write(body)
			return
		}
		http.ServeContent(w, r, "x", time.Time{}, bytes.NewReader(body))
	}))
	defer srv.Close()
	for _, on := range []bool{true, false} {
		ranges.Store(on)
		for _, have := range []int{0, 1, 999, 1000, 1001} {
			dir := t.TempDir()
			a := Artifact{File: "x", URL: srv.URL, SHA256: hex.EncodeToString(sum[:]), Size: 1000}
			if err := os.WriteFile(filepath.Join(dir, a.SHA256+".part"), append(bytes.Clone(body), 'x')[:have], 0o600); err != nil {
				t.Fatal(err)
			}
			if err := fetch(context.Background(), a, dir); err != nil {
				t.Fatalf("ranges %v, %d bytes there: %v", on, have, err)
			}
			if b, err := os.ReadFile(filepath.Join(dir, a.SHA256)); err != nil || !bytes.Equal(b, body) {
				t.Fatalf("ranges %v, %d bytes there: got %d bytes, %v", on, have, len(b), err)
			}
		}
	}
}

func TestInstallNeedsRoomAndSizes(t *testing.T) {
	dir := t.TempDir()
	a := Artifact{File: "x", SHA256: "aa", Size: 1 << 60}
	sparse := func(size int64) {
		t.Helper()
		if err := os.Truncate(filepath.Join(dir, "aa"), size); err != nil {
			t.Fatal(err)
		}
	}
	if err := roomFor([]Artifact{a}, dir); err == nil || !strings.Contains(err.Error(), "MiB free") {
		t.Fatalf("an impossible size: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "aa"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := roomFor([]Artifact{a}, dir); err == nil {
		t.Fatal("an empty file counted as the artifact")
	}
	a.Size = 1 << 43   // sparse files: more than a test machine has free
	sparse(a.Size / 4) // damaged, beside most of its replacement
	if err := os.WriteFile(filepath.Join(dir, "aa.part"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(filepath.Join(dir, "aa.part"), a.Size/4*3); err != nil {
		t.Fatal(err)
	}
	if err := roomFor([]Artifact{a}, dir); err != nil {
		t.Fatalf("a damaged artifact and a partial one: %v", err)
	}
	os.Remove(filepath.Join(dir, "aa.part"))
	sparse(a.Size)
	if err := roomFor([]Artifact{a, {File: "z", SHA256: "bb", Size: 1}}, dir); err != nil {
		t.Fatalf("an artifact already there: %v", err)
	}
	if err := roomFor([]Artifact{{File: "y"}}, dir); err == nil {
		t.Fatal("an artifact without a size was accepted")
	}
}

// The space of a damaged artifact is free again before the new one comes.
func TestADamagedArtifactGoesFirst(t *testing.T) {
	dir := t.TempDir()
	body := []byte("the artifact")
	sum := fmt.Sprintf("%x", sha256.Sum256(body))
	dst := filepath.Join(dir, sum)
	var there atomic.Bool
	there.Store(true)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, err := os.Stat(dst)
		there.Store(err == nil)
		w.Write(body)
	}))
	defer srv.Close()
	if err := os.WriteFile(dst, []byte("damaged file"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := fetch(context.Background(), Artifact{File: "x", URL: srv.URL, SHA256: sum, Size: int64(len(body))}, dir); err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(dst); there.Load() || !bytes.Equal(b, body) {
		t.Fatalf("still there during the download: %v; got %q", there.Load(), b)
	}
}

func TestInstallsTakeTurns(t *testing.T) {
	dir := t.TempDir()
	quiet := func(string, ...any) {}
	unlock, err := lockInstall(context.Background(), dir, quiet)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	if _, err := lockInstall(ctx, dir, func(string, ...any) { cancel() }); !errors.Is(err, context.Canceled) {
		t.Fatalf("a second install did not wait: %v", err)
	}
	waiting := make(chan struct{})
	go func() { <-waiting; unlock() }()
	again, err := lockInstall(context.Background(), dir, func(string, ...any) { close(waiting) })
	if err != nil {
		t.Fatal(err)
	}
	again()
}

func TestTheLockGivesEverySize(t *testing.T) {
	l, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	for name, v := range l.Variants {
		for arch, wheels := range v.Wheels {
			for _, a := range append([]Artifact{l.python(arch)}, wheels...) {
				if a.Size < 1000 || a.Size > 4<<30 {
					t.Error(fmt.Sprintf("%s/%s %s: size %d", name, arch, a.File, a.Size))
				}
			}
		}
	}
}
