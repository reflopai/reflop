// SPDX-License-Identifier: Apache-2.0

package runtime

import (
	"archive/tar"
	"compress/gzip"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type entry struct{ name, link, body string }

func writeTarGz(t *testing.T, path string, entries []entry) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	zw := gzip.NewWriter(f)
	tw := tar.NewWriter(zw)
	for _, e := range entries {
		h := &tar.Header{Name: e.name, Mode: 0o755}
		switch {
		case strings.HasSuffix(e.name, "/"):
			h.Typeflag = tar.TypeDir
		case e.link != "":
			h.Typeflag, h.Linkname = tar.TypeSymlink, e.link
		default:
			h.Typeflag, h.Size, h.Mode = tar.TypeReg, int64(len(e.body)), 0o644
		}
		if err := tw.WriteHeader(h); err != nil {
			t.Fatal(err)
		}
		if _, err := tw.Write([]byte(e.body)); err != nil {
			t.Fatal(err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
}

// Each symlink's target is lexically inside the tree, but the second is
// created through the first, so it really points at dst's parent, and the
// file written through it would land outside dst.
func TestUntarGzRefusesAPathThroughASymlink(t *testing.T) {
	base := t.TempDir()
	dst := filepath.Join(base, "dst")
	if err := os.Mkdir(dst, 0o700); err != nil {
		t.Fatal(err)
	}
	arc := filepath.Join(base, "a.tar.gz")
	writeTarGz(t, arc, []entry{
		{name: "a/b/"},
		{name: "a/b/l", link: ".."},
		{name: "a/b/l/m", link: "../.."},
		{name: "a/m/escaped", body: "x"},
	})
	err := untarGz(arc, dst)
	if err == nil || !strings.Contains(err.Error(), "symlink") {
		t.Fatalf("untarGz = %v, want a refusal", err)
	}
	if _, err := os.Lstat(filepath.Join(base, "escaped")); err == nil {
		t.Fatal("a file was written outside the target")
	}
	if _, err := os.Lstat(filepath.Join(dst, "a", "m")); err == nil {
		t.Fatal("a symlink was created through a symlink")
	}
}

func TestUntarGzKeepsLinksInsideTheTree(t *testing.T) {
	base := t.TempDir()
	dst := filepath.Join(base, "dst")
	if err := os.Mkdir(dst, 0o700); err != nil {
		t.Fatal(err)
	}
	arc := filepath.Join(base, "a.tar.gz")
	writeTarGz(t, arc, []entry{
		{name: "python/bin/python3.12", body: "elf"},
		{name: "python/bin/python3", link: "python3.12"},
		// A regular file over an existing link replaces the link, not its target.
		{name: "python/bin/python", link: "python3.12"},
		{name: "python/bin/python", body: "other"},
	})
	if err := untarGz(arc, dst); err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(filepath.Join(dst, "python/bin/python3")); string(b) != "elf" {
		t.Fatalf("python3 reads %q", b)
	}
	if b, _ := os.ReadFile(filepath.Join(dst, "python/bin/python3.12")); string(b) != "elf" {
		t.Fatalf("the link's target was overwritten: %q", b)
	}
	if b, _ := os.ReadFile(filepath.Join(dst, "python/bin/python")); string(b) != "other" {
		t.Fatalf("python reads %q", b)
	}
	for _, bad := range [][]entry{
		{{name: "x", link: "../y"}},
		{{name: "x", link: "/etc/passwd"}},
		{{name: "x", link: "a/../.."}},
	} {
		d := t.TempDir()
		writeTarGz(t, arc, bad)
		if err := untarGz(arc, d); err == nil {
			t.Fatalf("%v: accepted", bad)
		}
	}
}

// A run stopped between makeReadOnly and the rename leaves a read-only
// .tmp tree; the next start removes it instead of failing on it.
func TestEnsureWorkerAfterAReadOnlyLeftover(t *testing.T) {
	root := t.TempDir()
	tmp := filepath.Join(root, "workers", WorkerHash()+".tmp")
	if err := os.MkdirAll(tmp, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := copyWorker(tmp); err != nil {
		t.Fatal(err)
	}
	if err := makeReadOnly(tmp); err != nil {
		t.Fatal(err)
	}
	dir, err := EnsureWorker(root)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { Remove(dir) })
	if _, err := os.Stat(filepath.Join(dir, "READY")); err != nil {
		t.Fatal(err)
	}
}
