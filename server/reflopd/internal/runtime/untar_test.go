// SPDX-License-Identifier: Apache-2.0

package runtime

import (
	"archive/tar"
	"archive/zip"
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

func writeWheel(t *testing.T, path string, files map[string]string) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	zw := zip.NewWriter(f)
	for name, body := range files {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte(body)); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
}

// Each target is inside the tree as text, but the second goes through the
// first and up again, which is outside: refused in either order.
func TestUntarGzRefusesALinkThatClimbsThroughALink(t *testing.T) {
	for name, entries := range map[string][]entry{
		"link first": {{name: "python/deep/"}, {name: "python/deep/up", link: ".."}, {name: "python/deep/out", link: "up/../../x"}},
		"link later": {{name: "python/deep/"}, {name: "python/deep/out", link: "up/../../x"}, {name: "python/deep/up", link: ".."}},
	} {
		dir := t.TempDir()
		arc, dst := filepath.Join(dir, "p.tgz"), filepath.Join(dir, "dst")
		if err := os.Mkdir(dst, 0o755); err != nil {
			t.Fatal(err)
		}
		writeTarGz(t, arc, entries)
		if err := untarGz(arc, dst); err == nil || !strings.Contains(err.Error(), "escapes") {
			t.Fatalf("%s: %v", name, err)
		}
	}
}

// A wheel is written inside the prefix only, whatever links are there.
func TestUnzipWheelStaysInThePrefix(t *testing.T) {
	setup := func(t *testing.T) (whl, site, prefix, outside string) {
		dir := t.TempDir()
		prefix, outside = filepath.Join(dir, "python"), filepath.Join(dir, "outside")
		site = filepath.Join(prefix, "lib", "site-packages")
		for _, d := range []string{site, outside} {
			if err := os.MkdirAll(d, 0o755); err != nil {
				t.Fatal(err)
			}
		}
		return filepath.Join(dir, "w.whl"), site, prefix, outside
	}
	t.Run("a linked directory", func(t *testing.T) {
		whl, site, prefix, outside := setup(t)
		if err := os.Symlink(outside, filepath.Join(site, "pkg")); err != nil {
			t.Fatal(err)
		}
		writeWheel(t, whl, map[string]string{"pkg/x.py": "x"})
		if err := unzipWheel(whl, site, prefix); err == nil {
			t.Error("a write through a link was accepted")
		}
		if ents, _ := os.ReadDir(outside); len(ents) != 0 {
			t.Errorf("wrote outside: %v", ents)
		}
	})
	t.Run("a linked file", func(t *testing.T) {
		whl, site, prefix, outside := setup(t)
		victim := filepath.Join(outside, "f")
		if err := os.WriteFile(victim, []byte("keep"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(victim, filepath.Join(site, "x.py")); err != nil {
			t.Fatal(err)
		}
		writeWheel(t, whl, map[string]string{"x.py": "x", "w-1.data/scripts/tool": "s", "w-1.data/data/share/d": "d"})
		if err := unzipWheel(whl, site, prefix); err != nil {
			t.Fatal(err)
		}
		if b, _ := os.ReadFile(victim); string(b) != "keep" {
			t.Errorf("wrote through the link: %q", b)
		}
		for p, want := range map[string]string{"lib/site-packages/x.py": "x", "bin/tool": "s", "share/d": "d"} {
			if b, err := os.ReadFile(filepath.Join(prefix, p)); err != nil || string(b) != want {
				t.Errorf("%s: %q %v", p, b, err)
			}
		}
	})
}
