// SPDX-License-Identifier: Apache-2.0

package selfupdate

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"errors"
	"fmt"
	"io"
	"strconv"
	"time"
)

// A reflopd release archive is what .goreleaser.yaml makes: one gzip member
// (compress/gzip, BestCompression) holding a tar stream of plain ustar
// headers for exactly ArchiveFiles, in that order, then zero blocks to the
// end. Every signed release has had this layout.
//
// scripts/verify-release.sh writes the archive again from the tag with
// WriteArchive and signs only if CI's archive is the same bytes. ReadArchive
// accepts nothing but this layout: tar readers disagree about extension
// headers, unusual type flags, number encodings and data after the end of
// the archive. This layout uses none of those (ADR-180).

// ArchiveFiles are the files of a release archive, in the order GoReleaser
// writes them: the documents sorted by name, then the binary.
var ArchiveFiles = []string{"CHANGELOG.md", "LICENSE", "NOTICE", "README.md", "reflopd"}

// archiveOwner is the owner and group .goreleaser.yaml gives every file.
const archiveOwner = "root"

const block = 512

// ErrArchive means the archive is not in the release layout.
var ErrArchive = errors.New("not a reflopd release archive")

func archiveErr(format string, a ...any) error {
	return fmt.Errorf("%w: %s", ErrArchive, fmt.Sprintf(format, a...))
}

// ReadArchive returns the files of a release archive by name. It refuses
// anything but the layout WriteArchive writes: a second gzip member or bytes
// after the first, a header field not in the canonical ustar form, any type
// but a regular file, a missing, extra or reordered file, and anything but
// zeros after the last file.
func ReadArchive(archive []byte) (map[string][]byte, error) {
	br := bytes.NewReader(archive)
	zr, err := gzip.NewReader(br)
	if err != nil {
		return nil, archiveErr("%v", err)
	}
	zr.Multistream(false)
	t, err := io.ReadAll(io.LimitReader(zr, maxDownload+1))
	if err != nil {
		return nil, archiveErr("%v", err)
	}
	if len(t) > maxDownload {
		return nil, archiveErr("larger than %d bytes uncompressed", maxDownload)
	}
	if br.Len() != 0 {
		return nil, archiveErr("%d bytes after the gzip stream", br.Len())
	}
	files := make(map[string][]byte, len(ArchiveFiles))
	off := 0
	for _, name := range ArchiveFiles {
		if len(t)-off < block {
			return nil, archiveErr("ends before %s", name)
		}
		size, err := readHeader(t[off:off+block], name)
		if err != nil {
			return nil, err
		}
		off += block
		end := off + size
		padded := off + (size+block-1)/block*block
		if size > len(t)-off || padded > len(t) {
			return nil, archiveErr("%s is cut short", name)
		}
		if !zero(t[end:padded]) {
			return nil, archiveErr("data in the padding after %s", name)
		}
		files[name] = t[off:end]
		off = padded
	}
	// GoReleaser ends the stream with two zero blocks; other writers pad to
	// a record. Either way nothing but zeros may follow the last file.
	if rest := t[off:]; len(rest) < 2*block || len(rest)%block != 0 || !zero(rest) {
		return nil, archiveErr("data after %s", ArchiveFiles[len(ArchiveFiles)-1])
	}
	return files, nil
}

// readHeader checks one ustar header block for the regular file name and
// returns its size.
func readHeader(h []byte, name string) (int, error) {
	field := func(lo, hi int) []byte { return h[lo:hi] }
	if !bytes.Equal(field(0, 100), padded(name, 100)) {
		return 0, archiveErr("expected %s, found a header for %q", name, cstring(field(0, 100)))
	}
	bad := func(what string) error { return archiveErr("%s: %s is not in the plain ustar form", name, what) }
	if h[156] != tar.TypeReg {
		return 0, archiveErr("%s: type %q is not a regular file", name, h[156])
	}
	if string(field(257, 265)) != "ustar\x0000" {
		return 0, bad("the format")
	}
	for _, f := range []struct {
		what   string
		lo, hi int
	}{{"mode", 100, 108}, {"uid", 108, 116}, {"gid", 116, 124}, {"mtime", 136, 148}, {"devmajor", 329, 337}, {"devminor", 337, 345}} {
		if _, ok := octal(field(f.lo, f.hi)); !ok {
			return 0, bad(f.what)
		}
	}
	size, ok := octal(field(124, 136))
	if !ok || size > maxDownload {
		return 0, bad("the size")
	}
	// The checksum is six octal digits, a NUL and a space, over the block
	// with the checksum field read as spaces.
	sum, ok := octal(field(148, 155))
	if !ok || h[155] != ' ' {
		return 0, bad("the checksum")
	}
	var want int64
	for i, b := range h {
		if i >= 148 && i < 156 {
			b = ' '
		}
		want += int64(b)
	}
	if sum != want {
		return 0, archiveErr("%s: the header checksum does not match", name)
	}
	for _, f := range []struct {
		what   string
		lo, hi int
	}{{"uname", 265, 297}, {"gname", 297, 329}} {
		if !bytes.Equal(field(f.lo, f.hi), padded(cstring(field(f.lo, f.hi)), f.hi-f.lo)) || h[f.hi-1] != 0 {
			return 0, bad(f.what)
		}
	}
	if !zero(field(157, 257)) || !zero(field(345, block)) {
		return 0, archiveErr("%s: the header has a link name or a name prefix", name)
	}
	return int(size), nil
}

// octal reads a numeric field as archive/tar writes it: octal digits to the
// last byte, which is NUL.
func octal(f []byte) (int64, bool) {
	n := len(f) - 1
	if n < 1 || f[n] != 0 {
		return 0, false
	}
	for _, c := range f[:n] {
		if c < '0' || c > '7' {
			return 0, false
		}
	}
	v, err := strconv.ParseInt(string(f[:n]), 8, 64)
	return v, err == nil
}

func padded(s string, n int) []byte {
	b := make([]byte, n)
	copy(b, s)
	if len(s) >= n {
		return nil // never equal to an n-byte field
	}
	return b
}

func cstring(f []byte) string {
	if i := bytes.IndexByte(f, 0); i >= 0 {
		return string(f[:i])
	}
	return string(f)
}

func zero(b []byte) bool {
	for _, c := range b {
		if c != 0 {
			return false
		}
	}
	return true
}

// WriteArchive writes the release archive of files (named by ArchiveFiles)
// byte for byte as .goreleaser.yaml makes it: GoReleaser's tar.gz writer
// (archive/tar headers from the file, then the `info` of .goreleaser.yaml:
// owner and group root, mode 0644 or 0755, mtime the commit date) and
// compress/gzip at BestCompression.
func WriteArchive(w io.Writer, files map[string][]byte, mtime time.Time) error {
	zw, err := gzip.NewWriterLevel(w, gzip.BestCompression)
	if err != nil {
		return err
	}
	tw := tar.NewWriter(zw)
	for _, name := range ArchiveFiles {
		b, ok := files[name]
		if !ok {
			return fmt.Errorf("no %s for the archive", name)
		}
		mode := int64(0o644)
		if name == "reflopd" {
			mode = 0o755
		}
		h := &tar.Header{Typeflag: tar.TypeReg, Name: name, Size: int64(len(b)), Mode: mode,
			Uname: archiveOwner, Gname: archiveOwner, ModTime: mtime}
		if err := tw.WriteHeader(h); err != nil {
			return err
		}
		if _, err := tw.Write(b); err != nil {
			return err
		}
	}
	if err := tw.Close(); err != nil {
		return err
	}
	return zw.Close()
}
