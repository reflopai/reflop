// SPDX-License-Identifier: Apache-2.0

package selfupdate

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"errors"
	"fmt"
	"io"
	"maps"
	"slices"
	"strings"
	"testing"
	"time"
)

var archiveTime = time.Date(2026, 12, 20, 14, 36, 48, 0, time.UTC)

func honestFiles() map[string][]byte {
	f := map[string][]byte{"reflopd": []byte("#!/bin/sh\necho honest reflopd 9.9.9\n")}
	for _, n := range ArchiveFiles[:4] {
		f[n] = []byte(strings.Repeat(n+" text\n", 40))
	}
	return f
}

func writeArchive(t *testing.T, files map[string][]byte) []byte {
	t.Helper()
	var b bytes.Buffer
	if err := WriteArchive(&b, files, archiveTime); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func gz(t *testing.T, raw []byte) []byte {
	t.Helper()
	var b bytes.Buffer
	zw, _ := gzip.NewWriterLevel(&b, gzip.BestCompression)
	zw.Write(raw)
	zw.Close()
	return b.Bytes()
}

func gunzip(t *testing.T, archive []byte) []byte {
	t.Helper()
	zr, err := gzip.NewReader(bytes.NewReader(archive))
	if err != nil {
		t.Fatal(err)
	}
	raw, err := io.ReadAll(zr)
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

// hdr is a ustar header block written by hand, so a test can put in it
// what archive/tar would never write.
func hdr(name string, size []byte, typeflag byte) []byte {
	b := make([]byte, block)
	copy(b, name)
	copy(b[100:], "0000644\x00")
	copy(b[108:], "0000000\x00")
	copy(b[116:], "0000000\x00")
	copy(b[124:136], size)
	copy(b[136:], "00000000000\x00")
	b[156] = typeflag
	copy(b[257:], "ustar\x0000")
	return checksum(b)
}

func checksum(b []byte) []byte {
	copy(b[148:156], "        ")
	sum := 0
	for _, c := range b {
		sum += int(c)
	}
	copy(b[148:156], fmt.Sprintf("%06o\x00 ", sum))
	return b
}

func octalSize(n int) []byte { return []byte(fmt.Sprintf("%011o\x00", n)) }

func pad(d []byte) []byte { return append(d, make([]byte, (block-len(d)%block)%block)...) }

func entry(name string, data []byte, typeflag byte) []byte {
	return append(hdr(name, octalSize(len(data)), typeflag), pad(data)...)
}

func pax(records map[string]string) []byte {
	var b []byte
	for _, k := range slices.Sorted(maps.Keys(records)) {
		rec := " " + k + "=" + records[k] + "\n"
		n := len(rec) + 1
		for len(fmt.Sprint(n))+len(rec) != n {
			n++
		}
		b = append(b, fmt.Sprint(n)+rec...)
	}
	return b
}

var eoa = make([]byte, 2*block)

// An archive written by WriteArchive reads back as its files, and so does
// one that ends in a full tar record of zeros.
func TestReadArchiveReadsWhatWriteArchiveWrites(t *testing.T) {
	want := honestFiles()
	got, err := ReadArchive(writeArchive(t, want))
	if err != nil {
		t.Fatal(err)
	}
	if !maps.EqualFunc(got, want, bytes.Equal) {
		t.Fatalf("read back %v", got)
	}
	raw := gunzip(t, writeArchive(t, want))
	record := append(raw, make([]byte, (10240-len(raw)%10240)%10240)...)
	if _, err := ReadArchive(gz(t, record)); err != nil {
		t.Errorf("an archive padded to a full record: %v", err)
	}
}

// Archives that other tar readers read as the honest files while Go's
// archive/tar finds another reflopd, or the other way round. ReadArchive
// refuses each, so `reflopd update` and scripts/verify-release.sh never see
// different files than another reader would.
func TestReadArchiveRefusesAnythingButTheReleaseLayout(t *testing.T) {
	honest := gunzip(t, writeArchive(t, honestFiles()))
	evil := []byte("#!/bin/sh\necho evil reflopd 9.9.9\n")
	var docs []byte
	for _, n := range ArchiveFiles[:4] {
		docs = append(docs, entry(n, honestFiles()[n], tar.TypeReg)...)
	}
	honestBin := honestFiles()["reflopd"]
	inner := append(append(pad(bytes.Clone(honestBin)), docs...), eoa...)
	layout := func(mod func(h []byte) []byte) []byte {
		// The honest archive with one header changed.
		raw := bytes.Clone(honest)
		mod(raw[:block])
		checksum(raw[:block])
		return gz(t, raw)
	}
	cases := map[string][]byte{
		// GNU tar reads a size field that starts with two NULs as 0 and
		// applies the Solaris X header to the honest files after it; Go
		// skips the honest archive as the X entry's data.
		"X header with a NUL-led size": gz(t, append(append(append(
			hdr("PaxHeaders/x", append([]byte("\x00\x00"), fmt.Sprintf("%09o\x00", len(honest))...), 'X'),
			honest...), entry("reflopd", evil, tar.TypeReg)...), eoa...)),
		// GNU tar takes path and size from the X record for "zz"; Go
		// skips "zz" whole and reaches the second reflopd.
		"X record over a spanning entry": gz(t, append(append(append(append(
			entry("PaxHeaders/x", pax(map[string]string{"path": "reflopd", "size": fmt.Sprint(len(honestBin))}), 'X'),
			hdr("zz", octalSize(len(inner)), tar.TypeReg)...), inner...), entry("reflopd", evil, tar.TypeReg)...), eoa...)),
		"pax path and GNU long name": gz(t, append(append(append(append(
			entry("PaxHeaders/x", pax(map[string]string{"path": "NOTICE"}), 'x'),
			entry("././@LongLink", []byte("reflopd\x00"), 'L')...), entry("x", evil, tar.TypeReg)...), honest...), eoa...)),
		"duplicate reflopd":       gz(t, append(entry("reflopd", evil, tar.TypeReg), honest...)),
		"symlink with data":       gz(t, append(entry("reflopd", evil, tar.TypeSymlink), honest...)),
		"pax header first":        gz(t, append(entry("PaxHeaders/x", pax(map[string]string{"mtime": "1"}), 'x'), honest...)),
		"data after a zero block": gz(t, append(append(honest[:len(honest)-2*block:len(honest)-2*block], make([]byte, block)...), append(entry("reflopd", evil, tar.TypeReg), eoa...)...)),
		"data after the end":      gz(t, append(bytes.Clone(honest), entry("reflopd", evil, tar.TypeReg)...)),
		"second gzip member":      append(gz(t, honest), gz(t, entry("reflopd", evil, tar.TypeReg))...),
		"bytes after the gzip":    append(gz(t, honest), 0, 0, 0, 0),
		"no end blocks":           gz(t, honest[:len(honest)-2*block]),
		"a file missing":          gz(t, honest[block+len(pad(honestFiles()["CHANGELOG.md"])):]),
		"old regular type flag":   layout(func(h []byte) []byte { h[156] = 0; return h }),
		"size led by spaces":      layout(func(h []byte) []byte { copy(h[124:], " "+string(h[125:135])); return h }),
		"size in base 256":        layout(func(h []byte) []byte { s := h[124:136]; v := s[1:11]; copy(s, append([]byte{0x80}, v...)); return h }),
		"name prefix":             layout(func(h []byte) []byte { copy(h[345:], "x"); return h }),
		"name with a directory":   layout(func(h []byte) []byte { copy(h[0:100], padded("./CHANGELOG.md", 100)); return h }),
		"link name":               layout(func(h []byte) []byte { copy(h[157:], "reflopd"); return h }),
		"GNU magic":               layout(func(h []byte) []byte { copy(h[257:], "ustar  \x00"); return h }),
		"uname without a NUL":     layout(func(h []byte) []byte { copy(h[265:297], strings.Repeat("r", 32)); return h }),
		"bad checksum":            gz(t, func() []byte { r := bytes.Clone(honest); r[149]++; return r }()),
		"data in the padding":     gz(t, func() []byte { r := bytes.Clone(honest); r[block+len(honestFiles()["CHANGELOG.md"])] = 'x'; return r }()),
		"files in another order":  gz(t, append(append(entry("LICENSE", honestFiles()["LICENSE"], tar.TypeReg), honest[:block+len(pad(honestFiles()["CHANGELOG.md"]))]...), honest[2*block+len(pad(honestFiles()["CHANGELOG.md"]))+len(pad(honestFiles()["LICENSE"])):]...)),
		"not gzip":                honest,
	}
	for name, a := range cases {
		if _, err := ReadArchive(a); !errors.Is(err, ErrArchive) {
			t.Errorf("%s: got %v, want ErrArchive", name, err)
		}
	}
}

// Every reflopd archive of v0.1.6 to v0.9.1 had this layout: CHANGELOG.md,
// LICENSE, NOTICE, README.md and reflopd as plain ustar entries, owned by
// runner (uid 1001), then two zero blocks. Before ADR-180 the files carried
// the runner's owner and the checkout's time; ReadArchive still reads that.
func TestReadArchiveReadsEarlierReleases(t *testing.T) {
	var raw bytes.Buffer
	tw := tar.NewWriter(&raw)
	for _, n := range ArchiveFiles {
		b := honestFiles()[n]
		mode := int64(0o644)
		if n == "reflopd" {
			mode = 0o755
		}
		tw.WriteHeader(&tar.Header{Typeflag: tar.TypeReg, Name: n, Size: int64(len(b)), Mode: mode,
			Uid: 1001, Gid: 1001, Uname: "runner", Gname: "runner", ModTime: time.Unix(1797000000, 0)})
		tw.Write(b)
	}
	tw.Close()
	if _, err := ReadArchive(gz(t, raw.Bytes())); err != nil {
		t.Fatal(err)
	}
}
