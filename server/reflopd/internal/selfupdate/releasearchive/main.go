// SPDX-License-Identifier: Apache-2.0

// Command releasearchive reads and writes reflopd release archives with the
// code `reflopd update` uses (selfupdate.ReadArchive, WriteArchive), for
// scripts/verify-release.sh:
//
//	releasearchive read ARCHIVE DIR
//	    check that ARCHIVE is in the release layout and put its files in DIR
//	releasearchive write ARCHIVE DATE BINARY DOCDIR
//	    write the archive .goreleaser.yaml makes of BINARY and the documents
//	    in DOCDIR, with DATE (RFC 3339, the commit date) as every file's mtime
package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/reflopai/reflop/server/reflopd/internal/selfupdate"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "releasearchive:", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	switch {
	case len(args) == 3 && args[0] == "read":
		b, err := os.ReadFile(args[1])
		if err != nil {
			return err
		}
		files, err := selfupdate.ReadArchive(b)
		if err != nil {
			return err
		}
		for _, name := range selfupdate.ArchiveFiles {
			if err := os.WriteFile(filepath.Join(args[2], name), files[name], 0o644); err != nil {
				return err
			}
		}
		return nil
	case len(args) == 5 && args[0] == "write":
		mtime, err := time.Parse(time.RFC3339, args[2])
		if err != nil {
			return err
		}
		files := map[string][]byte{}
		for _, name := range selfupdate.ArchiveFiles {
			p := filepath.Join(args[4], name)
			if name == "reflopd" {
				p = args[3]
			}
			if files[name], err = os.ReadFile(p); err != nil {
				return err
			}
		}
		var buf bytes.Buffer
		if err := selfupdate.WriteArchive(&buf, files, mtime); err != nil {
			return err
		}
		return os.WriteFile(args[1], buf.Bytes(), 0o644)
	}
	return fmt.Errorf("usage: releasearchive read ARCHIVE DIR | write ARCHIVE DATE BINARY DOCDIR")
}
