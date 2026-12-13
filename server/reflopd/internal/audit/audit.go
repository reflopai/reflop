// SPDX-License-Identifier: Apache-2.0

// Package audit keeps an append-only, per-identity log of what Guests did
// (PLAN.md §9.9): registrations, executes, transfers, validation failures,
// rail hits and kills. It never records tensor contents.
package audit

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// Record is one audit entry.
type Record struct {
	Time     time.Time      `json:"time"`
	Identity string         `json:"identity"` // name
	ID       string         `json:"id,omitempty"`
	Session  string         `json:"session,omitempty"`
	Event    string         `json:"event"`
	Fields   map[string]any `json:"fields,omitempty"`
}

// Log writes records to <dir>/<YYYY-MM-DD>.jsonl (mode 0600).
type Log struct {
	mu        sync.Mutex
	dir       string
	day       string
	f         *os.File
	retention int
}

// Open opens the audit directory.
func Open(dir string, retentionDays int) (*Log, error) {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	l := &Log{dir: dir, retention: retentionDays}
	l.prune()
	return l, nil
}

// Write appends a record; errors are swallowed (auditing must not stop
// service) but reported via the returned error for tests.
func (l *Log) Write(r Record) error {
	if l == nil {
		return nil
	}
	if r.Time.IsZero() {
		r.Time = time.Now().UTC()
	}
	b, err := json.Marshal(r)
	if err != nil {
		return err
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	day := r.Time.Format("2006-01-02")
	if l.f == nil || day != l.day {
		if l.f != nil {
			l.f.Close()
		}
		f, err := os.OpenFile(filepath.Join(l.dir, day+".jsonl"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
		if err != nil {
			return err
		}
		l.f, l.day = f, day
		go l.prune()
	}
	_, err = l.f.Write(append(b, '\n'))
	return err
}

// Close closes the current file.
func (l *Log) Close() {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.f != nil {
		l.f.Close()
		l.f = nil
	}
}

func (l *Log) prune() {
	if l.retention <= 0 {
		return
	}
	cutoff := time.Now().UTC().AddDate(0, 0, -l.retention).Format("2006-01-02")
	ents, _ := os.ReadDir(l.dir)
	for _, e := range ents {
		n := e.Name()
		if strings.HasSuffix(n, ".jsonl") && strings.TrimSuffix(n, ".jsonl") < cutoff {
			os.Remove(filepath.Join(l.dir, n))
		}
	}
}

// Query reads records, newest last, optionally for one identity name.
func Query(dir, identity string, since time.Time, limit int) ([]Record, error) {
	return QueryFunc(dir, func(r Record) bool { return identity == "" || r.Identity == identity }, since, limit)
}

// QueryFunc reads the records match accepts, newest last: the last limit
// of them when limit > 0.
func QueryFunc(dir string, match func(Record) bool, since time.Time, limit int) ([]Record, error) {
	var out []Record
	err := Scan(dir, since, func(r Record) {
		if match(r) {
			out = append(out, r)
		}
	})
	if err != nil {
		return nil, err
	}
	if limit > 0 && len(out) > limit {
		out = out[len(out)-limit:]
	}
	return out, nil
}

// Scan streams every record at or after since, oldest first. A day file
// it cannot open or read to the end does not stop the scan, but is in the
// error it returns, so a caller can tell a partial scan from a full one.
// A file retention removes meanwhile is skipped.
func Scan(dir string, since time.Time, fn func(Record)) error {
	ents, err := os.ReadDir(dir)
	if err != nil {
		return err
	}
	var files []string
	for _, e := range ents {
		if strings.HasSuffix(e.Name(), ".jsonl") && e.Name() >= since.UTC().Format("2006-01-02") {
			files = append(files, e.Name())
		}
	}
	sort.Strings(files)
	var errs []error
	for _, fn2 := range files {
		f, err := os.Open(filepath.Join(dir, fn2))
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			errs = append(errs, err)
			continue
		}
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 64<<10), 4<<20)
		for sc.Scan() {
			var r Record
			if json.Unmarshal(sc.Bytes(), &r) != nil || r.Time.Before(since) {
				continue
			}
			fn(r)
		}
		if err := sc.Err(); err != nil {
			errs = append(errs, fmt.Errorf("reading %s: %w", f.Name(), err))
		}
		f.Close()
	}
	return errors.Join(errs...)
}
