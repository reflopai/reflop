// SPDX-License-Identifier: Apache-2.0

// Package audit keeps an append-only, per-identity log of what Guests did
// (PLAN.md §9.9): registrations, executes, transfers, validation failures,
// rail hits and kills. It never records tensor contents.
package audit

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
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

	// Bounds (ADR-187). Guest records are rate-limited per identity, and
	// none but the Owner's and the rails' are written while the disk is
	// under its floor; what is dropped is counted in audit_dropped records.
	floor      func() bool // nil: no disk floor (tests)
	floorAt    time.Time
	floorBelow bool
	buckets    map[string]*bucket
	dropped    map[string]*drops
	now        func() time.Time
	flushMu    sync.Mutex // one Flush at a time, so shutdown's waits for the monitor's
	closed     bool
}

// errClosed is Write's error after Close: nothing is written then.
var errClosed = errors.New("audit log closed")

// ErrDropped is Write's error for a record the bounds left out (counted in
// audit_dropped): a caller that must see its record written, once, tries
// again later.
var ErrDropped = errors.New("audit record dropped: over the identity's rate or under the disk floor")

// Limits on what one identity's records may take (ADR-187).
const (
	// MaxRecordBytes is the largest record written: longer string fields
	// are cut, and a record still too large keeps only its event.
	MaxRecordBytes = 16 << 10
	// maxField is where a long string field is cut.
	maxField = 2000
	// RecordRate and RecordBurst bound the records of one identity's
	// limited events (records per second, and how many may come at once).
	RecordRate  = 200
	RecordBurst = 2000
	// DropSummaryEvery is how often an identity's dropped records are
	// summed up in one audit_dropped record while they are being dropped.
	DropSummaryEvery = time.Minute
	// maxLine is the longest line the reader takes; a longer one (written
	// before these bounds) is skipped.
	maxLine = 1 << 20
)

// unlimited are the events written whatever the rate: the Owner's own
// actions, the rails', and session ends and checkpoints, which are bounded
// by sessions. usageEvents are not rate-limited either, so the usage ledger
// stays rebuildable (executes cost worker time; disconnects are bounded by
// connections); they stop only under the disk floor.
var unlimited = map[string]bool{
	"rail_hit": true, "killed": true, "watchdog": true, "session_end": true, "session_evicted": true,
	"paired": true, "guest_unpaired": true, "allowances_changed": true, "pause": true, "resume": true,
	"resumed": true, "suspended": true, "yield": true, "frozen": true, "session_recovered": true,
	"checkpoint_saved": true, "checkpoint_persisted": true, "checkpoint_not_persisted": true,
	"checkpoint_deleted": true, "checkpoint_skipped": true, "checkpoint_ram_dropped": true,
	"audit_dropped": true,
}

// usageEvents are the records the usage ledger is rebuilt from, besides
// session_end: session_open (sessions, their device, their start), execute
// and disconnect.
var usageEvents = map[string]bool{"execute": true, "disconnect": true, "session_open": true}

// underFloorKept are the events still written while the disk is under its
// floor: what the Owner must be able to see then.
var underFloorKept = map[string]bool{
	"rail_hit": true, "killed": true, "watchdog": true, "session_end": true, "session_evicted": true,
	"paired": true, "guest_unpaired": true, "allowances_changed": true, "pause": true, "resume": true,
	"audit_dropped": true,
}

type bucket struct {
	tokens float64
	at     time.Time
}

type drops struct {
	name   string
	since  time.Time
	count  int
	events map[string]int
	floor  int // of count, dropped under the disk floor
}

// Open opens the audit directory.
func Open(dir string, retentionDays int) (*Log, error) {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	l := &Log{dir: dir, retention: retentionDays, buckets: map[string]*bucket{}, dropped: map[string]*drops{},
		now: time.Now}
	l.prune()
	return l, nil
}

// SetFloor gives the log the disk floor to keep: below reports whether the
// audit directory's filesystem is under it. It is read at most once a
// second.
func (l *Log) SetFloor(below func() bool) {
	l.mu.Lock()
	l.floor, l.floorAt = below, time.Time{}
	l.mu.Unlock()
}

// admit decides whether r is written, under l.mu. Records without an
// identity id (the Owner's, before authentication) are not limited.
func (l *Log) admit(r Record) bool {
	if r.ID == "" {
		return true
	}
	now := l.now()
	if l.floor != nil && now.Sub(l.floorAt) >= time.Second {
		l.floorBelow, l.floorAt = l.floor(), now
	}
	if l.floorBelow && !underFloorKept[r.Event] {
		l.drop(r, now, true)
		return false
	}
	if unlimited[r.Event] || usageEvents[r.Event] {
		return true
	}
	b := l.buckets[r.ID]
	if b == nil {
		b = &bucket{tokens: RecordBurst, at: now}
		l.buckets[r.ID] = b
	}
	b.tokens = min(RecordBurst, b.tokens+now.Sub(b.at).Seconds()*RecordRate)
	b.at = now
	if b.tokens < 1 {
		l.drop(r, now, false)
		return false
	}
	b.tokens--
	return true
}

func (l *Log) drop(r Record, now time.Time, floor bool) {
	d := l.dropped[r.ID]
	if d == nil {
		d = &drops{name: r.Identity, since: now, events: map[string]int{}}
		l.dropped[r.ID] = d
	}
	d.count++
	if floor {
		d.floor++
	}
	if len(d.events) < 64 || d.events[r.Event] > 0 {
		d.events[r.Event]++
	}
}

// Flush writes an audit_dropped record for each identity whose records
// have been dropped for DropSummaryEvery, or for any with drops when all
// is set (shutdown). reflopd calls it every monitor tick.
func (l *Log) Flush(all bool) {
	if l == nil {
		return
	}
	l.flushMu.Lock()
	defer l.flushMu.Unlock()
	l.mu.Lock()
	now := l.now()
	taken := map[string]*drops{}
	for id, d := range l.dropped {
		if all || now.Sub(d.since) >= DropSummaryEvery {
			taken[id] = d
			delete(l.dropped, id)
		}
	}
	l.mu.Unlock()
	for id, d := range taken {
		err := l.Write(Record{Time: now.UTC(), Identity: d.name, ID: id, Event: "audit_dropped",
			Fields: map[string]any{"count": d.count, "under_disk_floor": d.floor, "events": d.events,
				"since": d.since.UTC()}})
		if err != nil {
			l.mu.Lock()
			l.restore(id, d) // counted again in the next summary
			l.mu.Unlock()
		}
	}
}

// restore merges counts whose summary was not written back into l.dropped.
func (l *Log) restore(id string, d *drops) {
	cur := l.dropped[id]
	if cur == nil {
		l.dropped[id] = d
		return
	}
	if d.since.Before(cur.since) {
		cur.since = d.since
	}
	cur.count += d.count
	cur.floor += d.floor
	for ev, n := range d.events {
		if len(cur.events) < 64 || cur.events[ev] > 0 {
			cur.events[ev] += n
		}
	}
}

// bound makes r's encoding at most MaxRecordBytes: long string fields are
// cut to maxField bytes, and if that is not enough only the event, the
// identity and the size it had are kept.
func bound(r Record, b []byte) []byte {
	if len(b) <= MaxRecordBytes {
		return b
	}
	n := len(b)
	f := map[string]any{}
	for k, v := range r.Fields {
		if s, ok := v.(string); ok && len(s) > maxField {
			n := maxField
			for n > 0 && !utf8.RuneStart(s[n]) {
				n-- // a UTF-8 character boundary
			}
			v = s[:n] + "…(cut)"
		}
		f[k] = v
	}
	r.Fields = f
	if c, err := json.Marshal(r); err == nil && len(c) <= MaxRecordBytes {
		return c
	}
	r.Fields = map[string]any{"cut": true, "bytes": n}
	c, _ := json.Marshal(r)
	return c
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
	b = bound(r, b)
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed {
		return errClosed
	}
	if !l.admit(r) {
		return ErrDropped
	}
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

// Close closes the current file; later writes are refused. Call
// Flush(true) first to write what is still counted.
func (l *Log) Close() {
	l.flushMu.Lock() // a Flush in progress finishes first
	defer l.flushMu.Unlock()
	l.mu.Lock()
	defer l.mu.Unlock()
	l.closed = true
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
		// Lines over maxLine (records written before ADR-187 had no size
		// bound) are skipped, not an error: one such line must not hide the
		// rest of the day.
		br := bufio.NewReaderSize(f, 64<<10)
		for {
			line, long, err := readLine(br, maxLine)
			if !long && len(line) > 0 {
				var r Record
				if json.Unmarshal(line, &r) == nil && !r.Time.Before(since) {
					fn(r)
				}
			}
			if err == io.EOF {
				break
			}
			if err != nil {
				errs = append(errs, fmt.Errorf("reading %s: %w", f.Name(), err))
				break
			}
		}
		f.Close()
	}
	return errors.Join(errs...)
}

// readLine reads one line without its newline. A line longer than max is
// read to its end and dropped (long is set); the bytes kept never pass max.
// A read error comes back with whatever part of the line was read
// (bufio.Reader.ReadLine would drop it).
func readLine(br *bufio.Reader, max int) (line []byte, long bool, err error) {
	for {
		frag, err := br.ReadSlice('\n')
		if !long {
			if len(line)+len(frag) > max+1 { // +1: the newline
				long, line = true, nil
			} else {
				line = append(line, frag...)
			}
		}
		if err == bufio.ErrBufferFull {
			continue
		}
		return bytes.TrimRight(line, "\r\n"), long, err
	}
}
