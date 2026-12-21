// SPDX-License-Identifier: Apache-2.0

package audit

import (
	"bufio"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/iotest"
	"time"
)

func events(t *testing.T, dir string) map[string]int {
	t.Helper()
	n := map[string]int{}
	if err := Scan(dir, time.Time{}, func(r Record) { n[r.Event]++ }); err != nil {
		t.Fatal(err)
	}
	return n
}

func dirBytes(dir string) int64 {
	var n int64
	ents, _ := os.ReadDir(dir)
	for _, e := range ents {
		if fi, err := e.Info(); err == nil {
			n += fi.Size()
		}
	}
	return n
}

// One record never passes MaxRecordBytes, whatever a Guest's request put in
// it, and the day stays readable.
func TestRecordSizeBound(t *testing.T) {
	dir := t.TempDir()
	l, err := Open(dir, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	l.Write(Record{Identity: "g", ID: "g", Event: "data_failed", Fields: map[string]any{"error": strings.Repeat("<", 4<<20)}})
	many := map[string]any{}
	for i := 0; i < 2000; i++ {
		many[strings.Repeat("k", 20)+string(rune('a'+i%26))+strings.Repeat("x", i%50)] = strings.Repeat("v", 100)
	}
	l.Write(Record{Identity: "g", ID: "g", Event: "request_failed", Fields: many})
	if n := dirBytes(dir); n > 2*MaxRecordBytes+1024 {
		t.Fatalf("two records took %d bytes", n)
	}
	if e := events(t, dir); e["data_failed"] != 1 || e["request_failed"] != 1 {
		t.Fatalf("records read back: %v", e)
	}
}

// A Guest's limited records stop at the rate limit; execute records, the
// rails', and records without an identity id do not. The dropped ones are
// counted in one audit_dropped record per interval.
func TestRateLimitAndDropSummary(t *testing.T) {
	dir := t.TempDir()
	l, err := Open(dir, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	now := time.Date(2026, 12, 21, 12, 0, 0, 0, time.UTC)
	l.now = func() time.Time { return now }
	for i := 0; i < RecordBurst+1000; i++ {
		l.Write(Record{Time: now, Identity: "mallory", ID: "m", Event: "request_failed"})
		l.Write(Record{Time: now, Identity: "mallory", ID: "m", Event: "execute"})
		l.Write(Record{Time: now, Identity: "mallory", ID: "m", Event: "disconnect"})
	}
	l.Write(Record{Time: now, Identity: "mallory", ID: "m", Event: "rail_hit"})
	l.Write(Record{Time: now, Identity: "alice", ID: "a", Event: "request_failed"})
	l.Write(Record{Time: now, Event: "connect"}) // before authentication: no id
	l.Flush(false)                               // too early for a summary
	e := events(t, dir)
	if e["request_failed"] != RecordBurst+1 || e["execute"] != RecordBurst+1000 || e["disconnect"] != RecordBurst+1000 || e["rail_hit"] != 1 ||
		e["connect"] != 1 || e["audit_dropped"] != 0 {
		t.Fatalf("written: %v", e)
	}
	// Tokens come back at RecordRate a second.
	now = now.Add(time.Second)
	for i := 0; i < RecordRate+50; i++ {
		l.Write(Record{Time: now, Identity: "mallory", ID: "m", Event: "request_failed"})
	}
	now = now.Add(DropSummaryEvery)
	l.Flush(false)
	var got []Record
	Scan(dir, time.Time{}, func(r Record) {
		if r.Event == "audit_dropped" {
			got = append(got, r)
		}
	})
	if len(got) != 1 || got[0].ID != "m" || got[0].Fields["count"].(float64) != 1050 {
		t.Fatalf("audit_dropped: %+v", got)
	}
	l.Flush(false)
	if e := events(t, dir); e["audit_dropped"] != 1 {
		t.Fatalf("a second summary with nothing dropped: %v", e)
	}
}

// Under the disk floor only what the Owner must see is written.
func TestDiskFloor(t *testing.T) {
	dir := t.TempDir()
	l, err := Open(dir, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	below := true
	l.SetFloor(func() bool { return below })
	for _, ev := range []string{"request_failed", "execute", "register", "rail_hit", "killed"} {
		l.Write(Record{Identity: "g", ID: "g", Event: ev})
	}
	l.Write(Record{Event: "pause"})
	l.Flush(true)
	e := events(t, dir)
	if e["request_failed"]+e["execute"]+e["register"] != 0 || e["rail_hit"] != 1 || e["killed"] != 1 ||
		e["pause"] != 1 || e["audit_dropped"] != 1 {
		t.Fatalf("under the floor: %v", e)
	}
}

// A line too long to read (written before the size bound) is skipped; the
// records around it are read and the scan reports no error.
func TestScanSkipsAnOverlongLine(t *testing.T) {
	dir := t.TempDir()
	day := time.Now().UTC().Format("2006-01-02")
	rec := `{"time":"` + time.Now().UTC().Format(time.RFC3339Nano) + `","identity":"g","event":"%s"}`
	body := strings.Replace(rec, "%s", "before", 1) + "\n" + `{"x":"` + strings.Repeat("<", 5<<20) + `"}` + "\n" +
		strings.Replace(rec, "%s", "after", 1) + "\n"
	if err := os.WriteFile(filepath.Join(dir, day+".jsonl"), []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	if e := events(t, dir); e["before"] != 1 || e["after"] != 1 {
		t.Fatalf("records around a long line: %v", e)
	}
}

// A summary that cannot be written keeps its counts for the next one, and
// nothing is written after Close.
func TestDropCountsSurviveAFailedSummary(t *testing.T) {
	dir := t.TempDir()
	l, err := Open(dir, 0)
	if err != nil {
		t.Fatal(err)
	}
	l.SetFloor(func() bool { return true })
	l.Write(Record{Identity: "g", ID: "g", Event: "request_failed"})
	l.Close()
	if err := l.Write(Record{Event: "pause"}); err == nil {
		t.Fatal("a write after Close succeeded")
	}
	l.Flush(true) // fails: closed
	l.mu.Lock()
	d := l.dropped["g"]
	l.mu.Unlock()
	if d == nil || d.count != 1 {
		t.Fatalf("counts after a failed summary: %+v", d)
	}
}

// A dropped record is ErrDropped, not success, so a caller that must log
// once can try again; session_open is kept like the other usage records.
func TestDroppedIsAnError(t *testing.T) {
	l, err := Open(t.TempDir(), 0)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	now := time.Now()
	l.now = func() time.Time { return now }
	for i := 0; i < RecordBurst; i++ {
		l.Write(Record{Time: now, Identity: "g", ID: "g", Event: "request_failed"})
	}
	if err := l.Write(Record{Time: now, Identity: "g", ID: "g", Event: "allowance_used"}); !errors.Is(err, ErrDropped) {
		t.Fatalf("an over-the-rate record: %v, want ErrDropped", err)
	}
	if err := l.Write(Record{Time: now, Identity: "g", ID: "g", Event: "session_open"}); err != nil {
		t.Fatalf("session_open over the rate: %v (the usage rebuild needs it)", err)
	}
}

// A read error in the middle of a line reaches the scan's caller.
func TestReadLineKeepsTheError(t *testing.T) {
	boom := errors.New("boom")
	br := bufio.NewReader(io.MultiReader(strings.NewReader(`{"partial`), iotest.ErrReader(boom)))
	line, long, err := readLine(br, maxLine)
	if !errors.Is(err, boom) || long || string(line) != `{"partial` {
		t.Fatalf("readLine = %q %v %v", line, long, err)
	}
}
