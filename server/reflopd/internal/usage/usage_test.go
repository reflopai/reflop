// SPDX-License-Identifier: Apache-2.0

package usage

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/reflopai/reflop/server/reflopd/internal/audit"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
)

const (
	aliceID = "a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1"
	bobID   = "b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0"
	carolID = "c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0"
)

func writeLog(t *testing.T, dir string, base time.Time) {
	t.Helper()
	l, err := audit.Open(dir, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	at := func(m int) time.Time { return base.Add(time.Duration(m) * time.Minute) }
	for _, r := range []audit.Record{
		{Time: at(0), Identity: "alice", ID: aliceID, Session: "s1", Event: "session_open", Fields: map[string]any{"device": "cuda:0"}},
		{Time: at(1), Identity: "alice", ID: aliceID, Session: "s1", Event: "execute", Fields: map[string]any{"us": 2000, "flops": 1e9, "peak": 100}},
		{Time: at(2), Identity: "alice", ID: aliceID, Session: "s1", Event: "execute", Fields: map[string]any{"us": 3000, "flops": 2e9, "peak": 50}},
		{Time: at(10), Identity: "alice", ID: aliceID, Session: "s1", Event: "session_end", Fields: map[string]any{"reason": "closed"}},
		{Time: at(11), Identity: "alice", ID: aliceID, Event: "disconnect", Fields: map[string]any{"bytes_up": 10, "bytes_down": 20}},
		{Time: at(20), Identity: "bob", ID: bobID, Session: "s2", Event: "session_open", Fields: map[string]any{"device": "cpu"}},
		{Time: at(21), Identity: "bob", ID: bobID, Session: "s2", Event: "execute", Fields: map[string]any{"us": 7000, "flops": 5e9, "peak": 9}},
		{Time: at(21), Identity: "carol", ID: carolID, Event: "connect"},
	} {
		if err := l.Write(r); err != nil {
			t.Fatal(err)
		}
	}
}

func members(ids ...auth.Identity) Members {
	return func() ([]auth.Identity, error) { return ids, nil }
}

var (
	alice = auth.Identity{ID: aliceID, Name: "alice"}
	bob   = auth.Identity{ID: bobID, Name: "bob"}
)

func TestFromAudit(t *testing.T) {
	dir := t.TempDir()
	base := time.Now().UTC().Add(-time.Hour).Truncate(time.Second)
	writeLog(t, dir, base)

	rep, err := FromAudit(dir, time.Time{}, base.Add(30*time.Minute))
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := rep.Identities[carolID]; ok {
		t.Fatal("an identity that used nothing should not be listed")
	}
	a := rep.Identities[aliceID]
	if a.Name != "alice" || a.Executes != 2 || a.DeviceUs != 5000 || a.FLOPs != 3e9 || a.PeakMemory != 100 || a.Sessions != 1 ||
		a.SessionUs != uint64((10*time.Minute).Microseconds()) || a.BytesUp != 10 || a.BytesDown != 20 ||
		a.ByDevice["cuda:0"] != 5000 {
		t.Fatalf("alice: %+v", a)
	}
	// bob's session is still open: it counts up to `until`.
	if b := rep.Identities[bobID]; b.DeviceUs != 7000 || b.SessionUs != uint64((10*time.Minute).Microseconds()) {
		t.Fatalf("bob: %+v", b)
	}
	if !rep.Since.Equal(base) {
		t.Fatalf("since = %v, want first record %v", rep.Since, base)
	}

	// A window starting mid-session counts the session from the window start.
	rep, err = FromAudit(dir, base.Add(90*time.Second), base.Add(30*time.Minute))
	if err != nil {
		t.Fatal(err)
	}
	if a := rep.Identities[aliceID]; a.Executes != 1 || a.DeviceUs != 3000 || a.Sessions != 0 ||
		a.SessionUs != uint64((10*time.Minute-90*time.Second).Microseconds()) {
		t.Fatalf("windowed alice: %+v", a)
	}
}

func TestLedgerBackfillAndPersist(t *testing.T) {
	dir := t.TempDir()
	base := time.Now().UTC().Add(-time.Hour).Truncate(time.Second)
	writeLog(t, filepath.Join(dir, "audit"), base)
	path := filepath.Join(dir, "usage.json")

	l, err := Open(path, filepath.Join(dir, "audit"), members(alice, bob))
	if err != nil {
		t.Fatal(err)
	}
	snap := l.Snapshot()
	if snap.Identities[aliceID].DeviceUs != 5000 {
		t.Fatalf("backfill missed alice: %+v", snap.Identities[aliceID])
	}
	// bob's session never ended in the log (its daemon died): not held time.
	if b := snap.Identities[bobID]; b.DeviceUs != 7000 || b.SessionUs != 0 {
		t.Fatalf("backfilled bob: %+v", b)
	}

	l.SessionOpen(bobID, "bob")
	l.Execute(bobID, "bob", "cuda:0", 1000, 4e12, 2048)
	l.SessionEnd(bobID, "bob", 3*time.Second)
	l.Transfer(bobID, "bob", 5, 6)
	if err := l.Save(); err != nil {
		t.Fatal(err)
	}

	// Reopening reads the ledger, not the audit log again.
	l2, err := Open(path, filepath.Join(dir, "audit"), members(alice, bob))
	if err != nil {
		t.Fatal(err)
	}
	b := l2.Snapshot().Identities[bobID]
	if b.Name != "bob" || b.Executes != 2 || b.DeviceUs != 8000 || b.FLOPs != 4e12+5e9 || b.Sessions != 2 || b.SessionUs != 3e6 ||
		b.BytesUp != 5 || b.BytesDown != 6 || b.ByDevice["cuda:0"] != 1000 || b.ByDevice["cpu"] != 7000 || b.PeakMemory != 2048 {
		t.Fatalf("persisted bob: %+v", b)
	}
	if !l2.Snapshot().Since.Equal(base) {
		t.Fatalf("since not persisted: %v", l2.Snapshot().Since)
	}
}

// ADR-101: a deleted identity's usage is forgotten, in the daemon's ledger
// and its file, and a connection or session that ends afterwards does not
// bring it back. The audit log is not touched.
func TestLedgerForgetsDeletedIdentities(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "usage.json")
	ids := []auth.Identity{alice, bob}
	l, err := Open(path, filepath.Join(dir, "audit"), func() ([]auth.Identity, error) { return ids, nil })
	if err != nil {
		t.Fatal(err)
	}
	l.Execute(aliceID, "alice", "cuda:0", 1000, 1, 1)
	l.Execute(bobID, "bob", "cuda:0", 2000, 1, 1)
	if err := l.Forget(); err != nil {
		t.Fatal(err)
	}
	if n := len(l.Snapshot().Identities); n != 2 {
		t.Fatalf("Forget dropped identities that exist: %d left", n)
	}

	ids = []auth.Identity{bob} // `reflopd users delete alice`
	if err := l.Forget(); err != nil {
		t.Fatal(err)
	}
	l.Transfer(aliceID, "alice", 10, 10) // her connection closes late
	l.SessionEnd(aliceID, "alice", time.Second)
	if _, ok := l.Snapshot().Identities[aliceID]; ok {
		t.Fatal("alice's usage is still listed after she was deleted")
	}
	onDisk, err := Load(path, filepath.Join(dir, "audit"), members(alice, bob))
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := onDisk.Identities[aliceID]; ok {
		t.Fatal("Forget did not save the ledger without alice")
	}
	if onDisk.Identities[bobID].DeviceUs != 2000 {
		t.Fatalf("bob: %+v", onDisk.Identities[bobID])
	}

	// A read error of identities.json is not "every identity was deleted".
	broken := func() ([]auth.Identity, error) { return nil, errors.New("identities.json: unexpected EOF") }
	l2, err := Open(path, filepath.Join(dir, "audit"), members(bob))
	if err != nil {
		t.Fatal(err)
	}
	l2.members = broken
	if err := l2.Forget(); err == nil {
		t.Fatal("Forget ignored a read error")
	}
	if l2.Snapshot().Identities[bobID] == nil {
		t.Fatal("a read error made Forget drop bob")
	}
	if _, err := Open(path, filepath.Join(dir, "audit"), broken); err == nil {
		t.Fatal("Open ignored a read error")
	}
}

// A ledger of a stopped daemon is edited in place, and opening it drops
// whatever identity was deleted while it was stopped.
func TestForgetFileAndOpenDropDeleted(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "usage.json")
	if err := ForgetFile(path, aliceID); err != nil {
		t.Fatalf("a missing ledger: %v", err)
	}
	l, err := Open(path, filepath.Join(dir, "audit"), members(alice, bob))
	if err != nil {
		t.Fatal(err)
	}
	l.Execute(aliceID, "alice", "cpu", 1, 1, 1)
	l.Execute(bobID, "bob", "cpu", 2, 1, 1)
	if err := l.Save(); err != nil {
		t.Fatal(err)
	}
	if err := ForgetFile(path, aliceID); err != nil {
		t.Fatal(err)
	}
	var f ledgerFile
	b, _ := os.ReadFile(path)
	if err := json.Unmarshal(b, &f); err != nil {
		t.Fatal(err)
	}
	if _, ok := f.Identities[aliceID]; ok || f.Identities[bobID] == nil || f.Version != 2 {
		t.Fatalf("after ForgetFile: %s", b)
	}

	l2, err := Open(path, filepath.Join(dir, "audit"), members(alice)) // bob deleted while stopped
	if err != nil {
		t.Fatal(err)
	}
	if n := len(l2.Snapshot().Identities); n != 0 {
		t.Fatalf("Open kept %d identities that do not exist", n)
	}
	if err := l2.Save(); err != nil {
		t.Fatal(err)
	}
	b, _ = os.ReadFile(path)
	var f2 ledgerFile
	if json.Unmarshal(b, &f2) != nil || len(f2.Identities) != 0 {
		t.Fatalf("Open did not save the ledger without bob: %s", b)
	}
}

// A version 1 ledger, keyed by name, moves to identity ids. A name nobody
// holds belonged to a deleted Guest; a name re-invited after its first holder
// was deleted cannot be split, so its new holder gets what the audit log has
// for its id.
func TestLedgerMigratesVersion1(t *testing.T) {
	dir := t.TempDir()
	base := time.Now().UTC().Add(-time.Hour).Truncate(time.Second)
	writeLog(t, filepath.Join(dir, "audit"), base)
	path := filepath.Join(dir, "usage.json")
	v1 := map[string]any{"version": 1, "since": base.Add(-48 * time.Hour), "identities": map[string]any{
		"alice": map[string]any{"executes": 2, "device_us": 5000, "first": base, "last": base.Add(time.Minute)},
		"gone":  map[string]any{"executes": 9, "device_us": 9000, "first": base, "last": base},
		// bob's first use is older than the bob identity now: an earlier bob.
		"bob": map[string]any{"executes": 40, "device_us": 900000, "first": base.Add(-24 * time.Hour), "last": base.Add(21 * time.Minute)},
	}}
	b, _ := json.Marshal(v1)
	if err := os.WriteFile(path, b, 0o600); err != nil {
		t.Fatal(err)
	}
	al := alice
	al.Created = base.Add(-time.Hour)
	bo := bob
	bo.Created = base.Add(time.Minute) // invited again after the earlier bob was deleted
	l, err := Open(path, filepath.Join(dir, "audit"), members(al, bo))
	if err != nil {
		t.Fatal(err)
	}
	snap := l.Snapshot()
	if len(snap.Identities) != 2 {
		t.Fatalf("migrated: %+v", snap.Identities)
	}
	if a := snap.Identities[aliceID]; a == nil || a.Name != "alice" || a.DeviceUs != 5000 || a.Executes != 2 {
		t.Fatalf("alice: %+v", a)
	}
	if b := snap.Identities[bobID]; b == nil || b.Name != "bob" || b.DeviceUs != 7000 || b.Executes != 1 {
		t.Fatalf("bob should get only what the audit log has for his id: %+v", b)
	}
	if !snap.Since.Equal(base.Add(-48 * time.Hour)) {
		t.Fatalf("since: %v", snap.Since)
	}
	if err := l.Save(); err != nil {
		t.Fatal(err)
	}
	var f ledgerFile
	b, _ = os.ReadFile(path)
	if json.Unmarshal(b, &f) != nil || f.Version != 2 || f.Identities[aliceID] == nil || f.Identities["alice"] != nil {
		t.Fatalf("saved migration: %s", b)
	}
	// A stopped daemon's version 1 ledger reads the same way.
	if err := os.WriteFile(path, mustJSON(t, v1), 0o600); err != nil {
		t.Fatal(err)
	}
	rep, err := Load(path, filepath.Join(dir, "audit"), members(al, bo))
	if err != nil || len(rep.Identities) != 2 || rep.Identities[aliceID].DeviceUs != 5000 {
		t.Fatalf("Load of version 1: %+v, %v", rep.Identities, err)
	}
	// ForgetFile leaves a version 1 ledger to the migration.
	if err := ForgetFile(path, aliceID); err != nil {
		t.Fatal(err)
	}
}

func TestLoadRefusesNewerLedger(t *testing.T) {
	path := filepath.Join(t.TempDir(), "usage.json")
	if err := os.WriteFile(path, []byte(`{"version": 3, "identities": {}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(path, t.TempDir(), members()); err == nil {
		t.Fatal("a ledger from a newer reflopd was read")
	}
}

func mustJSON(t *testing.T, v any) []byte {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// A ledger cut short by a crash is moved aside and rebuilt from the audit
// log instead of stopping the daemon (GH#273).
func TestOpenRecoversAnUnreadableLedger(t *testing.T) {
	dir := t.TempDir()
	audit := filepath.Join(dir, "audit")
	writeLog(t, audit, time.Now().UTC().Add(-time.Hour).Truncate(time.Second))
	path := filepath.Join(dir, "usage.json")
	kept := map[string]string{}
	for _, b := range []string{"", `{"version": 2, "identi`} {
		if err := os.WriteFile(path, []byte(b), 0o600); err != nil {
			t.Fatal(err)
		}
		l, err := Open(path, audit, members(alice, bob))
		if err != nil {
			t.Fatalf("%q: %v", b, err)
		}
		if l.Recovered == "" {
			t.Fatalf("%q: Recovered not set", b)
		}
		if got, _ := os.ReadFile(l.Recovered); string(got) != b {
			t.Fatalf("%q: the unreadable ledger was not kept aside (%q)", b, got)
		}
		kept[l.Recovered] = b
		if len(l.Snapshot().Identities) == 0 {
			t.Fatalf("%q: usage not rebuilt from the audit log", b)
		}
		if err := l.Save(); err != nil {
			t.Fatal(err)
		}
		if _, err := Open(path, audit, members(alice, bob)); err != nil {
			t.Fatalf("%q: the rebuilt ledger does not open: %v", b, err)
		}
	}
	// Two recoveries in one second keep both copies.
	for aside, b := range kept {
		if got, err := os.ReadFile(aside); err != nil || string(got) != b {
			t.Fatalf("copy %s lost: %q, %v", aside, got, err)
		}
	}
	if len(kept) != 2 {
		t.Fatalf("two recoveries share one copy: %v", kept)
	}
	// A newer ledger is not unreadable, even when its schema does not
	// decode here: it still stops the daemon and stays where it is.
	for _, b := range []string{`{"version": 99}`, `{"version": 99, "identities": []}`} {
		os.WriteFile(path, []byte(b), 0o600)
		if _, err := Open(path, audit, members(alice)); err == nil || errors.Is(err, errUnreadable) {
			t.Fatalf("%s: a newer ledger version was not refused: %v", b, err)
		}
		if got, _ := os.ReadFile(path); string(got) != b {
			t.Fatalf("%s: a newer ledger was moved", b)
		}
	}
}

// A rebuild from an audit log read only in part is refused, and the
// unreadable ledger stays in place for the next start.
func TestOpenRefusesAPartialAuditRebuild(t *testing.T) {
	dir := t.TempDir()
	audit := filepath.Join(dir, "audit")
	writeLog(t, audit, time.Now().UTC().Add(-time.Hour).Truncate(time.Second))
	// A day file that cannot be read. (A line too long to read no longer
	// makes a scan partial: it is skipped, ADR-187.)
	if os.Geteuid() == 0 {
		t.Skip("root reads a file of mode 0")
	}
	if err := os.WriteFile(filepath.Join(audit, "2000-01-01.jsonl"), []byte("{}\n"), 0o000); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "usage.json")
	if _, err := Open(path, audit, members(alice)); err == nil {
		t.Fatal("a ledger was built from part of the audit log")
	}
	os.WriteFile(path, []byte("{"), 0o600)
	if _, err := Open(path, audit, members(alice)); err == nil {
		t.Fatal("an unreadable ledger was replaced from part of the audit log")
	}
	if got, _ := os.ReadFile(path); string(got) != "{" {
		t.Fatalf("the unreadable ledger was moved: %q", got)
	}
}

func TestPruneRecovered(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "usage.json")
	old := path + ".unreadable-" + time.Now().UTC().AddDate(0, 0, -40).Format("20060102T150405Z")
	recent := path + ".unreadable-" + time.Now().UTC().AddDate(0, 0, -1).Format("20060102T150405Z") + "-1"
	for _, f := range []string{path, old, old + "-1", recent} {
		os.WriteFile(f, nil, 0o600)
	}
	PruneRecovered(path, 0)
	if _, err := os.Stat(old); err != nil {
		t.Fatal("retention 0 removed a copy")
	}
	PruneRecovered(path, 30)
	for f, want := range map[string]bool{path: true, old: false, old + "-1": false, recent: true} {
		if _, err := os.Stat(f); (err == nil) != want {
			t.Errorf("%s: exists %v, want %v", filepath.Base(f), err == nil, want)
		}
	}
}
