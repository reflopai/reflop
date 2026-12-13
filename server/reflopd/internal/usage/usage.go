// SPDX-License-Identifier: Apache-2.0

// Package usage accounts how much compute each Guest identity has used.
//
// The primary measure is device time: the time a worker spent running the
// identity's executes, as measured on the worker. It is what Guests actually
// consume (like cloud GPU-hours) and, unlike FLOPs, it is measured rather
// than estimated and charges memory-bound work fairly. Estimated FLOPs,
// executes, sessions, session (held) time and bytes transferred are kept
// alongside it.
package usage

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/reflopai/reflop/server/reflopd/internal/audit"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/config"
)

// Totals is the cumulative usage of one identity.
type Totals struct {
	// Name is the identity's stored name (alice@<gpu-uuid> for a GPU
	// pairing), kept for display: the ledger is keyed by identity id.
	Name       string            `json:"name,omitempty"`
	Executes   uint64            `json:"executes"`
	DeviceUs   uint64            `json:"device_us"`
	ByDevice   map[string]uint64 `json:"device_us_by_device,omitempty"`
	FLOPs      float64           `json:"flops"`
	PeakMemory uint64            `json:"peak_memory_bytes"`
	Sessions   uint64            `json:"sessions"`
	SessionUs  uint64            `json:"session_us"`
	BytesUp    uint64            `json:"bytes_up"`
	BytesDown  uint64            `json:"bytes_down"`
	First      time.Time         `json:"first,omitempty"`
	Last       time.Time         `json:"last,omitempty"`
}

func (t *Totals) seen(at time.Time) {
	if t.First.IsZero() || at.Before(t.First) {
		t.First = at
	}
	if at.After(t.Last) {
		t.Last = at
	}
}

func (t *Totals) execute(device string, us uint64, flops float64, peak uint64, at time.Time) {
	t.Executes++
	t.DeviceUs += us
	if device != "" {
		if t.ByDevice == nil {
			t.ByDevice = map[string]uint64{}
		}
		t.ByDevice[device] += us
	}
	t.FLOPs += flops
	t.PeakMemory = max(t.PeakMemory, peak)
	t.seen(at)
}

func (t *Totals) clone() *Totals {
	c := *t
	if t.ByDevice != nil {
		c.ByDevice = make(map[string]uint64, len(t.ByDevice))
		for k, v := range t.ByDevice {
			c.ByDevice[k] = v
		}
	}
	return &c
}

// Report is a usage snapshot. Identities is keyed by identity id (32 hex
// characters), not by name: a name freed by `reflopd users delete` can be
// invited again, and the new Guest must not inherit the old one's usage.
type Report struct {
	Since      time.Time          `json:"since"`
	Until      time.Time          `json:"until"`
	Source     string             `json:"source"`
	Identities map[string]*Totals `json:"identities"`
}

// Get returns (creating) the totals of identity id, recording its name.
func (r *Report) Get(id, name string) *Totals {
	if r.Identities == nil {
		r.Identities = map[string]*Totals{}
	}
	t := r.Identities[id]
	if t == nil {
		t = &Totals{}
		r.Identities[id] = t
	}
	if name != "" {
		t.Name = name
	}
	return t
}

// Members lists the identities that exist (revoked ones included). Usage of
// an identity that is not among them was deleted with `reflopd users delete`
// or `reflopd unpair` and is forgotten; the audit log keeps its history.
type Members func() ([]auth.Identity, error)

// Keep drops the totals of every identity that no longer exists and
// refreshes the names of the others. It reports the ids it dropped.
func (r *Report) Keep(ids []auth.Identity) []string {
	names := make(map[string]string, len(ids))
	for _, id := range ids {
		names[id.ID] = id.Name
	}
	var dropped []string
	for k, t := range r.Identities {
		n, ok := names[k]
		if !ok {
			delete(r.Identities, k)
			dropped = append(dropped, k)
			continue
		}
		t.Name = n
	}
	return dropped
}

// Ledger is the daemon's persistent, cumulative per-identity account.
type Ledger struct {
	mu      sync.Mutex
	path    string
	members Members
	rep     Report
	dirty   bool
	// gone holds ids already forgotten, so a connection or session that
	// ends after its identity was deleted does not bring it back.
	gone map[string]bool
	// Recovered is where Open moved an unreadable ledger, or "".
	Recovered string
	// RecoveredRetentionDays is how long Run keeps such copies; 0 keeps
	// them. The daemon uses the audit log's retention.
	RecoveredRetentionDays int
}

const ledgerVersion = 2

// errUnreadable marks a ledger file that is not valid JSON, for example one
// cut short by a crash.
var errUnreadable = errors.New("unreadable ledger")

type ledgerFile struct {
	// Version 1 keyed Identities by identity name, version 2 by id.
	Version    int                `json:"version"`
	Since      time.Time          `json:"since"`
	Identities map[string]*Totals `json:"identities"`
}

// Load reads a ledger file and returns the usage of the identities that
// still exist. A version 1 ledger, keyed by name, is read as Open migrates
// it, which may need the audit log (auditDir).
func Load(path, auditDir string, members Members) (Report, error) {
	ids, err := members()
	if err != nil {
		return Report{}, err
	}
	rep, _, err := load(path, auditDir, ids)
	return rep, err
}

func load(path, auditDir string, ids []auth.Identity) (Report, bool, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return Report{}, false, err
	}
	// The version first: a newer reflopd's ledger may not decode into this
	// schema, and must be refused, not treated as unreadable and replaced.
	var v struct {
		Version int `json:"version"`
	}
	if json.Unmarshal(b, &v) == nil && v.Version > ledgerVersion {
		return Report{}, false, fmt.Errorf("%s: ledger version %d is newer than this reflopd (%d)", path, v.Version, ledgerVersion)
	}
	var f ledgerFile
	if err := json.Unmarshal(b, &f); err != nil {
		return Report{}, false, fmt.Errorf("%s: %w: %w", path, errUnreadable, err)
	}
	rep := Report{Since: f.Since, Source: "ledger", Identities: f.Identities}
	migrated := false
	if f.Version < 2 {
		var err error
		if rep.Identities, err = byID(f.Identities, auditDir, ids); err != nil {
			return Report{}, false, err
		}
		migrated = true
	}
	if rep.Identities == nil {
		rep.Identities = map[string]*Totals{}
	}
	changed := len(rep.Keep(ids)) > 0
	return rep, migrated || changed, nil
}

// byID moves a version 1 ledger, keyed by name, to identity ids. A name no
// identity has any more belonged to a deleted Guest: forgotten. A name whose
// totals start before the identity now holding it was created was used by
// an earlier, deleted Guest too; the two cannot be told apart in the
// ledger, so the new identity gets what the audit log recorded for its id.
func byID(byName map[string]*Totals, auditDir string, ids []auth.Identity) (map[string]*Totals, error) {
	owner := make(map[string]auth.Identity, len(ids))
	for _, id := range ids {
		owner[id.Name] = id
	}
	out := map[string]*Totals{}
	var logged *Report
	for name, t := range byName {
		id, ok := owner[name]
		if !ok || t == nil {
			continue
		}
		if !t.First.IsZero() && t.First.Before(id.Created) {
			if logged == nil {
				r, err := fromAudit(auditDir, time.Time{}, time.Now(), false)
				if err != nil {
					return nil, fmt.Errorf("moving the usage ledger to identity ids: %w", err)
				}
				logged = &r
			}
			if lt := logged.Identities[id.ID]; lt != nil {
				lt.Name = name
				out[id.ID] = lt
			}
			continue
		}
		t.Name = name
		out[id.ID] = t
	}
	return out, nil
}

// Open loads the ledger at path. The first time (no file yet), it starts from
// what the audit log still remembers so usage before the ledger existed is
// not lost. A ledger that is not valid JSON is moved aside (Recovered names
// where) and rebuilt the same way. Usage of identities that members does not
// list is dropped, now and whenever Forget runs.
func Open(path, auditDir string, members Members) (*Ledger, error) {
	ids, err := members()
	if err != nil {
		return nil, err
	}
	l := &Ledger{path: path, members: members, gone: map[string]bool{}}
	rep, changed, err := load(path, auditDir, ids)
	unreadable := errors.Is(err, errUnreadable)
	switch {
	case err == nil:
		l.rep = rep
		l.dirty = changed
	case unreadable || errors.Is(err, os.ErrNotExist):
		// Sessions the log never saw end belonged to a daemon that died;
		// they no longer hold anything. A log that cannot be read in full
		// stops the start: a ledger rebuilt from part of it would be saved
		// and trusted as complete.
		var aerr error
		if l.rep, aerr = fromAudit(auditDir, time.Time{}, time.Now(), false); aerr != nil {
			if unreadable {
				return nil, fmt.Errorf("%w; rebuilding it from the audit log: %w", err, aerr)
			}
			return nil, fmt.Errorf("building the usage ledger from the audit log: %w", aerr)
		}
		if unreadable {
			aside, merr := moveAside(path)
			if merr != nil {
				return nil, fmt.Errorf("%w (moving it aside: %v)", err, merr)
			}
			l.Recovered = aside
		}
		l.rep.Keep(ids)
		if l.rep.Since.IsZero() {
			l.rep.Since = time.Now().UTC()
		}
		l.dirty = true
	default:
		return nil, err
	}
	l.rep.Source = "ledger"
	if l.rep.Identities == nil {
		l.rep.Identities = map[string]*Totals{}
	}
	return l, nil
}

const asideMark = ".unreadable-"

// moveAside renames an unreadable ledger to path.unreadable-<time>, with a
// -N suffix when that name is taken, and never over an earlier copy.
func moveAside(path string) (string, error) {
	base := path + asideMark + time.Now().UTC().Format("20060102T150405Z")
	for n := 0; ; n++ {
		aside := base
		if n > 0 {
			aside = fmt.Sprintf("%s-%d", base, n)
		}
		// A hard link fails if the name exists, which a rename would replace.
		err := os.Link(path, aside)
		if errors.Is(err, os.ErrExist) {
			continue
		}
		if err != nil {
			return "", err
		}
		return aside, os.Remove(path)
	}
}

// PruneRecovered removes the copies Open moved aside once they are older
// than retentionDays, as the audit log drops its records: they hold the
// usage of Guests that may since have been deleted. 0 keeps them.
func PruneRecovered(path string, retentionDays int) {
	if retentionDays <= 0 {
		return
	}
	cutoff := time.Now().UTC().AddDate(0, 0, -retentionDays)
	ents, _ := os.ReadDir(filepath.Dir(path))
	prefix := filepath.Base(path) + asideMark
	for _, e := range ents {
		stamp, ok := strings.CutPrefix(e.Name(), prefix)
		if !ok || len(stamp) < 16 {
			continue
		}
		if t, err := time.Parse("20060102T150405Z", stamp[:16]); err == nil && t.Before(cutoff) {
			os.Remove(filepath.Join(filepath.Dir(path), e.Name()))
		}
	}
}

// Forget drops the usage of identities that no longer exist (the daemon
// calls it when the Owner's commands change identities.json) and saves the
// ledger if that changed it. A read error of the identities changes nothing.
func (l *Ledger) Forget() error {
	if l == nil {
		return nil
	}
	ids, err := l.members()
	if err != nil {
		return err
	}
	l.mu.Lock()
	dropped := l.rep.Keep(ids)
	for _, k := range dropped {
		l.gone[k] = true
	}
	if len(dropped) > 0 {
		l.dirty = true
	}
	l.mu.Unlock()
	if len(dropped) == 0 {
		return nil
	}
	return l.Save()
}

// ForgetFile drops identity ids from the ledger file at path, for when
// reflopd is not running; the daemon itself uses Forget. A missing file is
// not an error.
func ForgetFile(path string, ids ...string) error {
	b, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	var f ledgerFile
	if err := json.Unmarshal(b, &f); err != nil {
		return err
	}
	if f.Version < 2 {
		// A version 1 ledger is keyed by name; the next reflopd to open it
		// migrates it and drops whatever no identity owns any more.
		return nil
	}
	n := len(f.Identities)
	for _, id := range ids {
		delete(f.Identities, id)
	}
	if len(f.Identities) == n {
		return nil
	}
	return writeLedger(path, f)
}

func (l *Ledger) record(id, name string, at func(*Totals)) {
	if l == nil || id == "" {
		return
	}
	l.mu.Lock()
	if !l.gone[id] {
		at(l.rep.Get(id, name))
		l.dirty = true
	}
	l.mu.Unlock()
}

// Execute records one finished execute of identity id.
func (l *Ledger) Execute(id, name, device string, us, flops, peak uint64) {
	l.record(id, name, func(t *Totals) { t.execute(device, us, float64(flops), peak, time.Now().UTC()) })
}

// SessionOpen counts a new session.
func (l *Ledger) SessionOpen(id, name string) {
	l.record(id, name, func(t *Totals) {
		t.Sessions++
		t.seen(time.Now().UTC())
	})
}

// SessionEnd adds an ended session's lifetime (time it held a worker).
func (l *Ledger) SessionEnd(id, name string, held time.Duration) {
	l.record(id, name, func(t *Totals) {
		t.SessionUs += uint64(held.Microseconds())
		t.seen(time.Now().UTC())
	})
}

// Transfer adds a finished connection's traffic.
func (l *Ledger) Transfer(id, name string, up, down uint64) {
	if up+down == 0 {
		return
	}
	l.record(id, name, func(t *Totals) {
		t.BytesUp += up
		t.BytesDown += down
	})
}

// Snapshot returns a deep copy of the current totals.
func (l *Ledger) Snapshot() Report {
	l.mu.Lock()
	defer l.mu.Unlock()
	r := Report{Since: l.rep.Since, Until: time.Now().UTC(), Source: l.rep.Source, Identities: map[string]*Totals{}}
	for k, v := range l.rep.Identities {
		r.Identities[k] = v.clone()
	}
	return r
}

// Save writes the ledger if it changed (atomically, mode 0600).
func (l *Ledger) Save() error {
	if l == nil {
		return nil
	}
	l.mu.Lock()
	if !l.dirty {
		l.mu.Unlock()
		return nil
	}
	f := ledgerFile{Version: ledgerVersion, Since: l.rep.Since, Identities: map[string]*Totals{}}
	for k, v := range l.rep.Identities {
		f.Identities[k] = v.clone()
	}
	l.dirty = false
	l.mu.Unlock()
	return writeLedger(l.path, f)
}

// saveMu keeps two Saves of one process from sharing the temporary file.
var saveMu sync.Mutex

func writeLedger(path string, f ledgerFile) error {
	f.Version = ledgerVersion
	b, err := json.MarshalIndent(f, "", " ")
	if err != nil {
		return err
	}
	saveMu.Lock()
	defer saveMu.Unlock()
	return config.WriteFileAtomic(path, b, 0o600)
}

// Run saves the ledger every interval until ctx is done, then once more.
// Once a day it removes the copies Open moved aside that are older than
// RecoveredRetentionDays.
func (l *Ledger) Run(ctx context.Context, every time.Duration) {
	t := time.NewTicker(every)
	defer t.Stop()
	pruned := ""
	for {
		if day := time.Now().UTC().Format("2006-01-02"); day != pruned {
			PruneRecovered(l.path, l.RecoveredRetentionDays)
			pruned = day
		}
		select {
		case <-ctx.Done():
			l.Save()
			return
		case <-t.C:
			l.Save()
		}
	}
}

func num(v any) float64 {
	f, _ := v.(float64)
	return f
}

// FromAudit totals the audit log between since and until, per identity id.
// It covers only what the log still retains; sessions still open at until
// count up to until. The log keeps deleted identities' history, so callers
// drop those with Report.Keep.
func FromAudit(dir string, since, until time.Time) (Report, error) {
	return fromAudit(dir, since, until, true)
}

func fromAudit(dir string, since, until time.Time, countOpen bool) (Report, error) {
	rep := Report{Since: since.UTC(), Until: until.UTC(), Source: "audit log", Identities: map[string]*Totals{}}
	type open struct {
		id, name string
		device   string
		start    time.Time
	}
	sessions := map[string]open{}
	var first time.Time
	err := audit.Scan(dir, since, func(r audit.Record) {
		// Every record of a Guest carries its id; one without (none are
		// written so) could not be told apart from a later Guest of the
		// same name.
		if r.Time.After(until) || r.Identity == "" || r.ID == "" {
			return
		}
		if first.IsZero() {
			first = r.Time
		}
		switch r.Event {
		case "session_open":
			dev, _ := r.Fields["device"].(string)
			sessions[r.Session] = open{r.ID, r.Identity, dev, r.Time}
			t := rep.Get(r.ID, r.Identity)
			t.Sessions++
			t.seen(r.Time)
		case "session_end":
			start := since
			if o, ok := sessions[r.Session]; ok {
				start = o.start
				delete(sessions, r.Session)
			}
			if !start.IsZero() && r.Time.After(start) {
				rep.Get(r.ID, r.Identity).SessionUs += uint64(r.Time.Sub(start).Microseconds())
			}
		case "execute":
			rep.Get(r.ID, r.Identity).execute(sessions[r.Session].device, uint64(num(r.Fields["us"])),
				num(r.Fields["flops"]), uint64(num(r.Fields["peak"])), r.Time)
		case "disconnect":
			t := rep.Get(r.ID, r.Identity)
			t.BytesUp += uint64(num(r.Fields["bytes_up"]))
			t.BytesDown += uint64(num(r.Fields["bytes_down"]))
		}
	})
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return rep, err
	}
	for _, o := range sessions {
		if countOpen && until.After(o.start) {
			rep.Get(o.id, o.name).SessionUs += uint64(until.Sub(o.start).Microseconds())
		}
	}
	for id, t := range rep.Identities {
		if t.Executes == 0 && t.Sessions == 0 && t.BytesUp+t.BytesDown == 0 {
			delete(rep.Identities, id)
		}
	}
	if rep.Since.IsZero() && !first.IsZero() {
		rep.Since = first.UTC()
	}
	return rep, nil
}
