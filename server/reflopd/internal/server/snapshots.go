// SPDX-License-Identifier: Apache-2.0

package server

import (
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"golang.org/x/sys/unix"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/server/reflopd/internal/audit"
	"github.com/reflopai/reflop/server/reflopd/internal/config"
	"github.com/reflopai/reflop/server/reflopd/internal/rails"
	"github.com/reflopai/reflop/server/reflopd/internal/store"
)

// Snapshots and checkpoints (ADR-028, ADR-029).
//
// A write has two phases. reflopd creates a temporary file in the
// identity's directory and passes its descriptor to the worker. The worker
// takes the cut and reports the exact file size (SnapshotCut); reflopd
// reserves that much against the disk rail and the storage quota and
// answers SnapshotGo. The worker writes in the background. When it reports
// success, reflopd syncs the file, checks its size, renames it into place
// and syncs the directory; only then is the client told it is saved. A
// failure at any step removes the temporary file and keeps the previous one.

const (
	// reservedPrefix marks keys only checkpoints write (worker: RESERVED).
	reservedPrefix = "__reflop__/"
	metaKey        = reservedPrefix + "meta"
	maxKeyBytes    = 256
	maxTagBytes    = 4096
	maxMetaBytes   = 16 << 10
	// checkpointKeep is how long a checkpoint whose session has ended stays
	// on disk for RecoverSession.
	checkpointKeep = 24 * time.Hour
	checkpointsDir = ".checkpoints"
)

// pendingWrite is the one snapshot or checkpoint a session is writing.
type pendingWrite struct {
	rid        uint64 // session-internal request id
	tmp, final string // tmp is "" when the write has no disk target
	checkpoint bool
	generation uint64
	replaced   uint64 // size of the file it replaces
	reserved   uint64 // disk bytes
	expect     uint64

	// RAM checkpoints (ADR-061).
	ram     bool     // RAM checkpoints are on for this write
	diskDue bool     // the disk interval has passed: this one goes to disk too
	memfd   *os.File // the RAM target (SnapshotWrite fd 0), until adopted
	ramRes  uint64   // RAM bytes reserved for it
	inRAM   bool     // SnapshotGo chose the memfd
	stall   bool     // the worker holds requests while it copies (SnapshotCut.stall)

	// The disk target (ADR-188): the worker gets a pipe's write end, never
	// the file. reflopd copies exactly the announced bytes from the pipe
	// into the file, then closes both, so the worker cannot write past its
	// announcement or after the size check.
	cut    bool       // the one SnapshotCut was answered
	file   *os.File   // the temporary file, reflopd's own descriptor
	pipeR  *os.File   // the pipe's read end
	copied chan error // the copy's result, once started
}

// maxWriteBytes bounds a snapshot or checkpoint (1 PiB): far above any
// state, low enough that sums of reservations cannot wrap.
const maxWriteBytes = 1 << 50

// copyTimeout bounds how long publish waits for the last bytes after the
// worker reports the write done.
const copyTimeout = time.Minute

func (s *Session) snapshotDir() string { return s.srv.layout.IdentitySnapshots(s.Identity.ID) }

func (s *Session) checkpointDir() string { return filepath.Join(s.snapshotDir(), checkpointsDir) }

func checkpointPath(dir string, sessionID []byte) string {
	return filepath.Join(dir, hex.EncodeToString(sessionID)+".safetensors")
}

// keyError says why k may not name a tensor in a snapshot (the worker's
// check_key, so both refuse the same keys).
func keyError(k string) string {
	switch {
	case k == "" || len(k) > maxKeyBytes:
		return "tensor names must be 1 to 256 bytes"
	case k == "__metadata__":
		return "'__metadata__' is reserved by the safetensors format"
	case strings.HasPrefix(k, reservedPrefix):
		return "names starting with " + reservedPrefix + " are reserved"
	}
	return ""
}

func fileSize(p string) uint64 {
	if st, err := os.Stat(p); err == nil {
		return uint64(st.Size())
	}
	return 0
}

// ---------------------------------------------------------------- writes

func (s *Session) snapshot(c *clientConn, env *pb.Envelope, req *pb.Snapshot) error {
	if !store.NameRe.MatchString(req.Name) {
		c.sendErr(env.RequestId, pb.ErrorCode_ERROR_PROTOCOL, "snapshot name must match [a-z0-9][a-z0-9_-]{0,63}")
		return nil
	}
	if len(req.Handles) != len(req.Keys) || len(req.Handles) == 0 {
		c.sendErr(env.RequestId, pb.ErrorCode_ERROR_PROTOCOL, "handles and keys must be non-empty and equal in length")
		return nil
	}
	for _, k := range req.Keys {
		if why := keyError(k); why != "" {
			c.sendErr(env.RequestId, pb.ErrorCode_ERROR_PROTOCOL, fmt.Sprintf("snapshot key %q: %s", trunc(k, 64), why))
			return nil
		}
	}
	dir := s.snapshotDir()
	pw := &pendingWrite{final: filepath.Join(dir, req.Name+".safetensors")}
	return s.startWrite(c, env, dir, pw, &pb.SnapshotWrite{Handles: req.Handles, Keys: req.Keys}, req.Name)
}

func (s *Session) checkpoint(c *clientConn, env *pb.Envelope, req *pb.Checkpoint) error {
	cfg := s.srv.cfg().Checkpoints
	if !cfg.Enabled {
		c.sendErr(env.RequestId, pb.ErrorCode_ERROR_PERMISSION_DENIED, "the Owner has not enabled checkpoints on this server")
		return nil
	}
	if len(req.Tag) > maxTagBytes {
		c.sendErr(env.RequestId, pb.ErrorCode_ERROR_RESOURCE_LIMIT, fmt.Sprintf("checkpoint tags are at most %d bytes", maxTagBytes))
		return nil
	}
	iv, disk := cfg.GuestInterval(), time.Duration(cfg.Interval)
	s.mu.Lock()
	last, gen, lastDisk, refused := s.lastCheckpoint, s.checkpointGen+1, s.lastDisk, s.ramRefused
	s.mu.Unlock()
	if !last.IsZero() && time.Since(last) < iv {
		c.sendErr(env.RequestId, pb.ErrorCode_ERROR_RESOURCE_LIMIT, fmt.Sprintf(
			"the Owner allows one checkpoint every %s; the last one was %s ago", iv, time.Since(last).Truncate(time.Second)))
		return nil
	}
	// The disk interval holds for the identity, not only this session: a
	// new session's first checkpoint is not due at once (ADR-188).
	if id := s.srv.identityLastDisk(s.Identity.ID); id.After(lastDisk) {
		lastDisk = id
	}
	diskDue := lastDisk.IsZero() || time.Since(lastDisk) >= disk
	ram := cfg.RAMOn()
	if !ram && !diskDue {
		// Every checkpoint goes to disk: not before the identity's interval,
		// whichever of its sessions asks (ADR-188).
		c.sendErr(env.RequestId, pb.ErrorCode_ERROR_RESOURCE_LIMIT, fmt.Sprintf(
			"the Owner allows one checkpoint every %s; this Guest's last one went to disk %s ago", disk, time.Since(lastDisk).Truncate(time.Second)))
		return nil
	}
	if ram && refused > 0 && !diskDue {
		// The last one did not fit in RAM: this session gets disk
		// checkpoints only, until its state fits again.
		if why := s.srv.ramFits(refused); why != "" {
			code, msg := ramRefusal(disk, why)
			c.sendErr(env.RequestId, code, msg)
			return nil
		}
	}
	dir := s.checkpointDir()
	pw := &pendingWrite{final: checkpointPath(dir, s.ID[:]), checkpoint: true, generation: gen, ram: ram, diskDue: diskDue}
	// A state that fills the GPU is copied while the session's requests
	// wait, but only for a checkpoint that goes to disk (ADR-061).
	return s.startWrite(c, env, dir, pw, &pb.SnapshotWrite{Checkpoint: true, Tag: req.Tag, Generation: gen,
		AllowStall: diskDue}, "")
}

func (s *Session) startWrite(c *clientConn, env *pb.Envelope, dir string, pw *pendingWrite, msg *pb.SnapshotWrite, name string) error {
	diskOK := rails.DiskBudget(s.srv.cfg().Rails, s.srv.layout.State) > 0
	if !pw.ram && !diskOK {
		c.sendErr(env.RequestId, pb.ErrorCode_ERROR_SAFETY_RAIL, "the disk safety rail leaves no room for snapshots")
		return nil
	}
	s.mu.Lock()
	if s.writing != nil {
		s.mu.Unlock()
		c.sendErr(env.RequestId, pb.ErrorCode_ERROR_BUSY, "a snapshot or checkpoint of this session is still being written")
		return nil
	}
	if s.final {
		s.mu.Unlock()
		c.sendErr(env.RequestId, pb.ErrorCode_ERROR_SESSION_LOST, "session ended")
		return nil
	}
	s.writing = pw
	s.mu.Unlock()
	var fds []int
	if pw.ram {
		mf, err := newMemfd("reflop-checkpoint")
		if err != nil {
			s.srv.logf("session %s: no RAM checkpoint: memfd: %v", s.hex()[:8], err)
			if !pw.diskDue {
				// Not to disk before its interval either (ADR-188).
				s.clearWrite(pw)
				c.sendErr(env.RequestId, pb.ErrorCode_ERROR_RESOURCE_LIMIT, "no RAM checkpoint can be made now, and the Owner's disk interval has not passed")
				return nil
			}
			pw.ram = false
		} else {
			pw.memfd = mf
			fds = append(fds, int(mf.Fd()))
		}
	}
	// The disk file is a target when every checkpoint goes to disk or the
	// disk interval has passed, as long as the disk rail leaves room.
	wantDisk := (!pw.ram || pw.diskDue) && diskOK
	if !pw.ram && !wantDisk {
		s.clearWrite(pw)
		c.sendErr(env.RequestId, pb.ErrorCode_ERROR_SAFETY_RAIL, "the disk safety rail leaves no room for checkpoints")
		return nil
	}
	if wantDisk {
		if err := os.MkdirAll(dir, 0o700); err != nil {
			s.clearWrite(pw)
			c.sendErr(env.RequestId, pb.ErrorCode_ERROR_INTERNAL, "could not create the snapshot directory")
			return nil
		}
	}
	var pipeW *os.File
	if wantDisk {
		pw.tmp = filepath.Join(dir, "."+filepath.Base(pw.final)+".tmp-"+s.hex()[:8])
		pw.replaced = fileSize(pw.final)
		f, err := os.OpenFile(pw.tmp, os.O_CREATE|os.O_EXCL|os.O_WRONLY|unix.O_CLOEXEC, 0o600)
		if err != nil {
			pw.tmp = ""
			s.clearWrite(pw)
			c.sendErr(env.RequestId, pb.ErrorCode_ERROR_INTERNAL, "could not create the snapshot file")
			return nil
		}
		pr, pwr, err := os.Pipe()
		if err != nil {
			f.Close()
			s.clearWrite(pw)
			c.sendErr(env.RequestId, pb.ErrorCode_ERROR_INTERNAL, "could not create the snapshot pipe")
			return nil
		}
		setPipeSize(pr)
		s.mu.Lock()
		pw.file, pw.pipeR = f, pr
		s.mu.Unlock()
		pipeW = pwr
		fds = append(fds, int(pwr.Fd()))
	}
	pw.rid = s.newRoute(c, env.RequestId, map[bool]string{true: "checkpoint", false: "snapshot"}[pw.checkpoint],
		func(resp *pb.Envelope) { s.finishWrite(c, env.RequestId, pw, name, resp) })
	msg.RequestId = pw.rid
	msg.Targets = uint32(len(fds))
	err := s.worker.SendFDs([]byte("snapshot"), fds)
	if pipeW != nil {
		pipeW.Close() // the worker has its own; the copy ends when it closes it
	}
	if err == nil {
		err = s.worker.Send(&pb.WorkerEnvelope{Body: &pb.WorkerEnvelope_SnapshotWrite{SnapshotWrite: msg}})
	}
	if err != nil {
		s.dropRoute(pw.rid)
		s.clearWrite(pw)
		c.sendErr(env.RequestId, pb.ErrorCode_ERROR_SESSION_LOST, "worker is gone")
	}
	return nil
}

// onCut answers the worker's SnapshotCut: reserve the bytes or refuse.
func (s *Session) onCut(cut *pb.SnapshotCut) {
	s.mu.Lock()
	pw := s.writing
	s.mu.Unlock()
	if pw == nil || pw.rid != cut.RequestId {
		return
	}
	if g := s.cutVerdict(pw, cut); g != nil {
		_ = s.worker.Send(&pb.WorkerEnvelope{Body: &pb.WorkerEnvelope_SnapshotGo{SnapshotGo: g}})
	}
}

// cutVerdict reserves the cut's bytes where the write goes, the memfd when
// it fits in RAM, else the disk file, and says which (SnapshotGo.target).
// A write has one cut: a second gets no answer (nil), since it would
// reserve again (ADR-188).
func (s *Session) cutVerdict(pw *pendingWrite, cut *pb.SnapshotCut) *pb.SnapshotGo {
	s.mu.Lock()
	second := pw.cut
	pw.cut = true
	s.mu.Unlock()
	if second {
		s.srv.logf("session %s: the worker sent a second snapshot cut; ignored", s.hex()[:8])
		return nil
	}
	g := &pb.SnapshotGo{RequestId: cut.RequestId, Proceed: true}
	// The worker's announcement is a number it chose: keep the sums below
	// from wrapping (ADR-188).
	if cut.Bytes == 0 || cut.Bytes > maxWriteBytes {
		g.Proceed, g.Code, g.Reason = false, pb.ErrorCode_ERROR_RESOURCE_LIMIT, fmt.Sprintf("a state of %d bytes", cut.Bytes)
		return g
	}
	var ramWhy string
	chosen := false
	if pw.memfd != nil {
		// RAM first: it writes no disk (ADR-061).
		if err := s.srv.reserveRAM(cut.Bytes); err == nil {
			s.mu.Lock()
			pw.ramRes, pw.expect, pw.inRAM = cut.Bytes, cut.Bytes, true
			s.ramRefused = 0
			s.mu.Unlock()
			g.Target, chosen = 0, true
		} else {
			ramWhy = err.Error()
			s.mu.Lock()
			s.ramRefused = cut.Bytes
			s.mu.Unlock()
		}
	}
	switch {
	case chosen:
	case pw.tmp != "":
		wait, ok := s.srv.takeDiskWrite(s.Identity.ID, cut.Bytes, s.stateBytes())
		if !ok {
			g.Proceed, g.Code = false, pb.ErrorCode_ERROR_QUOTA
			if wait < 0 {
				g.Reason = fmt.Sprintf("this state (%s) is more than twice this device's memory (%s), the most snapshots and checkpoints may write to disk at once",
					byteStr(cut.Bytes), byteStr(s.stateBytes()))
			} else {
				g.Reason = fmt.Sprintf("snapshots and checkpoints may write about one full state of this device to disk every %s; this one (%s) can be written in %s",
					config.MinCheckpointInterval, byteStr(cut.Bytes), wait.Round(time.Second))
			}
			break
		}
		if code, err := s.srv.reserveWrite(s.Identity.ID, cut.Bytes, pw.replaced); err != nil {
			s.srv.giveDiskWrite(s.Identity.ID, cut.Bytes)
			g.Proceed, g.Code, g.Reason = false, code, err.Error()
		} else {
			s.mu.Lock()
			pw.reserved, pw.expect = cut.Bytes, cut.Bytes
			f, pr := pw.file, pw.pipeR
			var done chan error
			if f != nil && pr != nil {
				pw.copied = make(chan error, 1)
				done = pw.copied
			}
			s.mu.Unlock()
			// Exactly the announced bytes reach the file (splice on Linux);
			// then the pipe closes, and further writes fail in the worker.
			if done != nil {
				go func() {
					n, err := io.CopyN(f, pr, int64(cut.Bytes))
					pr.Close()
					if cerr := f.Close(); err == nil {
						err = cerr
					}
					if err == nil && uint64(n) != cut.Bytes {
						err = fmt.Errorf("copied %d of %d bytes", n, cut.Bytes)
					}
					done <- err
				}()
			}
			if pw.memfd != nil {
				g.Target = 1
			}
		}
	default:
		g.Proceed = false
		g.Code, g.Reason = ramRefusal(time.Duration(s.srv.cfg().Checkpoints.Interval), ramWhy)
	}
	if g.Proceed && cut.Stall {
		// The worker serves no request until the copy is done: the
		// watchdog must not count that wait (finishWrite resets it).
		s.mu.Lock()
		pw.stall, s.stalled = true, true
		s.mu.Unlock()
	}
	return g
}

func (s *Session) clearWrite(pw *pendingWrite) {
	s.mu.Lock()
	if s.writing == pw {
		s.writing = nil
	}
	n, r, mf := pw.reserved, pw.ramRes, pw.memfd
	pw.reserved, pw.ramRes, pw.memfd = 0, 0, nil
	if pw.copied == nil {
		// No copy started (RAM target, refused): the descriptors are ours.
		if pw.pipeR != nil {
			pw.pipeR.Close()
		}
		if pw.file != nil {
			pw.file.Close()
		}
	} else if pw.pipeR != nil {
		pw.pipeR.Close() // ends a copy still running
	}
	pw.pipeR, pw.file = nil, nil
	if pw.stall {
		pw.stall, s.stalled = false, false
		now := time.Now()
		for _, rt := range s.routes {
			rt.start = now // the watchdog does not count the copy
		}
	}
	tmp := pw.tmp
	s.mu.Unlock()
	s.srv.releaseWrite(s.Identity.ID, n)
	s.srv.releaseRAMReservation(r)
	if mf != nil {
		mf.Close() // not adopted
	}
	if tmp != "" {
		os.Remove(tmp) // after a publish the name is gone and this fails
	}
}

func (s *Session) finishWrite(c *clientConn, rid uint64, pw *pendingWrite, name string, resp *pb.Envelope) {
	defer s.clearWrite(pw)
	what := map[bool]string{true: "checkpoint", false: "snapshot"}[pw.checkpoint]
	ok := false
	switch {
	case resp.GetSnapshotSaved() != nil:
		ok = true
		resp.GetSnapshotSaved().Name = name
	case resp.GetCheckpointSaved() != nil && !resp.GetCheckpointSaved().Skipped:
		ok = true
	}
	if !ok {
		if cs := resp.GetCheckpointSaved(); cs != nil && cs.Skipped {
			s.srv.audit.Write(audit.Record{Identity: s.Identity.Name, ID: s.Identity.ID, Session: s.hex(), Event: "checkpoint_skipped",
				Fields: map[string]any{"reason": trunc(cs.Reason, 200)}})
		}
		s.reply(c, rid, resp)
		return
	}
	if pw.inRAM {
		s.finishRAM(c, rid, pw, resp)
		return
	}
	err := errors.New("no snapshot cut was answered for this write")
	s.mu.Lock()
	cutAnswered := pw.copied != nil
	s.mu.Unlock()
	if cutAnswered {
		err = s.publish(pw)
	}
	if err != nil {
		s.srv.logf("session %s: %s not saved: %v", s.hex()[:8], what, err)
		code := pb.ErrorCode_ERROR_INTERNAL
		if errors.Is(err, errSessionFinal) {
			code = pb.ErrorCode_ERROR_SESSION_LOST
		}
		s.reply(c, rid, &pb.Envelope{End: true, Body: &pb.Envelope_Error{Error: &pb.Error{Code: code,
			Message: s.srv.hidePaths(fmt.Sprintf("the %s was not saved: %v", what, err))}}})
		return
	}
	if pw.checkpoint {
		s.mu.Lock()
		s.lastCheckpoint, s.checkpointGen = time.Now(), pw.generation
		s.mu.Unlock()
		s.dropRAM() // older than the disk checkpoint now
		resp.GetCheckpointSaved().Bytes = pw.expect
	} else {
		resp.GetSnapshotSaved().Bytes = pw.expect
	}
	s.srv.audit.Write(audit.Record{Identity: s.Identity.Name, ID: s.Identity.ID, Session: s.hex(), Event: what + "_saved",
		Fields: auditWriteFields(pw, name)})
	s.reply(c, rid, resp)
}

var (
	errSessionFinal    = errors.New("the session was ended on purpose")
	errStaleCheckpoint = errors.New("a newer checkpoint is already on disk")
)

// finishRAM completes a checkpoint the worker wrote into a memfd: seal it,
// check its size, keep it as the session's RAM checkpoint, and write it to
// disk in the background when the disk interval has passed.
func (s *Session) finishRAM(c *clientConn, rid uint64, pw *pendingWrite, resp *pb.Envelope) {
	// Take the memfd under s.mu: from here on it is this function's, and
	// clearWrite (a session ending meanwhile) no longer closes it under us.
	s.mu.Lock()
	mf, reserved := pw.memfd, pw.ramRes
	pw.memfd, pw.ramRes = nil, 0 // with its RAM reservation, which stays counted until adopted
	s.mu.Unlock()
	var n uint64
	err := errSessionFinal // clearWrite took it first: the session ended
	if mf != nil {
		n, err = sealMemfd(mf)
	}
	if err == nil && (n != pw.expect || n == 0) {
		err = fmt.Errorf("the RAM checkpoint has %d bytes, the worker announced %d", n, pw.expect)
	}
	s.mu.Lock()
	if err == nil && s.final {
		err = errSessionFinal
	}
	s.mu.Unlock()
	if err != nil {
		if mf != nil {
			mf.Close()
		}
		s.srv.releaseRAMReservation(reserved)
		s.srv.logf("session %s: checkpoint not saved: %v", s.hex()[:8], err)
		code := pb.ErrorCode_ERROR_INTERNAL
		if errors.Is(err, errSessionFinal) {
			code = pb.ErrorCode_ERROR_SESSION_LOST
		}
		s.reply(c, rid, &pb.Envelope{End: true, Body: &pb.Envelope_Error{Error: &pb.Error{Code: code,
			Message: s.srv.hidePaths(fmt.Sprintf("the checkpoint was not saved: %v", err))}}})
		return
	}
	rc := &ramCheckpoint{f: mf, gen: pw.generation, bytes: n, created: time.Now()}
	s.mu.Lock()
	s.lastCheckpoint, s.checkpointGen = time.Now(), pw.generation
	s.mu.Unlock()
	if !s.adoptRAM(rc, reserved) {
		// The worker ended meanwhile (lost already ran): write it out now,
		// unless the session was ended on purpose.
		s.mu.Lock()
		final := s.final
		s.mu.Unlock()
		if final {
			s.srv.releaseRAM(rc)
		} else {
			s.persistInBackground(rc, "worker ended", true)
		}
	} else if pw.diskDue {
		s.persistInBackground(rc, "disk interval", false)
	}
	cs := resp.GetCheckpointSaved()
	cs.Bytes, cs.InRam = n, true
	s.srv.audit.Write(audit.Record{Identity: s.Identity.Name, ID: s.Identity.ID, Session: s.hex(), Event: "checkpoint_saved",
		Fields: map[string]any{"bytes": n, "generation": pw.generation, "ram": true, "paused_ms": cs.PausedMs}})
	s.reply(c, rid, resp)
}

func auditWriteFields(pw *pendingWrite, name string) map[string]any {
	f := map[string]any{"bytes": pw.expect}
	if pw.checkpoint {
		f["generation"] = pw.generation
	} else {
		f["name"] = name
	}
	return f
}

// publish makes a finished temporary file the snapshot: sync, size check,
// rename, directory sync. The previous file stays until the rename.
func (s *Session) publish(pw *pendingWrite) error {
	s.mu.Lock()
	done := pw.copied
	s.mu.Unlock()
	// A worker's write waits for reflopd's copy from the pipe; reflopd's own
	// (a RAM checkpoint written out) has none.
	if done != nil {
		if err := waitCopy(s, pw, done); err != nil {
			return err
		}
	}
	f, err := os.Open(pw.tmp)

	if err != nil {
		return err
	}
	err = f.Sync()
	st, serr := f.Stat()
	f.Close()
	if err != nil {
		return fmt.Errorf("sync: %w", err)
	}
	if serr != nil {
		return serr
	}
	if uint64(st.Size()) != pw.expect || pw.expect == 0 {
		return fmt.Errorf("the file has %d bytes, the worker announced %d", st.Size(), pw.expect)
	}
	// Under the lock, so that a session ended on purpose (which deletes its
	// checkpoint) never gets one back from a late rename.
	s.mu.Lock()
	if s.final && pw.checkpoint {
		s.mu.Unlock()
		return errSessionFinal
	}
	// The worker (a disk target) and reflopd (writing a RAM checkpoint
	// out) both publish checkpoints: never replace a newer one.
	if pw.checkpoint && pw.generation != 0 && pw.generation <= s.diskGen {
		s.mu.Unlock()
		return errStaleCheckpoint
	}
	err = os.Rename(pw.tmp, pw.final)
	if err == nil && pw.checkpoint {
		s.diskGen, s.lastDisk = pw.generation, time.Now()
	}
	s.mu.Unlock()
	if err == nil && pw.checkpoint {
		s.srv.noteDiskCheckpoint(s.Identity.ID, time.Now())
	}
	if err != nil {
		return fmt.Errorf("rename: %w", err)
	}
	return syncDir(filepath.Dir(pw.final))
}

// setPipeSize enlarges the snapshot pipe (fewer wakeups; the default works
// too). Through SyscallConn: Fd would make the pipe blocking, and closing it
// would no longer end a copy stuck in a read (waitCopy, clearWrite).
func setPipeSize(pr *os.File) {
	if rc, err := pr.SyscallConn(); err == nil {
		rc.Control(func(fd uintptr) { unix.FcntlInt(fd, unix.F_SETPIPE_SZ, 1<<20) })
	}
}

// waitCopy waits for the copy from the worker's pipe into pw's file.
func waitCopy(s *Session, pw *pendingWrite, done chan error) error {
	select {
	case err := <-done:
		if err != nil {
			return fmt.Errorf("copying the worker's bytes: %w", err)
		}
		return nil
	case <-time.After(copyTimeout):
		s.mu.Lock()
		if pw.pipeR != nil {
			pw.pipeR.Close()
		}
		s.mu.Unlock()
		return fmt.Errorf("the worker did not write the %d bytes it announced within %s", pw.expect, copyTimeout)
	}
}

func syncDir(dir string) error {
	d, err := os.Open(dir)
	if err != nil {
		return err
	}
	defer d.Close()
	if err := d.Sync(); err != nil {
		return fmt.Errorf("sync directory: %w", err)
	}
	return nil
}

// reserveWrite accounts n bytes of a write in progress against the disk rail
// and the identity's storage quota (datasets, snapshots and checkpoints, plus
// every other write in progress). replaced is the file the write replaces.
func (s *Server) reserveWrite(identity string, n, replaced uint64) (pb.ErrorCode, error) {
	return s.reserveWriteQuota(identity, uint64(s.quotaByID(identity).StorageBytes), n, replaced)
}

// reserveRecoveryWrite is reserveWrite for a RAM checkpoint reflopd writes
// out so a session can be recovered (ADR-152): the store counts by the bytes
// it has on disk, not by uploads' declared sizes, so an upload admitted
// before cannot cost an acknowledged checkpoint (ADR-188). The disk floor is
// checked as for any write.
func (s *Server) reserveRecoveryWrite(identity string, n, replaced uint64) (pb.ErrorCode, error) {
	return s.reserveRecoveryWriteQuota(identity, uint64(s.quotaByID(identity).StorageBytes), n, replaced)
}

func (s *Server) reserveRecoveryWriteQuota(identity string, q, n, replaced uint64) (pb.ErrorCode, error) {
	if n > maxWriteBytes {
		return pb.ErrorCode_ERROR_RESOURCE_LIMIT, fmt.Errorf("a write of %d bytes", n)
	}
	var onDisk uint64
	if q > 0 && s.store != nil {
		onDisk = s.store.Usage(identity)
	}
	return s.reserveWriteLocked(identity, q, n, replaced, onDisk)
}

func (s *Server) reserveWriteQuota(identity string, q, n, replaced uint64) (pb.ErrorCode, error) {
	if n > maxWriteBytes {
		return pb.ErrorCode_ERROR_RESOURCE_LIMIT, fmt.Errorf("a write of %d bytes", n)
	}
	// Under the store's lock for the identity, so a dataset upload cannot be
	// admitted between the two checks; the store takes its lock before
	// diskMu (Store.Other), and so does this (ADR-188).
	if q > 0 && s.store != nil {
		var code pb.ErrorCode
		var err error
		s.store.WithReserved(identity, func(inStore uint64) {
			code, err = s.reserveWriteLocked(identity, q, n, replaced, inStore)
		})
		return code, err
	}
	return s.reserveWriteLocked(identity, q, n, replaced, 0)
}

func (s *Server) reserveWriteLocked(identity string, q, n, replaced, inStore uint64) (pb.ErrorCode, error) {
	s.diskMu.Lock()
	defer s.diskMu.Unlock()
	if err := rails.CheckDiskWrite(s.cfg().Rails, s.layout.State, n+s.diskReserved); err != nil {
		return pb.ErrorCode_ERROR_SAFETY_RAIL, err
	}
	if q > 0 {
		used := inStore + dirUsage(s.layout.IdentitySnapshots(identity)) + s.idReserved[identity]
		if used >= replaced {
			used -= replaced
		}
		if used+n > q {
			return pb.ErrorCode_ERROR_QUOTA, fmt.Errorf("storage quota of %s would be exceeded (%s in use, %s more needed)",
				byteStr(q), byteStr(used), byteStr(n))
		}
	}
	s.diskReserved += n
	s.idReserved[identity] += n
	return 0, nil
}

// writeBudget is one identity's allowance of snapshot and checkpoint bytes
// written to disk: about one full state of its device every
// MinCheckpointInterval, two at once (ADR-188). Checkpoints are opt-in and
// at least that far apart; snapshots had no bound, and every write of a
// full state wears the Owner's disk.
type writeBudget struct {
	tokens   float64
	at       time.Time
	lastDisk time.Time // the identity's last checkpoint on disk, any session
}

// stateBytes is the most state a session of this device can hold: the
// GPU's memory, or for a CPU session the host's RAM.
func (s *Session) stateBytes() uint64 {
	if s.Device != nil && s.Device.GPU != nil && s.Device.GPU.MemoryMiB > 0 {
		return s.Device.GPU.MemoryMiB << 20
	}
	if m, err := rails.Memory(); err == nil && m.Total > 0 {
		return m.Total
	}
	return 16 << 30
}

// takeDiskWrite takes n bytes from the identity's disk-write budget, or
// says how long until they are there; a negative wait means never (n is
// more than the budget holds at all).
func (s *Server) takeDiskWrite(identity string, n, state uint64) (time.Duration, bool) {
	rate := float64(state) / config.MinCheckpointInterval.Seconds()
	burst := 2 * float64(state)
	now := time.Now()
	s.diskMu.Lock()
	defer s.diskMu.Unlock()
	if s.writeBudgets == nil {
		s.writeBudgets = map[string]*writeBudget{}
	}
	b := s.writeBudgets[identity]
	if b == nil {
		b = &writeBudget{}
		s.writeBudgets[identity] = b
	}
	if b.at.IsZero() {
		b.tokens, b.at = burst, now // a new budget starts full
	}
	b.tokens = min(burst, b.tokens+now.Sub(b.at).Seconds()*rate)
	b.at = now
	if float64(n) > burst {
		return -1, false // never fits: waiting does not help
	}
	if float64(n) > b.tokens {
		return time.Duration((float64(n) - b.tokens) / rate * float64(time.Second)), false
	}
	b.tokens -= float64(n)
	return 0, true
}

// chargeDiskWrite takes n bytes from the identity's budget whatever is
// left, for a write reflopd makes itself and must not refuse: a RAM
// checkpoint written out for recovery (ADR-152). The budget may go into
// debt, down to one burst, which later snapshots wait out.
func (s *Server) chargeDiskWrite(identity string, n, state uint64) {
	s.takeDiskWrite(identity, 0, state) // refill
	s.diskMu.Lock()
	if b := s.writeBudgets[identity]; b != nil {
		b.tokens = max(b.tokens-float64(n), -2*float64(state))
	}
	s.diskMu.Unlock()
}

// giveDiskWrite returns bytes taken for a write that did not happen.
func (s *Server) giveDiskWrite(identity string, n uint64) {
	s.diskMu.Lock()
	if b := s.writeBudgets[identity]; b != nil {
		b.tokens += float64(n)
	}
	s.diskMu.Unlock()
}

// identityLastDisk is when the identity last had a checkpoint written to
// disk, by any of its sessions.
func (s *Server) identityLastDisk(identity string) time.Time {
	s.diskMu.Lock()
	defer s.diskMu.Unlock()
	if b := s.writeBudgets[identity]; b != nil {
		return b.lastDisk
	}
	return time.Time{}
}

func (s *Server) noteDiskCheckpoint(identity string, at time.Time) {
	s.diskMu.Lock()
	defer s.diskMu.Unlock()
	if s.writeBudgets == nil {
		s.writeBudgets = map[string]*writeBudget{}
	}
	b := s.writeBudgets[identity]
	if b == nil {
		b = &writeBudget{} // its tokens start full at the first write
		s.writeBudgets[identity] = b
	}
	b.lastDisk = at
}

// storageOutsideStore is what an identity's storage quota holds outside the
// dataset store: snapshots and checkpoints on disk and writes of them in
// progress. The store calls it with its own lock held; it takes diskMu.
func (s *Server) storageOutsideStore(identity string) uint64 {
	// The scan and the reservations are read together, under diskMu.
	s.diskMu.Lock()
	defer s.diskMu.Unlock()
	return dirUsage(s.layout.IdentitySnapshots(identity)) + s.idReserved[identity]
}

func (s *Server) releaseWrite(identity string, n uint64) {
	if n == 0 {
		return
	}
	s.diskMu.Lock()
	defer s.diskMu.Unlock()
	s.diskReserved -= min(n, s.diskReserved)
	s.idReserved[identity] -= min(n, s.idReserved[identity])
	if s.idReserved[identity] == 0 {
		delete(s.idReserved, identity)
	}
}

// dirUsage sums the files under dir, leaving out writes in progress
// (".<name>.tmp-…"): their reservation counts them (ADR-188).
func dirUsage(dir string) uint64 {
	var n uint64
	_ = filepath.WalkDir(dir, func(_ string, d fs.DirEntry, err error) error {
		if err == nil && d.Type().IsRegular() && !(strings.HasPrefix(d.Name(), ".") && strings.Contains(d.Name(), ".tmp-")) {
			if fi, err := d.Info(); err == nil {
				n += uint64(fi.Size())
			}
		}
		return nil
	})
	return n
}

func byteStr(n uint64) string { return config.Bytes(n).String() }

// ---------------------------------------------------------------- reads

func (s *Session) restore(c *clientConn, env *pb.Envelope, req *pb.Restore) error {
	if !store.NameRe.MatchString(req.Name) || len(req.Keys) != len(req.Handles) || len(req.Keys) == 0 {
		c.sendErr(env.RequestId, pb.ErrorCode_ERROR_PROTOCOL, "invalid restore request")
		return nil
	}
	for _, k := range req.Keys {
		if why := keyError(k); why != "" {
			c.sendErr(env.RequestId, pb.ErrorCode_ERROR_PROTOCOL, fmt.Sprintf("snapshot key %q: %s", trunc(k, 64), why))
			return nil
		}
	}
	f, err := os.Open(filepath.Join(s.snapshotDir(), req.Name+".safetensors"))
	if err != nil {
		c.sendErr(env.RequestId, pb.ErrorCode_ERROR_PROTOCOL, "no such snapshot")
		return nil
	}
	id := s.newRoute(c, env.RequestId, "restore", func(resp *pb.Envelope) { s.reply(c, env.RequestId, resp) })
	err = s.worker.SendFDs([]byte("restore"), []int{int(f.Fd())})
	f.Close()
	if err == nil {
		err = s.worker.Send(&pb.WorkerEnvelope{Body: &pb.WorkerEnvelope_SnapshotRead{SnapshotRead: &pb.SnapshotRead{
			RequestId: id, Keys: req.Keys, Handles: req.Handles}}})
	}
	if err != nil {
		s.dropRoute(id)
		c.sendErr(env.RequestId, pb.ErrorCode_ERROR_SESSION_LOST, "worker is gone")
	}
	return nil
}

type checkpointMeta struct {
	Generation  uint64 `json:"generation"`
	CreatedUnix int64  `json:"created_unix"`
	Tag         string `json:"tag"`
}

// recoverSession restores another session's last checkpoint into s.
func (s *Session) recoverSession(c *clientConn, env *pb.Envelope, req *pb.RecoverSession) error {
	rid := env.RequestId
	from := req.FromSessionId
	if len(from) != 16 || hex.EncodeToString(from) == s.hex() {
		c.sendErr(rid, pb.ErrorCode_ERROR_PROTOCOL, "bad session id")
		return nil
	}
	// Its newest checkpoint may still be on its way from RAM to disk.
	s.srv.waitPersist(hex.EncodeToString(from), persistWait)
	s.srv.mu.Lock()
	old := s.srv.sessions[hex.EncodeToString(from)]
	ending := s.srv.endingFinal[hex.EncodeToString(from)]
	s.srv.mu.Unlock()
	if old != nil && old.Identity.ID == s.Identity.ID {
		c.sendErr(rid, pb.ErrorCode_ERROR_PROTOCOL, "that session is still running: resume it instead")
		return nil
	}
	if ending {
		// Ended on purpose (reflopd kill, revoke, unpair, CloseSession):
		// its checkpoint is being deleted.
		c.sendErr(rid, pb.ErrorCode_ERROR_UNKNOWN_SESSION, "that session was ended and has no checkpoint")
		return nil
	}
	// The path comes from the caller's own identity: another identity's
	// checkpoints are not reachable (I7, I8).
	path := checkpointPath(s.checkpointDir(), from)
	f, err := os.Open(path)
	if err != nil {
		c.sendErr(rid, pb.ErrorCode_ERROR_UNKNOWN_SESSION, "no checkpoint of that session: none was saved, or the "+
			"session was ended on purpose (reflopd kill, revoke, unpair or CloseSession), which deletes it")
		return nil
	}
	fail := func(msg string) error {
		f.Close()
		c.sendErr(rid, pb.ErrorCode_ERROR_PROTOCOL, "checkpoint file: "+msg)
		return nil
	}
	st, err := f.Stat()
	if err != nil {
		return fail(err.Error())
	}
	hdr, err := store.ParseSnapshot(f, st.Size(), s.srv.cfg().Limits.MaxTensorNumel)
	if err != nil {
		return fail(err.Error())
	}
	m, ok := hdr[metaKey]
	if !ok || m.DType != "U8" || m.End-m.Begin > maxMetaBytes {
		return fail("missing or invalid metadata")
	}
	raw := make([]byte, m.End-m.Begin)
	hl := make([]byte, 8)
	if _, err := f.ReadAt(hl, 0); err != nil {
		return fail(err.Error())
	}
	start := int64(8) + int64(leU64(hl))
	if _, err := f.ReadAt(raw, start+m.Begin); err != nil {
		return fail(err.Error())
	}
	var meta checkpointMeta
	if err := json.Unmarshal(raw, &meta); err != nil {
		return fail("invalid metadata")
	}
	tag, err := base64.StdEncoding.DecodeString(meta.Tag)
	if err != nil || len(tag) > maxTagBytes {
		return fail("invalid tag")
	}
	type ent struct {
		key string
		h   []byte
		t   store.STTensor
	}
	var ents []ent
	for k, t := range hdr {
		if strings.HasPrefix(k, reservedPrefix) {
			continue
		}
		h, err := hex.DecodeString(k)
		if err != nil || len(h) != 16 || hex.EncodeToString(h) != k {
			return fail("a tensor name is not a handle")
		}
		ents = append(ents, ent{k, h, t})
	}
	sort.Slice(ents, func(i, j int) bool { return ents[i].key < ents[j].key })
	out := &pb.SessionRecovered{Tag: tag, Generation: meta.Generation, CreatedUnix: meta.CreatedUnix}
	read := &pb.SnapshotRead{RestoreRng: true}
	for _, e := range ents {
		read.Keys = append(read.Keys, e.key)
		read.Handles = append(read.Handles, e.h)
		out.Handles = append(out.Handles, e.h)
		out.Metas = append(out.Metas, &pb.TensorMeta{Dtype: store.SnapshotDTypeToPB[e.t.DType], Shape: e.t.Shape})
	}
	id := s.newRoute(c, rid, "recover", func(resp *pb.Envelope) {
		if resp.GetRestored() == nil {
			s.reply(c, rid, resp)
			return
		}
		// The checkpoint now belongs to this session: a second failure
		// before this session's own first checkpoint can recover again.
		s.mu.Lock()
		if !s.final {
			if err := os.Rename(path, checkpointPath(s.checkpointDir(), s.ID[:])); err == nil {
				s.checkpointGen, s.diskGen = meta.Generation, meta.Generation
			}
		}
		s.mu.Unlock()
		s.srv.audit.Write(audit.Record{Identity: s.Identity.Name, ID: s.Identity.ID, Session: s.hex(), Event: "session_recovered",
			Fields: map[string]any{"from": hex.EncodeToString(from), "generation": meta.Generation, "handles": len(out.Handles)}})
		s.reply(c, rid, &pb.Envelope{End: true, Body: &pb.Envelope_SessionRecovered{SessionRecovered: out}})
	})
	read.RequestId = id
	err = s.worker.SendFDs([]byte("restore"), []int{int(f.Fd())})
	f.Close()
	if err == nil {
		err = s.worker.Send(&pb.WorkerEnvelope{Body: &pb.WorkerEnvelope_SnapshotRead{SnapshotRead: read}})
	}
	if err != nil {
		s.dropRoute(id)
		c.sendErr(rid, pb.ErrorCode_ERROR_SESSION_LOST, "worker is gone")
	}
	return nil
}

func leU64(b []byte) uint64 {
	var v uint64
	for i := 7; i >= 0; i-- {
		v = v<<8 | uint64(b[i])
	}
	return v
}

// ---------------------------------------------------------------- lifecycle

// deleteCheckpoint removes the session's checkpoint: it was ended on purpose.
func (s *Session) deleteCheckpoint() {
	p := checkpointPath(s.checkpointDir(), s.ID[:])
	if err := os.Remove(p); err == nil {
		s.srv.audit.Write(audit.Record{Identity: s.Identity.Name, ID: s.Identity.ID, Session: s.hex(), Event: "checkpoint_deleted"})
	}
}

// closeFinal ends a session on purpose (Owner kill, revoke, unpair,
// CloseSession): its checkpoint is deleted and can never be published
// again, so the session cannot be revived.
func (s *Session) closeFinal(why string) {
	s.mu.Lock()
	s.final = true
	s.mu.Unlock()
	// Marked before it leaves the session table and until its checkpoint
	// is gone: RecoverSession refuses it in between (ADR-184).
	s.srv.mu.Lock()
	if s.srv.endingFinal == nil {
		s.srv.endingFinal = map[string]bool{}
	}
	s.srv.endingFinal[s.hex()] = true
	s.srv.mu.Unlock()
	defer func() {
		s.srv.mu.Lock()
		delete(s.srv.endingFinal, s.hex())
		s.srv.mu.Unlock()
	}()
	s.close(why)
	s.deleteCheckpoint()
}

// sweepCheckpoints deletes checkpoints of ended sessions after
// checkpointKeep, and temporary files left by a crash.
// removeLeftoverWrites deletes snapshot and checkpoint writes a previous
// run left unfinished (".<name>.tmp-…"). The quota counts a write in
// progress by its reservation, not its file (dirUsage), so at start, before
// any write is admitted, such a file belongs to nothing (ADR-188).
func removeLeftoverWrites(snapshots string) {
	ids, _ := os.ReadDir(snapshots)
	for _, id := range ids {
		for _, dir := range []string{filepath.Join(snapshots, id.Name()), filepath.Join(snapshots, id.Name(), checkpointsDir)} {
			ents, _ := os.ReadDir(dir)
			for _, e := range ents {
				if n := e.Name(); e.Type().IsRegular() && strings.HasPrefix(n, ".") && strings.Contains(n, ".tmp-") {
					os.Remove(filepath.Join(dir, n))
				}
			}
		}
	}
}

func (s *Server) sweepCheckpoints() {
	live := map[string]bool{}
	for _, sess := range s.allSessions() {
		live[sess.hex()+".safetensors"] = true
	}
	ids, _ := os.ReadDir(s.layout.Snapshots())
	for _, id := range ids {
		for _, dir := range []string{filepath.Join(s.layout.Snapshots(), id.Name()), filepath.Join(s.layout.Snapshots(), id.Name(), checkpointsDir)} {
			ents, _ := os.ReadDir(dir)
			for _, e := range ents {
				fi, err := e.Info()
				if err != nil || !fi.Mode().IsRegular() {
					continue
				}
				n := e.Name()
				age := time.Since(fi.ModTime())
				stale := strings.HasPrefix(n, ".") && strings.Contains(n, ".tmp-") && age > time.Hour
				if filepath.Base(dir) == checkpointsDir && !strings.HasPrefix(n, ".") && !live[n] && age > checkpointKeep {
					stale = true
				}
				if stale {
					os.Remove(filepath.Join(dir, n))
				}
			}
		}
	}
}

// ---------------------------------------------------------------- routes

func (s *Session) newRoute(c *clientConn, rid uint64, kind string, done func(*pb.Envelope)) uint64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.nextID++
	s.routes[s.nextID] = &route{gen: c.gen, rid: rid, kind: kind, start: time.Now(), onDone: done}
	return s.nextID
}

func (s *Session) dropRoute(id uint64) {
	s.mu.Lock()
	delete(s.routes, id)
	s.mu.Unlock()
}

// reply answers a snapshot, checkpoint, restore or recovery request when it
// ends, which can be long after it started. Like deliver, it answers only
// the connection that sent the request, and only while it is still the
// session's: after a reconnect, the old request is gone.
func (s *Session) reply(c *clientConn, rid uint64, env *pb.Envelope) {
	s.mu.Lock()
	cur := s.conn
	s.mu.Unlock()
	if cur != c {
		return
	}
	out := &pb.Envelope{RequestId: rid, End: true, Body: env.Body}
	_ = c.send(out)
}

// ---------------------------------------------------------------- admin

func (c *clientConn) snapshotAdmin(env *pb.Envelope) error {
	dir := c.srv.layout.IdentitySnapshots(c.identity.ID)
	switch b := env.Body.(type) {
	case *pb.Envelope_ListSnapshots:
		ents, _ := os.ReadDir(dir)
		out := &pb.SnapshotList{}
		for _, e := range ents {
			n := e.Name()
			if filepath.Ext(n) != ".safetensors" || n[0] == '.' || !e.Type().IsRegular() {
				continue
			}
			fi, err := e.Info()
			if err != nil {
				continue
			}
			out.Snapshots = append(out.Snapshots, &pb.SnapshotInfo{Name: n[:len(n)-len(".safetensors")],
				Bytes: uint64(fi.Size()), CreatedUnix: fi.ModTime().Unix()})
		}
		return c.send(&pb.Envelope{RequestId: env.RequestId, End: true, Body: &pb.Envelope_SnapshotList{SnapshotList: out}})
	case *pb.Envelope_DeleteSnapshot:
		if !store.NameRe.MatchString(b.DeleteSnapshot.Name) {
			c.sendErr(env.RequestId, pb.ErrorCode_ERROR_PROTOCOL, "invalid snapshot name")
			return nil
		}
		if err := os.Remove(filepath.Join(dir, b.DeleteSnapshot.Name+".safetensors")); err != nil {
			c.sendErr(env.RequestId, pb.ErrorCode_ERROR_PROTOCOL, "no such snapshot")
			return nil
		}
		return c.send(&pb.Envelope{RequestId: env.RequestId, End: true, Body: &pb.Envelope_Freed{Freed: &pb.Freed{}}})
	case *pb.Envelope_DescribeSnapshot:
		name := b.DescribeSnapshot.Name
		if !store.NameRe.MatchString(name) {
			c.sendErr(env.RequestId, pb.ErrorCode_ERROR_PROTOCOL, "invalid snapshot name")
			return nil
		}
		f, err := os.Open(filepath.Join(dir, name+".safetensors"))
		if err != nil {
			c.sendErr(env.RequestId, pb.ErrorCode_ERROR_PROTOCOL, "no such snapshot")
			return nil
		}
		defer f.Close()
		st, err := f.Stat()
		if err != nil {
			c.sendErr(env.RequestId, pb.ErrorCode_ERROR_INTERNAL, err.Error())
			return nil
		}
		hdr, err := store.ParseSnapshot(f, st.Size(), c.srv.cfg().Limits.MaxTensorNumel)
		if err != nil {
			c.sendErr(env.RequestId, pb.ErrorCode_ERROR_PROTOCOL, "snapshot file: "+err.Error())
			return nil
		}
		keys := make([]string, 0, len(hdr))
		for k := range hdr {
			if keyError(k) == "" {
				keys = append(keys, k)
			}
		}
		sort.Strings(keys)
		out := &pb.SnapshotDescription{Name: name, Bytes: uint64(st.Size()), Keys: keys}
		for _, k := range keys {
			out.Metas = append(out.Metas, &pb.TensorMeta{Dtype: store.SnapshotDTypeToPB[hdr[k].DType], Shape: hdr[k].Shape})
		}
		return c.send(&pb.Envelope{RequestId: env.RequestId, End: true, Body: &pb.Envelope_SnapshotDescription{SnapshotDescription: out}})
	}
	return nil
}
