// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bufio"
	"bytes"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"crypto/tls"
	"crypto/x509"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"os/user"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/crypto/ssh"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/pkg/wire"
)

const maxFrame = 64 << 20

// maxResponseBytes caps one fetch, whatever the server sends (SEC_SWEEP M3).
const maxResponseBytes = 16 << 30

type serverEntry struct {
	Name        string   `json:"name"`
	Transport   string   `json:"transport"`
	Addresses   []string `json:"addresses"`
	Fingerprint string   `json:"fingerprint"`
	Identity    string   `json:"identity"`
	IdentityID  string   `json:"identity_id"`
	SSHPort     *int     `json:"ssh_port"`
	SSHHostKeys []string `json:"ssh_host_keys"`
	Extra       any      `json:"extra"`
	GPUUUID     string   `json:"gpu_uuid"`
	KeyID       string   `json:"key_id"`

	dir string // the configuration directory it came from
}

// configDir is the directory of the client's configuration, found as the
// Python client finds it. Without HOME it is under the account's home
// directory, never under the current one, where other users may write.
func configDir() (string, error) {
	if h := os.Getenv("REFLOP_CLIENT_HOME"); h != "" {
		return h, nil
	}
	if x := os.Getenv("XDG_CONFIG_HOME"); x != "" {
		return filepath.Join(x, "reflop"), nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		u, uerr := user.Current()
		if uerr != nil {
			return "", fmt.Errorf("no home directory (%v; %v): set HOME or REFLOP_CLIENT_HOME", err, uerr)
		}
		home = u.HomeDir
	}
	if !filepath.IsAbs(home) {
		return "", fmt.Errorf("the home directory %q is not an absolute path: set HOME or REFLOP_CLIENT_HOME", home)
	}
	return filepath.Join(home, ".config", "reflop"), nil
}

func loadServer(name string) (*serverEntry, error) {
	dir, err := configDir()
	if err != nil {
		return nil, err
	}
	b, err := os.ReadFile(filepath.Join(dir, "servers.json"))
	if err != nil {
		return nil, errors.New("no paired servers: run `reflop pair <invite-code>` first")
	}
	var cfg struct {
		Default     string                  `json:"default"`
		Servers     map[string]*serverEntry `json:"servers"`
		GPUPairings map[string]*serverEntry `json:"gpu_pairings"`
	}
	if err := json.Unmarshal(b, &cfg); err != nil {
		return nil, fmt.Errorf("servers.json: %w", err)
	}
	if name == "" {
		name = os.Getenv("REFLOP_SERVER")
	}
	if name == "" {
		name = cfg.Default
	}
	if name == "" && len(cfg.GPUPairings) != 0 {
		return nil, errors.New("no default pairing; run reflop use <name>")
	}
	e := cfg.Servers[name]
	if scoped := cfg.GPUPairings[name]; scoped != nil {
		if e != nil || scoped.GPUUUID == "" || scoped.KeyID == "" {
			return nil, errors.New("servers.json: invalid GPU pairing")
		}
		e = scoped
	}
	if e == nil {
		return nil, fmt.Errorf("no paired server named %q", name)
	}
	e.dir = dir
	return e, nil
}

func (e *serverEntry) keyPath() string {
	if e.KeyID == "" {
		return filepath.Join(e.dir, "id_ed25519")
	}
	return filepath.Join(e.dir, "gpu-keys", e.KeyID)
}

func loadKey(p string) (ed25519.PrivateKey, error) {
	st, err := os.Stat(p)
	if err != nil {
		return nil, fmt.Errorf("%s not found; on macOS the key is in the Keychain: run `reflop key --write-file` once", p)
	}
	if st.Mode().Perm()&0o077 != 0 {
		return nil, fmt.Errorf("%s is readable by other users; chmod 600 it", p)
	}
	b, err := os.ReadFile(p)
	if err != nil {
		return nil, err
	}
	k, err := ssh.ParseRawPrivateKey(b)
	if err != nil {
		return nil, fmt.Errorf("identity key: %w", err)
	}
	switch v := k.(type) {
	case ed25519.PrivateKey:
		return v, nil
	case *ed25519.PrivateKey:
		return *v, nil
	}
	return nil, errors.New("identity key is not Ed25519")
}

type conn struct {
	rw     io.ReadWriteCloser
	r      *wire.Reader
	w      *wire.Writer
	caps   *pb.ServerCapabilities
	device *pb.Device
	chunk  int

	// mu serializes request/response exchanges: a session may be used from
	// several threads, and there is one reader. It guards nextID and broken.
	mu     sync.Mutex
	nextID uint64
	// broken is why the connection can no longer be used (lost, timed out
	// or closed); every later exchange returns it.
	broken  error
	dead    atomic.Bool // broken is set; read without mu
	closing atomic.Bool // reflop_close has started

	// The dtype and shape of the handles this connection made (uploads and
	// graph outputs), so a size-only reflop_fetch needs no request and a
	// fetched tensor can be checked, and of each registered graph's
	// declared outputs. The server checks declared output metas, so a
	// graph's outputs are what it declares. Only metas tensorBytes takes
	// are kept.
	metasMu  sync.Mutex
	metas    map[[16]byte]*pb.TensorMeta
	outMetas map[[32]byte][]*pb.TensorMeta
}

func (c *conn) setMeta(h [16]byte, m *pb.TensorMeta) {
	c.metasMu.Lock()
	defer c.metasMu.Unlock()
	if c.metas == nil {
		c.metas = map[[16]byte]*pb.TensorMeta{}
	}
	c.metas[h] = m
}

// meta is a handle's dtype and shape, or nil if this connection does not
// know them.
func (c *conn) meta(h []byte) *pb.TensorMeta {
	if len(h) != 16 {
		return nil
	}
	c.metasMu.Lock()
	defer c.metasMu.Unlock()
	return c.metas[[16]byte(h)]
}

// size is a handle's byte size if this connection knows it and still works.
func (c *conn) size(h []byte) (uint64, bool) {
	if c.dead.Load() {
		return 0, false // the caller then asks, and gets the reason
	}
	m := c.meta(h)
	if m == nil {
		return 0, false
	}
	n, err := tensorBytes(m)
	return n, err == nil
}

// register registers a graph and remembers its declared outputs.
func (c *conn) register(g *pb.Graph) ([]byte, error) {
	metas := g.OutputMeta
	for _, m := range metas {
		if _, err := tensorBytes(m); err != nil {
			metas = nil // unknown: size queries ask the server
			break
		}
	}
	r, err := c.call(&pb.Envelope{Body: &pb.Envelope_RegisterGraph{RegisterGraph: &pb.RegisterGraph{Graph: g}}})
	if err != nil {
		return nil, err
	}
	if r.GetGraphRegistered() == nil {
		return nil, c.reject(errReply)
	}
	h := r.GetGraphRegistered().GetGraphHash()
	if len(h) == 32 {
		c.metasMu.Lock()
		if c.outMetas == nil {
			c.outMetas = map[[32]byte][]*pb.TensorMeta{}
		}
		if metas != nil {
			c.outMetas[[32]byte(h)] = metas
		} else {
			delete(c.outMetas, [32]byte(h))
		}
		c.metasMu.Unlock()
	}
	return h, nil
}

// execute runs a registered graph on input handles and stores its outputs
// in nOut new handles.
func (c *conn) execute(graphHash []byte, inputs [][]byte, nOut int) ([][16]byte, error) {
	ex := &pb.Execute{GraphHash: graphHash}
	for _, h := range inputs {
		ex.Bindings = append(ex.Bindings, &pb.Binding{Value: &pb.Binding_Handle{Handle: h}})
	}
	out := make([][16]byte, nOut)
	for i := range out {
		out[i] = c.newHandle()
		ex.Outputs = append(ex.Outputs, &pb.OutputSpec{Kind: pb.OutputSpec_KIND_STORE, Handle: out[i][:]})
	}
	r, err := c.call(&pb.Envelope{Body: &pb.Envelope_Execute{Execute: ex}})
	if err != nil {
		return nil, err
	}
	if r.GetExecuteResult() == nil {
		return nil, c.reject(errReply)
	}
	if len(graphHash) == 32 {
		c.metasMu.Lock()
		metas := c.outMetas[[32]byte(graphHash)]
		c.metasMu.Unlock()
		if len(metas) == nOut {
			for i, h := range out {
				c.setMeta(h, metas[i])
			}
		}
	}
	return out, nil
}

// free frees a handle on the server and forgets its dtype and shape.
func (c *conn) free(h []byte) error {
	return c.exchange(controlTimeout, func(id uint64) error {
		r, err := c.roundTrip(id, &pb.Envelope{Body: &pb.Envelope_Free{Free: &pb.Free{Handles: [][]byte{h}}}})
		if err != nil {
			return err
		}
		if r.GetFreed() == nil {
			return errReply
		}
		// Only now, still in this call's turn: a fetch that came first, or
		// one after a refused free, checks what it gets.
		if len(h) == 16 {
			c.metasMu.Lock()
			delete(c.metas, [16]byte(h))
			c.metasMu.Unlock()
		}
		return nil
	})
}

// pipeRW is an ssh child process. Its stdout and stderr are pipes this
// process owns, not exec's, so reaping ssh never closes stdout under a
// reader that still has frames to read.
type pipeRW struct {
	io.Reader
	in     io.WriteCloser
	out    *os.File
	cmd    *exec.Cmd
	exited chan struct{} // closed once ssh is reaped
	stderr *sshStderr
	once   sync.Once
}

func (p *pipeRW) Write(b []byte) (int, error) { return p.in.Write(b) }

// Close kills ssh and reaps it, so no zombie or pipe is left behind.
func (p *pipeRW) Close() error {
	p.once.Do(func() {
		p.in.Close()
		p.cmd.Process.Kill() // fails harmlessly if ssh already exited
		<-p.exited
		p.out.Close()
	})
	return nil
}

// sshStderr keeps the last lines ssh wrote to stderr, as the Python
// client's SshStderr does (ADR-026): why ssh failed (host key, "Permission
// denied (publickey)", DNS) is only said there. The text is untrusted:
// bounded, sanitized, and only ever shown in an error message.
type sshStderr struct {
	mu    sync.Mutex
	lines []string
	done  chan struct{} // closed at EOF
}

const sshStderrLines, sshStderrLineBytes = 8, 300

func newSSHStderr(r io.ReadCloser) *sshStderr {
	e := &sshStderr{done: make(chan struct{})}
	go func() {
		defer close(e.done)
		defer r.Close()
		var partial []byte
		buf := make([]byte, 4096)
		for {
			n, err := r.Read(buf)
			partial = append(partial, buf[:n]...)
			for {
				i := bytes.IndexByte(partial, '\n')
				if i < 0 {
					break
				}
				e.add(partial[:i])
				partial = partial[i+1:]
			}
			// Keep the start of an overlong line, drop the rest of it.
			if len(partial) > sshStderrLineBytes {
				partial = partial[:sshStderrLineBytes:sshStderrLineBytes]
			}
			if err != nil {
				e.add(partial)
				return
			}
		}
	}()
	return e
}

func (e *sshStderr) add(raw []byte) {
	if len(raw) > sshStderrLineBytes {
		raw = raw[:sshStderrLineBytes]
	}
	line := strings.TrimSpace(sanitize(strings.ToValidUTF8(string(raw), "\uFFFD")))
	if line == "" {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	e.lines = append(e.lines, line)
	if len(e.lines) > sshStderrLines {
		e.lines = e.lines[len(e.lines)-sshStderrLines:]
	}
}

// text is the kept lines joined by "; ". It waits up to wait for ssh to
// finish writing: its stdout can close before its stderr is read.
func (e *sshStderr) text(wait time.Duration) string {
	select {
	case <-e.done:
	case <-time.After(wait):
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	return strings.Join(e.lines, "; ")
}

func dial(e *serverEntry, fp []byte) (io.ReadWriteCloser, error) {
	if e.Transport == "ssh" {
		bin := os.Getenv("REFLOP_SSH_COMMAND")
		if bin == "" {
			bin = "ssh"
		}
		// The same options as the Python client (SEC_SWEEP L6).
		args := []string{"-T", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "-o", "IdentitiesOnly=yes",
			"-o", "ForwardAgent=no", "-o", "ForwardX11=no", "-o", "ClearAllForwardings=yes",
			"-o", "PermitLocalCommand=no", "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no"}
		pinned, err := pinnedHostArgs(e)
		if err != nil {
			return nil, err
		}
		args = append(args, pinned...)
		args = append(args, "-i", e.keyPath())
		if e.SSHPort != nil {
			args = append(args, "-p", fmt.Sprint(*e.SSHPort))
		}
		if len(e.Addresses) == 0 {
			return nil, errors.New("servers.json: no SSH target")
		}
		args = append(args, "--", e.Addresses[0], "reflop-stdio")
		return startSSH(bin, args)
	}
	cfg := &tls.Config{
		MinVersion:         tls.VersionTLS13,
		NextProtos:         []string{"reflop/1"},
		InsecureSkipVerify: true, // replaced by the pinned SPKI check
		VerifyConnection: func(cs tls.ConnectionState) error {
			if len(cs.PeerCertificates) == 0 {
				return errors.New("no server certificate")
			}
			got := sha256.Sum256(cs.PeerCertificates[0].RawSubjectPublicKeyInfo)
			if subtle.ConstantTimeCompare(got[:], fp) != 1 {
				return errors.New("the server presented a different key than the one pinned at pairing; nothing was sent")
			}
			return nil
		},
	}
	var last error
	for _, a := range e.Addresses {
		d := &net.Dialer{Timeout: 15 * time.Second}
		c, err := tls.DialWithDialer(d, "tcp", a, cfg)
		if err == nil {
			return c, nil
		}
		last = err
	}
	return nil, fmt.Errorf("could not reach the server: %v", last)
}

func startSSH(bin string, args []string) (*pipeRW, error) {
	cmd := exec.Command(bin, args...)
	in, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	outR, outW, err := os.Pipe()
	if err != nil {
		in.Close()
		return nil, err
	}
	errR, errW, err := os.Pipe()
	if err != nil {
		in.Close()
		outR.Close()
		outW.Close()
		return nil, err
	}
	cmd.Stdout, cmd.Stderr = outW, errW
	err = cmd.Start()
	outW.Close()
	errW.Close()
	if err != nil {
		in.Close()
		outR.Close()
		errR.Close()
		return nil, err
	}
	p := &pipeRW{Reader: bufio.NewReader(outR), in: in, out: outR, cmd: cmd, exited: make(chan struct{}),
		stderr: newSSHStderr(errR)}
	go func() { cmd.Wait(); close(p.exited) }()
	return p, nil
}

// How long a control request may wait for its answer (ADR-094), as in the
// Python client. Register, execute, upload and fetch have no limit: they
// can wait for other Guests, an Owner pause or a large tensor.
var (
	handshakeTimeout = 60 * time.Second
	openTimeout      = 300 * time.Second
	controlTimeout   = 60 * time.Second // free and close
)

func connect(server, device string) (*conn, error) {
	e, err := loadServer(server)
	if err != nil {
		return nil, err
	}
	if e.KeyID != "" {
		if keyID, err := hex.DecodeString(e.KeyID); err != nil || len(keyID) != sha256.Size {
			return nil, errors.New("servers.json: invalid pairing key identifier")
		}
	}
	key, err := loadKey(e.keyPath())
	if err != nil {
		return nil, err
	}
	fp, err := hex.DecodeString(e.Fingerprint)
	if err != nil || len(fp) != 32 {
		return nil, errors.New("servers.json: bad fingerprint")
	}
	rw, err := dial(e, fp)
	if err != nil {
		return nil, err
	}
	opened := false
	defer func() { // on an error, and on a panic, which reflop_connect recovers
		if !opened {
			rw.Close()
		}
	}()
	c := &conn{rw: rw, r: wire.NewReader(rw, maxFrame+(1<<20)), w: wire.NewWriter(rw, maxFrame), chunk: 4 << 20}
	hr, err := c.callTimeout(&pb.Envelope{Body: &pb.Envelope_Hello{Hello: &pb.Hello{ProtocolVersions: []uint32{1},
		OpsetVersions: []uint32{1}, ClientKind: "c", ClientVersion: version}}}, handshakeTimeout)
	if err != nil {
		var lost *lostError
		if e.Transport == "ssh" && errors.As(err, &lost) && !lost.timedOut {
			return nil, fmt.Errorf("ssh to %s closed before the reflop handshake%s. If sshd rejected this machine's "+
				"key, the Owner has probably unpaired you: run `reflop unpair %s` to forget this server. "+
				"`reflop doctor` checks the connection", e.Addresses[0], lost.diag, e.Name)
		}
		return nil, err
	}
	h := hr.GetHelloResponse()
	if h == nil || subtle.ConstantTimeCompare(h.ServerKeyFingerprint, fp) != 1 {
		return nil, errors.New("server key mismatch")
	}
	pub := key.Public().(ed25519.PublicKey)
	msg := append(append(append([]byte("reflop-auth-v1\x00"), h.ServerNonce...), fp...), pub...)
	ar, err := c.callTimeout(&pb.Envelope{Body: &pb.Envelope_Authenticate{Authenticate: &pb.Authenticate{
		PublicKey: pub, Signature: ed25519.Sign(key, msg)}}}, handshakeTimeout)
	if err != nil {
		var re *remoteError
		if errors.As(err, &re) && re.Code == pb.ErrorCode_ERROR_UNAUTHENTICATED {
			return nil, fmt.Errorf("%w: %s no longer accepts this machine's key (the Owner revoked or unpaired %q); "+
				"run `reflop unpair %s` to forget it", err, e.Name, e.Identity, e.Name)
		}
		return nil, err
	}
	result := ar.GetAuthResult()
	if result == nil || result.GpuUuid != e.GPUUUID ||
		(e.GPUUUID != "" && (len(result.IdentityId) != 16 || hex.EncodeToString(result.IdentityId) != e.IdentityID)) {
		return nil, errors.New("the authenticated identity or GPU does not match the pairing")
	}
	c.caps = result.Capabilities
	c.chunk = uploadChunk(c.caps.GetLimits())
	for _, want := range kinds(device, e.GPUUUID != "") {
		for _, d := range c.caps.GetDevices() {
			// The server may leave the device out: d.Device is nil then.
			if dev := d.GetDevice(); dev != nil && dev.Kind == want && c.device == nil {
				c.device = dev
			}
		}
	}
	if c.device == nil {
		if e.GPUUUID != "" && device != "cpu" {
			return nil, fmt.Errorf("the paired GPU %q is unavailable", e.Name)
		}
		return nil, fmt.Errorf("the server has no %s device", device)
	}
	// libreflop never predicts output layouts, so it cannot mispredict them (GH#237).
	or, err := c.callTimeout(&pb.Envelope{Body: &pb.Envelope_OpenSession{OpenSession: &pb.OpenSession{Device: c.device, CapabilityMetas: true}}},
		openTimeout)
	if err != nil {
		return nil, err
	}
	if or.GetSessionOpened() == nil {
		return nil, c.reject(errReply)
	}
	opened = true
	return c, nil
}

func kinds(device string, gpuScoped bool) []pb.DeviceKind {
	if device == "cpu" {
		return []pb.DeviceKind{pb.DeviceKind_DEVICE_CPU}
	}
	if device == "cuda" || gpuScoped {
		return []pb.DeviceKind{pb.DeviceKind_DEVICE_CUDA}
	}
	return []pb.DeviceKind{pb.DeviceKind_DEVICE_CUDA, pb.DeviceKind_DEVICE_CPU}
}

// remoteError is an Error the server sent.
type remoteError struct {
	Code pb.ErrorCode
	Msg  string
}

func (e *remoteError) Error() string { return fmt.Sprintf("[%s] %s", e.Code.String(), e.Msg) }

// lostError is a connection that can no longer be used: the server went
// away, or did not answer in time and was cut off.
type lostError struct {
	err      error
	diag     string // " (ssh: ...)" or ""
	timedOut bool
}

func (e *lostError) Error() string {
	if e.timedOut {
		return e.err.Error()
	}
	return "connection lost: " + e.err.Error() + e.diag
}

func (e *lostError) Unwrap() error { return e.err }

var errClosed = errors.New("the session is closed")

// errReply is an answer of a kind the request does not have.
var errReply = errors.New("the server sent an unexpected response")

// exchange runs one request/response exchange with a fresh request id,
// one at a time per connection (#96). With a timeout, a server that does
// not answer in time gets its connection closed, which unblocks the read
// (#101). A transport failure breaks the connection for good: the stream
// may stop mid-frame, and a timed-out answer may still arrive.
func (c *conn) exchange(timeout time.Duration, f func(id uint64) error) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.broken != nil {
		return c.broken
	}
	c.nextID++
	var fired chan struct{}
	var timer *time.Timer
	if timeout > 0 {
		fired = make(chan struct{})
		timer = time.AfterFunc(timeout, func() { c.rw.Close(); close(fired) })
	}
	done := false
	defer func() {
		if !done { // f panicked; the exported function recovers it
			if timer != nil {
				timer.Stop()
			}
			c.end(&lostError{err: errors.New("an earlier call failed inside libreflop")})
		}
	}()
	err := f(c.nextID)
	done = true
	if timer != nil && !timer.Stop() {
		<-fired
		return c.end(&lostError{err: fmt.Errorf("the server did not answer within %s; the connection is closed", timeout),
			timedOut: true})
	}
	if l := (*lostError)(nil); errors.As(err, &l) {
		if c.closing.Load() {
			return c.end(errClosed) // reflop_close cut this call off
		}
		return c.end(l)
	}
	if r := (*remoteError)(nil); err != nil && !errors.As(err, &r) {
		// f refused the answer. The rest of it may still be on its way, and
		// a server that sends it does not read the next request.
		c.end(&lostError{err: err})
	}
	return err
}

// end closes the connection; every later exchange returns why. The caller
// holds c.mu.
func (c *conn) end(why error) error {
	c.broken = why
	c.dead.Store(true)
	c.rw.Close()
	return why
}

// reject ends the connection after an answer that err says is wrong, and
// returns err.
func (c *conn) reject(err error) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.broken == nil {
		c.end(&lostError{err: err})
	}
	return err
}

// lost wraps a read or write failure, with what ssh said about it.
func (c *conn) lost(err error) error {
	l := &lostError{err: err}
	if p, ok := c.rw.(*pipeRW); ok {
		if t := p.stderr.text(time.Second); t != "" {
			l.diag = " (ssh: " + t + ")"
		}
	}
	return l
}

// shutdown closes the connection. Exchanges waiting for it then fail.
func (c *conn) shutdown() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.end(errClosed)
}

// closeSession ends the server session and closes the connection. It
// returns within about controlTimeout: if another thread's call still
// holds the connection by then, the connection is closed under it and
// that call fails with errClosed.
func (c *conn) closeSession() {
	c.closing.Store(true)
	cut := time.AfterFunc(controlTimeout, func() { c.rw.Close() })
	defer cut.Stop()
	c.callTimeout(&pb.Envelope{Body: &pb.Envelope_CloseSession{CloseSession: &pb.CloseSession{}}}, controlTimeout)
	c.shutdown()
}

// call sends a request and waits for its response, which is one frame for
// every request but a fetch.
func (c *conn) call(env *pb.Envelope) (*pb.Envelope, error) { return c.callTimeout(env, 0) }

func (c *conn) callTimeout(env *pb.Envelope, timeout time.Duration) (*pb.Envelope, error) {
	var reply *pb.Envelope
	err := c.exchange(timeout, func(id uint64) (err error) {
		reply, err = c.roundTrip(id, env)
		return err
	})
	if err != nil {
		return nil, err
	}
	return reply, nil
}

// roundTrip sends env as request id and reads its answer; the caller holds
// c.mu.
func (c *conn) roundTrip(id uint64, env *pb.Envelope) (*pb.Envelope, error) {
	env.RequestId = id
	if err := c.w.Write(env); err != nil {
		return nil, c.lost(err)
	}
	r, err := c.next(id)
	if err == nil && r.GetGuardsPassed() != nil && env.GetExecute() != nil {
		return c.next(id) // the graph's guards all held (ADR-124); its result follows
	}
	return r, err
}

// next reads the next frame that answers request id; the caller holds c.mu.
// One frame is kept at a time, so a reply costs no more than a frame.
func (c *conn) next(id uint64) (*pb.Envelope, error) {
	for {
		r := &pb.Envelope{}
		if err := c.r.Read(r); err != nil {
			return nil, c.lost(err)
		}
		if r.GetEvent() != nil || r.RequestId != id {
			continue // events are informational; unknown ids are ignored
		}
		if e := r.GetError(); e != nil {
			return nil, &remoteError{Code: e.Code, Msg: sanitize(e.Message)}
		}
		return r, nil
	}
}

// minFetchChunk is the smallest upload_chunk_bytes reflopd takes, the size
// of its fetch chunks. Only a tensor's last chunk is smaller.
const minFetchChunk = 4 << 10

// fetch downloads one tensor. Every chunk is checked against the size its
// metadata declares, so a hostile server cannot make the caller buffer
// without bound or pass off a partial tensor (SEC_SWEEP M3). The metadata
// must be the handle's own, if this connection made it.
func (c *conn) fetch(h []byte) ([]byte, error) {
	var data []byte
	err := c.exchange(0, func(id uint64) error {
		var err error
		data, err = c.fetchLocked(id, h)
		return err
	})
	return data, err
}

func (c *conn) fetchLocked(id uint64, h []byte) ([]byte, error) {
	if err := c.w.Write(&pb.Envelope{RequestId: id, Body: &pb.Envelope_Fetch{Fetch: &pb.Fetch{Handles: [][]byte{h}}}}); err != nil {
		return nil, c.lost(err)
	}
	var data []byte
	want := int64(-1)
	for {
		r, err := c.next(id)
		if err != nil {
			return nil, err
		}
		fc := r.GetFetchChunk()
		if fc == nil || fc.Index != 0 {
			return nil, errors.New("the server sent an unexpected fetch response")
		}
		if fc.Meta != nil {
			if want >= 0 {
				return nil, errors.New("the server sent the tensor's metadata twice")
			}
			n, err := tensorBytes(fc.Meta)
			if err != nil {
				return nil, fmt.Errorf("server tensor: %w", err)
			}
			if m := c.meta(h); m != nil && (m.Dtype != fc.Meta.Dtype || !slices.Equal(m.Shape, fc.Meta.Shape)) {
				return nil, fmt.Errorf("the server sent a tensor of %s %v for a handle of %s %v",
					fc.Meta.Dtype, fc.Meta.Shape, m.Dtype, m.Shape)
			}
			if n > maxResponseBytes {
				return nil, fmt.Errorf("the server's tensor has %d bytes; the limit is %d", n, uint64(maxResponseBytes))
			}
			want = int64(n)
			data = make([]byte, 0, min(n, 64<<20))
		} else if want < 0 {
			return nil, errors.New("the server sent tensor data before its metadata")
		}
		if fc.Offset != uint64(len(data)) {
			return nil, errors.New("the server sent tensor data out of order")
		}
		if int64(len(data))+int64(len(fc.Data)) > want {
			return nil, errors.New("the server sent more data than the tensor's metadata declares")
		}
		data = append(data, fc.Data...)
		if len(fc.Data) < minFetchChunk && int64(len(data)) != want {
			return nil, errors.New("the server sent a fetch chunk that is too small")
		}
		if r.End {
			if int64(len(data)) != want {
				return nil, errors.New("the server's fetch response ended before the tensor was complete")
			}
			return data, nil
		}
		if int64(len(data)) == want {
			return nil, errors.New("the server's fetch response goes on after the tensor is complete")
		}
	}
}

var dtypeSize = map[pb.DType]uint64{
	pb.DType_DTYPE_BOOL: 1, pb.DType_DTYPE_UINT8: 1, pb.DType_DTYPE_INT8: 1, pb.DType_DTYPE_INT16: 2,
	pb.DType_DTYPE_INT32: 4, pb.DType_DTYPE_INT64: 8, pb.DType_DTYPE_FLOAT16: 2, pb.DType_DTYPE_BFLOAT16: 2,
	pb.DType_DTYPE_FLOAT32: 4, pb.DType_DTYPE_FLOAT64: 8, pb.DType_DTYPE_COMPLEX64: 8, pb.DType_DTYPE_COMPLEX128: 16,
	pb.DType_DTYPE_FLOAT8_E4M3FN: 1, pb.DType_DTYPE_FLOAT8_E5M2: 1,
}

// tensorBytes is numel x itemsize, with overflow checks.
func tensorBytes(m *pb.TensorMeta) (uint64, error) {
	size, ok := dtypeSize[m.Dtype]
	if !ok {
		return 0, fmt.Errorf("unknown dtype %d", m.Dtype)
	}
	n := size
	for _, d := range m.Shape {
		if d < 0 {
			return 0, errors.New("negative dimension")
		}
		if d != 0 && n > (1<<62)/uint64(d) {
			return 0, errors.New("tensor size overflows")
		}
		n *= uint64(d)
	}
	return n, nil
}

func (c *conn) newHandle() [16]byte {
	var h [16]byte
	for {
		rand.Read(h[:])
		if h[0] != 0xff {
			return h
		}
	}
}

// uploadChunk is the upload chunk size the server asks for, if an honest
// reflopd could ask for it ([4 KiB, maxFrame/2], as its config allows), and
// 4 MiB otherwise. The value comes from the server: a huge one would turn
// negative as an int and crash the host program, one above a frame would
// fail every large upload, and a tiny one would send a frame per byte.
func uploadChunk(l *pb.Limits) int {
	const def, lo, hi = 4 << 20, 4 << 10, maxFrame / 2
	if n := l.GetUploadChunkBytes(); n >= lo && n <= hi {
		return int(n)
	}
	return def
}

func (c *conn) upload(meta *pb.TensorMeta, data []byte) ([16]byte, error) {
	h := c.newHandle()
	err := c.exchange(0, func(id uint64) error { return c.uploadLocked(id, h, meta, data) })
	return h, err
}

func (c *conn) uploadLocked(id uint64, h [16]byte, meta *pb.TensorMeta, data []byte) error {
	sum := sha256.Sum256(data)
	for off := 0; ; off += c.chunk {
		end := off + c.chunk
		if end > len(data) {
			end = len(data)
		}
		u := &pb.UploadTensor{Handle: h[:], Offset: uint64(off), Data: data[off:end], Final: end == len(data)}
		if off == 0 {
			u.Meta = meta
		}
		if u.Final {
			u.Sha256 = sum[:]
		}
		if err := c.w.Write(&pb.Envelope{RequestId: id, Body: &pb.Envelope_UploadTensor{UploadTensor: u}}); err != nil {
			return c.lost(err)
		}
		if u.Final {
			break
		}
	}
	r, err := c.next(id)
	if err != nil {
		return err
	}
	if r.GetUploaded() == nil {
		return errReply
	}
	c.setMeta(h, meta)
	return nil
}

// sanitize makes text from the server safe to print, on one line: control
// and bidi characters are removed, and a newline becomes a space.
func sanitize(s string) string {
	out := make([]rune, 0, len(s))
	for _, r := range s {
		if r == '\n' {
			r = ' '
		}
		if r == '\t' || (r >= 0x20 && r != 0x7f && !(r >= 0x80 && r <= 0x9f) && !isBidi(r)) {
			out = append(out, r)
		}
	}
	if len(out) > 2000 {
		out = out[:2000]
	}
	return string(out)
}

// isBidi reports the Unicode bidirectional controls, which reorder how the
// rest of a line is displayed (the Python client strips the same set).
func isBidi(r rune) bool {
	return r == 0x061c || r == 0x200e || r == 0x200f || (r >= 0x202a && r <= 0x202e) || (r >= 0x2066 && r <= 0x2069)
}

var _ = x509.ParseCertificate
