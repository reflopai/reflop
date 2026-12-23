// SPDX-License-Identifier: Apache-2.0

package server

import (
	"bytes"
	"crypto/ed25519"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/pkg/wire"
	"github.com/reflopai/reflop/server/reflopd/internal/audit"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/supervisor"
)

// steps reads a fuzz input as a program: one byte at a time, 0 at the end.
type steps struct{ b []byte }

func (s *steps) more() bool { return len(s.b) > 0 }

func (s *steps) next() int {
	if len(s.b) == 0 {
		return 0
	}
	v := s.b[0]
	s.b = s.b[1:]
	return int(v)
}

func (s *steps) take(n int) []byte {
	n = min(n, len(s.b))
	v := s.b[:n]
	s.b = s.b[n:]
	return v
}

// One server key for every run: making one is slow and changes nothing.
var fuzzServerKey = sync.OnceValues(func() (*auth.ServerKey, error) {
	dir, err := os.MkdirTemp("", "reflop-fuzz-key-")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	return auth.LoadOrCreateServerKey(filepath.Join(dir, "server.key"), filepath.Join(dir, "server.crt"))
})

const fuzzGPU = "gpu-00000000-0000-0000-0000-000000000001"

// hsKey is a key of the handshake fuzzer and what the server must know
// about it.
type hsKey struct {
	pub  []byte
	priv ed25519.PrivateKey
	name string // the identity it belongs to; "" when it is unknown
	id   string
	via  string
}

type hsInvite struct {
	*auth.Invite
	used, expired bool
}

// handshakeModel says what each message must be answered with.
type handshakeModel struct {
	t       *testing.T
	s       *Server
	keys    []*hsKey
	invites []*hsInvite
	fp      []byte
	nonces  [][]byte // of every connection so far, newest last
	conns   []*hsConn
}

func newHandshakeModel(t *testing.T) *handshakeModel {
	dir := t.TempDir()
	s := testServer(64)
	key, err := fuzzServerKey()
	if err != nil {
		t.Fatal(err)
	}
	s.key, s.events = key, newBroadcaster()
	if s.ids, err = auth.Open(dir); err != nil {
		t.Fatal(err)
	}
	if s.audit, err = audit.Open(filepath.Join(dir, "audit"), 30); err != nil {
		t.Fatal(err)
	}
	cfg := s.config
	cfg.Limits.MaxConnectionsPerIdentity = 2
	s.config = cfg
	m := &handshakeModel{t: t, s: s, fp: key.Fingerprint[:]}
	for i := range 6 {
		priv := ed25519.NewKeyFromSeed(bytes.Repeat([]byte{byte(i + 1)}, ed25519.SeedSize))
		m.keys = append(m.keys, &hsKey{pub: priv.Public().(ed25519.PublicKey), priv: priv})
	}
	// Keys 0 to 2 are strangers, 3 is a Guest's, 4 an SSH Guest's and 5 a
	// revoked Guest's.
	for i, g := range []struct{ name, via string }{{"carol", "tls"}, {"dave", "ssh"}, {"eve", "tls"}} {
		k := m.keys[3+i]
		id, err := s.ids.AddKey(g.name, k.pub, g.via, "")
		if err != nil {
			t.Fatal(err)
		}
		k.name, k.id, k.via = g.name, id.ID, g.via
	}
	if _, err := s.ids.Revoke("eve"); err != nil {
		t.Fatal(err)
	}
	// Revoking dropped the key: it opens nothing until a new invite pairs it.
	m.keys[5].name, m.keys[5].id = "", ""
	// A point of small order, for which anyone can make signatures.
	m.keys = append(m.keys, &hsKey{pub: append([]byte{1}, make([]byte, 31)...), priv: m.keys[0].priv})
	add := func(inv *auth.Invite, err error, expired bool) {
		if err != nil {
			t.Fatal(err)
		}
		m.invites = append(m.invites, &hsInvite{Invite: inv, expired: expired})
	}
	inv, err := s.ids.CreateInvite("alice", time.Hour)
	add(inv, err, false)
	inv, err = s.ids.CreateInvite("carol", time.Hour) // another key of an existing Guest
	add(inv, err, false)
	inv, err = s.ids.CreateGPUInvite("grace", time.Hour, fuzzGPU)
	add(inv, err, false)
	inv, err = s.ids.CreateInvite("bob", -time.Minute)
	add(inv, err, true)
	return m
}

// sign signs msg with k. For the key of small order it is the signature
// anyone can make: R the neutral element and S zero, valid for any message.
func (k *hsKey) sign(msg []byte) []byte {
	if k.pub[0] == 1 && !bytes.Equal(k.pub, k.priv.Public().(ed25519.PublicKey)) {
		return append([]byte{1}, make([]byte, 63)...)
	}
	return ed25519.Sign(k.priv, msg)
}

// nonce is the connection's own, or an earlier connection's (a replay).
func (m *handshakeModel) nonce(replay bool) ([]byte, bool) {
	n := len(m.nonces)
	if replay && n > 1 {
		return m.nonces[n-2], false
	}
	if n == 0 {
		return make([]byte, 32), false
	}
	return m.nonces[n-1], true
}

// Bits of a step's second byte: what is wrong with the message.
const (
	badReplay = 1 << iota
	badFingerprint
	badSignature
	badLength
	badMAC
	badScope
)

// pair builds a Pair. It uses the invite up when it is wellFormed, proves
// that the sender holds the invite's secret and the key when proved, and
// must be accepted (for an unused invite) when its key is free as well.
func (m *handshakeModel) pair(which, bad int) (req *pb.Pair, k *hsKey, inv *hsInvite, wellFormed, proved, free bool) {
	k, inv = m.keys[which%len(m.keys)], m.invites[(which/16)%len(m.invites)]
	nonce, good := m.nonce(bad&badReplay != 0)
	fp := m.fp
	if bad&badFingerprint != 0 {
		fp, good = make([]byte, 32), false
	}
	id, _ := hex.DecodeString(inv.ID)
	msg := auth.PairMessage(nonce, fp, id, k.pub)
	secret := inv.Secret
	if bad&badMAC != 0 {
		secret, good = []byte("wrong"), false
	}
	mac := hmac.New(sha256.New, secret)
	mac.Write(msg)
	req = &pb.Pair{InviteId: id, PublicKey: k.pub, Mac: mac.Sum(nil), Signature: k.sign(msg), GpuUuid: inv.GPUUUID}
	if bad&badSignature != 0 {
		req.Signature[bad%64] ^= 1
		good = false
	}
	if bad&badScope != 0 {
		req.GpuUuid, good = req.GpuUuid+"x", false
	}
	wellFormed = bad&badLength == 0
	if !wellFormed {
		req.Mac, good = req.Mac[:31], false
	}
	if which%len(m.keys) == 6 {
		good = false // of small order: its signature proves nothing
	}
	return req, k, inv, wellFormed, good, k.id == ""
}

func (m *handshakeModel) authenticate(which, bad int) (*pb.Authenticate, *hsKey, bool) {
	k := m.keys[which%len(m.keys)]
	nonce, good := m.nonce(bad&badReplay != 0)
	fp := m.fp
	if bad&badFingerprint != 0 {
		fp, good = make([]byte, 32), false
	}
	req := &pb.Authenticate{PublicKey: k.pub, Signature: k.sign(auth.AuthMessage(nonce, fp, k.pub))}
	if bad&badSignature != 0 {
		req.Signature[bad%64] ^= 1
		good = false
	}
	if bad&badLength != 0 {
		req.PublicKey, good = req.PublicKey[:31], false
	}
	return req, k, good && k.id != ""
}

type hsConn struct {
	client net.Conn
	w      *wire.Writer
	r      *wire.Reader
	done   chan struct{}
}

func (m *handshakeModel) connect(ssh string) *hsConn {
	client, srvSide := net.Pipe()
	c := &hsConn{client: client, w: wire.NewWriter(client, 1<<20), r: wire.NewReader(client, 1<<20), done: make(chan struct{})}
	transport, remote := "tls", "10.0.0.9:1"
	if ssh != "" {
		transport, remote = "ssh", "ssh"
	}
	adm := m.s.admit(remote, ssh == "")
	if adm == nil {
		m.t.Fatal("not admitted: an earlier connection kept its slot")
	}
	go func() {
		defer close(c.done)
		defer adm.release()
		m.s.handleConn(srvSide, transport, remote, ssh, adm)
	}()
	m.conns = append(m.conns, c)
	return c
}

// ask sends one frame and returns the answer, or nil when the connection
// ended without one.
func (m *handshakeModel) ask(c *hsConn, frame []byte) *pb.Envelope {
	if c.w.WriteFrame(frame) != nil {
		return nil
	}
	env := &pb.Envelope{}
	if c.r.Read(env) != nil {
		return nil
	}
	return env
}

func (m *handshakeModel) run(p *steps) {
	defer func() { // after a failure too: the bubble waits for every goroutine
		for _, c := range m.conns {
			c.client.Close()
			<-c.done
		}
		if m.t.Failed() {
			return
		}
		m.s.mu.Lock()
		defer m.s.mu.Unlock()
		if len(m.s.identConns) != 0 || len(m.s.preauth) != 0 || m.s.npreauth != 0 || m.s.nconns != 0 || len(m.s.conns) != 0 {
			m.t.Fatalf("connections left behind: identities %v, handshaking %v (%d), %d admitted, %d open",
				m.s.identConns, m.s.preauth, m.s.npreauth, m.s.nconns, len(m.s.conns))
		}
	}()
	for conns := 0; p.more() && conns < 8; conns++ {
		m.connection(p) // stays open when it authenticated
	}
}

// connection runs one connection's handshake and closes it unless it
// authenticated.
func (m *handshakeModel) connection(p *steps) {
	t, ssh := m.t, ""
	if v := p.next(); v%4 == 3 { // the SSH bridge, for one Guest's identity
		ssh = m.keys[3+v/4%2].id
	}
	c := m.connect(ssh)
	greeted, paired, messages := false, false, 0
	end := func() {
		c.client.Close()
		<-c.done
	}
	refused := func(env *pb.Envelope, codes ...pb.ErrorCode) {
		t.Helper()
		if env != nil {
			ok := false
			for _, code := range codes {
				ok = ok || env.GetError() != nil && env.GetError().Code == code
			}
			if !ok {
				t.Fatalf("answered %v, want one of %v", env, codes)
			}
			if again := m.ask(c, mustMarshal(t, helloEnv(1))); again != nil {
				t.Fatalf("a refused connection went on: %v", again)
			}
		}
		end()
	}
	for p.more() {
		if greeted && messages == 3 {
			// Three messages after Hello, and the connection is over.
			if env := m.ask(c, mustMarshal(t, helloEnv(9))); env != nil {
				t.Fatalf("a fourth handshake message was answered: %v", env)
			}
			end()
			return
		}
		op := p.next()
		if greeted {
			messages++
		}
		switch op % 8 {
		case 0, 1:
			h := helloEnv(uint64(op) + 1)
			bad := p.next()
			switch bad % 8 {
			case 5:
				h.GetHello().ProtocolVersions = []uint32{ProtocolVersion + 1}
			case 6:
				h.GetHello().OpsetVersions = nil
			case 7:
				h.GetHello().ClientKind, h.GetHello().ClientVersion = "python", "0.1.0"
			}
			env := m.ask(c, mustMarshal(t, h))
			switch {
			case greeted:
				refused(env, pb.ErrorCode_ERROR_UNAUTHENTICATED)
				return
			case bad%8 >= 5:
				if env == nil {
					t.Fatal("a refused Hello got no answer")
				}
				refused(env, pb.ErrorCode_ERROR_UNSUPPORTED_VERSION)
				return
			}
			r := env.GetHelloResponse()
			if r == nil || len(r.ServerNonce) != 32 || !bytes.Equal(r.ServerKeyFingerprint, m.fp) || !env.End {
				t.Fatalf("Hello answered %v", env)
			}
			for _, n := range m.nonces {
				if bytes.Equal(n, r.ServerNonce) {
					t.Fatal("a nonce was used twice")
				}
			}
			m.nonces = append(m.nonces, r.ServerNonce)
			greeted = true
		case 2, 3:
			which, bad := p.next(), p.next()
			if op%8 == 2 {
				bad = 0
			}
			req, k, inv, wellFormed, proved, free := m.pair(which, bad)
			env := m.ask(c, mustMarshal(t, &pb.Envelope{RequestId: 5, Body: &pb.Envelope_Pair{Pair: req}}))
			if !greeted {
				refused(env, pb.ErrorCode_ERROR_PROTOCOL)
				return
			}
			if ssh != "" {
				refused(env, pb.ErrorCode_ERROR_PERMISSION_DENIED)
				return
			}
			proved = proved && !inv.used && !inv.expired
			if wellFormed && !inv.expired {
				inv.used = true // by any attempt that names it
			}
			if !proved || !free {
				if env == nil {
					t.Fatal("a refused Pair got no answer")
				}
				// The peer may learn why only once it proved it holds the invite.
				if msg := env.GetError().GetMessage(); !proved && msg != auth.ErrInvite.Error() {
					t.Fatalf("a refused Pair was told %q", msg)
				}
				refused(env, pb.ErrorCode_ERROR_INVITE)
				return
			}
			r := env.GetPairResult()
			if r == nil || r.IdentityName != inv.Name {
				t.Fatalf("a valid Pair for %q got %v", inv.Name, env)
			}
			k.name, k.id, k.via, paired = r.IdentityName, hex.EncodeToString(r.IdentityId), "tls", true
		case 4, 5:
			which, bad := p.next(), p.next()
			if op%8 == 4 {
				bad = 0
			}
			req, k, good := m.authenticate(which, bad)
			env := m.ask(c, mustMarshal(t, &pb.Envelope{RequestId: 6, Body: &pb.Envelope_Authenticate{Authenticate: req}}))
			if !greeted {
				refused(env, pb.ErrorCode_ERROR_PROTOCOL)
				return
			}
			if ssh != "" {
				good = good && k.id == ssh
			} else {
				good = good && k.via == "tls"
			}
			if !good {
				if env == nil {
					t.Fatal("a refused Authenticate got no answer")
				}
				refused(env, pb.ErrorCode_ERROR_UNAUTHENTICATED)
				return
			}
			m.s.mu.Lock()
			n := m.s.identConns[k.id]
			m.s.mu.Unlock()
			if env.GetAuthResult() == nil {
				if n < 2 || paired {
					t.Fatalf("a valid Authenticate for %q (%d connections) got %v", k.name, n, env)
				}
				refused(env, pb.ErrorCode_ERROR_BUSY)
				return
			}
			if n > 2 && !paired {
				t.Fatalf("%q has %d connections, its limit is 2", k.name, n)
			}
			if r := env.GetAuthResult(); r.IdentityName != k.name || hex.EncodeToString(r.IdentityId) != k.id {
				t.Fatalf("%q was authenticated as %v", k.name, env)
			}
			return
		case 6: // any other request
			num := protowire.Number(p.next()%60 + 1)
			frame := append(protowire.AppendVarint(protowire.AppendTag(nil, 1, protowire.VarintType), 7), wrap(num, p.take(8))...)
			if num <= 2 || handshakeKinds[num] {
				frame = wrap(numExecute, nil)
			}
			refused(m.ask(c, frame), pb.ErrorCode_ERROR_PROTOCOL, pb.ErrorCode_ERROR_UNAUTHENTICATED)
			return
		default: // bytes
			frame := p.take(p.next())
			env := m.ask(c, frame)
			if env.GetPairResult() != nil || env.GetAuthResult() != nil {
				t.Fatalf("bytes %x were answered %v", frame, env)
			}
			if r := env.GetHelloResponse(); r != nil {
				if greeted {
					t.Fatal("a second Hello was answered")
				}
				greeted = true
				m.nonces = append(m.nonces, r.ServerNonce)
				continue
			}
			refused(env, pb.ErrorCode_ERROR_PROTOCOL, pb.ErrorCode_ERROR_UNAUTHENTICATED,
				pb.ErrorCode_ERROR_UNSUPPORTED_VERSION, pb.ErrorCode_ERROR_INVITE, pb.ErrorCode_ERROR_PERMISSION_DENIED)
			return
		}
	}
	end()
}

func helloEnv(rid uint64) *pb.Envelope {
	return &pb.Envelope{RequestId: rid, Body: &pb.Envelope_Hello{Hello: &pb.Hello{
		ProtocolVersions: []uint32{ProtocolVersion}, OpsetVersions: []uint32{1}}}}
}

func mustMarshal(t *testing.T, env *pb.Envelope) []byte {
	t.Helper()
	b, err := proto.Marshal(env)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// FuzzHandshake runs whole handshakes, several connections to one server,
// against a model of what each message must be answered with: only a valid
// signature over this connection's nonce by a registered key authenticates,
// an invite pairs one key once, a refused connection ends, and no
// connection keeps a slot. The clock is synthetic (a refused Authenticate
// waits 500 ms).
func FuzzHandshake(f *testing.F) {
	f.Add([]byte{0, 0, 0, 4, 3, 0})                                       // a Guest logs in
	f.Add([]byte{0, 0, 0, 2, 0, 0, 4, 0, 0})                              // pair, then log in
	f.Add([]byte{0, 0, 0, 2, 0, 0, 4, 0, 0, 0, 0, 0, 2, 1, 0})            // the same invite again
	f.Add([]byte{0, 0, 0, 3, 0, badMAC, 0, 0, 0, 2, 0, 0})                // a wrong MAC uses it up
	f.Add([]byte{0, 0, 0, 2, 33, 0, 2, 17, 0, 4, 1, 0})                   // two pairings, one registered key
	f.Add([]byte{0, 0, 0, 2, 0, 0, 2, 17, 0, 2, 34, 0, 4, 2, 0})          // three pairings end the handshake
	f.Add([]byte{0, 0, 0, 5, 3, badSignature, 0, 0, 0, 5, 3, badReplay})  // a bad and a replayed signature
	f.Add([]byte{0, 0, 0, 4, 3, 0, 0, 0, 0, 4, 3, 0, 0, 0, 0, 4, 3, 0})   // one connection too many
	f.Add([]byte{3, 0, 0, 4, 3, 0, 7, 0, 0, 4, 4, 0, 0, 0, 0, 4, 4, 0})   // SSH; an SSH key on TLS
	f.Add([]byte{0, 4, 3, 0, 0, 0, 7, 0, 0, 0, 6, 20, 0, 0, 0, 4, 5, 0})  // out of order, old, revoked
	f.Add([]byte{3, 0, 0, 2, 0, 0, 0, 0, 0, 2, 6, 0, 0, 0, 0, 2, 48, 0})  // pair over SSH, small order, expired
	f.Add([]byte{0, 7, 4, 8, 1, 26, 0, 0, 0, 0, 7, 2, 0xff, 0xff, 0, 63}) // bytes
	f.Fuzz(func(t *testing.T, b []byte) {
		if len(b) > 256 {
			return
		}
		synctest.Test(t, func(t *testing.T) {
			m := newHandshakeModel(t)
			defer m.s.audit.Close()
			m.run(&steps{b})
		})
	})
}

// queueModel is what one session's held queue must contain.
type queueModel struct {
	sess *Session
	conn *clientConn
	out  *bytes.Buffer
	want []uint64 // sequence numbers held, in order
	lost bool
}

// workerSink is the worker's side of the pipe: it decodes each request and
// calls onExecute with its sequence number, in the middle of a release too.
type workerSink struct{ onExecute func(seq uint64) }

func (w *workerSink) Write(b []byte) (int, error) {
	env := &pb.WorkerEnvelope{}
	if err := proto.Unmarshal(b[frameHeaderBytes:], env); err != nil {
		return 0, err
	}
	if h := env.GetClient().GetExecute().GetGraphHash(); len(h) >= 8 {
		w.onExecute(binary.BigEndian.Uint64(h))
	}
	return len(b), nil
}

func (w *workerSink) Close() error { return nil }

// FuzzHeldQueue drives two sessions' held queues through pauses, resumes,
// lost connections and ended sessions, also while a release runs, against a
// model: requests reach the worker in the order they came, none is dropped
// without an answer while its connection lives, and the counts and bytes
// held match the queues and stay within their caps.
func FuzzHeldQueue(f *testing.F) {
	f.Add([]byte{2, 0, 0, 1, 0, 0, 3, 0})
	f.Add([]byte{2, 0, 0, 200, 0, 200, 0, 200, 1, 200, 1, 200, 1, 200, 3, 0})
	f.Add([]byte{2, 0, 0, 1, 0, 2, 4, 0, 0, 3, 3, 0})
	f.Add([]byte{2, 0, 0, 1, 1, 2, 5, 0, 0, 3, 3, 0})
	f.Add([]byte{2, 0, 0, 1, 0, 2, 0, 3, 7, 0, 3, 2, 0, 1, 2, 0, 4, 0, 3, 0})
	f.Add([]byte{2, 0, 6, 255, 6, 255, 6, 255, 6, 255, 6, 255, 3, 0})
	f.Fuzz(func(t *testing.T, b []byte) {
		if len(b) > 512 {
			return
		}
		old := maxHeldBytesTotal
		maxHeldBytesTotal = 3 << 20
		defer func() { maxHeldBytesTotal = old }()
		srv, sess, c, out := snapFixture(t)
		defer srv.audit.Close()
		cfg := srv.cfg()
		cfg.Limits.MaxFrameBytes = 1 << 20
		srv.config = cfg
		second := &Session{ID: [16]byte{0xb2}, Identity: auth.Identity{Name: "bob", ID: "bb"}, srv: srv,
			routes: map[uint64]*route{}, Device: &DeviceSlot{Name: "cpu"}}
		srv.sessions[second.hex()] = second
		q := []*queueModel{{sess: sess, conn: c, out: out}, {sess: second}}
		p := &steps{b}
		var seq, gen uint64
		gen = 1
		attach := func(m *queueModel) {
			gen++
			m.out = &bytes.Buffer{}
			m.conn = &clientConn{srv: srv, w: wire.NewWriter(m.out, 64<<20), gen: gen}
			m.sess.mu.Lock()
			m.sess.conn = m.conn
			m.sess.mu.Unlock()
		}
		attach(q[1])
		for _, m := range q {
			m.sess.streams = map[[2]uint64]uint64{}
		}
		check := func() {
			t.Helper()
			var total int64
			for i, m := range q {
				var bytes int64
				if len(m.sess.held) != len(m.want) {
					t.Fatalf("session %d holds %d requests, want %d", i, len(m.sess.held), len(m.want))
				}
				for j, h := range m.sess.held {
					bytes += h.size
					if h.req.rid != m.want[j] {
						t.Fatalf("session %d holds request %d at %d, want %d", i, h.req.rid, j, m.want[j])
					}
					if int64(len(h.req.body)) > h.size {
						t.Fatalf("a request of %d bytes is counted as %d", len(h.req.body), h.size)
					}
				}
				if bytes != m.sess.heldBytes || bytes > m.sess.maxHeldBytes() || len(m.sess.held) > maxHeldRequests {
					t.Fatalf("session %d holds %d requests, %d bytes, counted as %d", i, len(m.sess.held), bytes, m.sess.heldBytes)
				}
				total += bytes
			}
			if got := srv.heldBytes.Load(); got != total || got > maxHeldBytesTotal {
				t.Fatalf("the server counts %d bytes held, the sessions hold %d; the cap is %d", got, total, maxHeldBytesTotal)
			}
		}
		forward := func(m *queueModel, size int) {
			t.Helper()
			seq++
			hash := make([]byte, 8+size)
			binary.BigEndian.PutUint64(hash, seq)
			env := &pb.Envelope{RequestId: seq, Body: &pb.Envelope_Execute{Execute: &pb.Execute{GraphHash: hash}}}
			m.out.Reset()
			waits := !m.lost && (srv.paused.Load() || len(m.sess.held) > 0 || m.sess.releasing)
			n := len(m.sess.held)
			sent := false
			if !waits && !m.lost {
				m.want = append(m.want, seq) // the worker takes it off at once
				sent = true
			}
			if m.sess.releasing {
				// Inside a release's send: a request that is not queued now
				// would go to the worker's writer, which that send holds.
				done := make(chan error, 1)
				go func() { done <- m.sess.forward(m.conn, env) }()
				select {
				case err := <-done:
					if err != nil {
						t.Fatal(err)
					}
				case <-time.After(5 * time.Second):
					t.Fatal("a request overtook the held ones")
				}
			} else if err := m.sess.forward(m.conn, env); err != nil {
				t.Fatal(err)
			}
			e := errorsByCode(t, m.out)
			switch {
			case m.lost:
				if e[pb.ErrorCode_ERROR_SESSION_LOST] != 1 {
					t.Fatalf("a request to an ended session was answered %v", e)
				}
			case sent:
				if len(m.want) != 0 {
					t.Fatal("a request did not reach the worker")
				}
			case len(m.sess.held) == n:
				if e[pb.ErrorCode_ERROR_PAUSED] != 1 {
					t.Fatalf("a request was dropped, answered %v", e)
				}
			default:
				m.want = append(m.want, seq)
			}
		}
		var step func(depth int)
		for i, m := range q {
			m.sess.worker = supervisor.NewPipe(strings.NewReader(""), &workerSink{func(got uint64) {
				if len(m.want) == 0 || m.want[0] != got {
					t.Fatalf("session %d: the worker got request %d, want the first of %v", i, got, m.want)
				}
				m.want = m.want[1:]
				if m.sess.releasing { // anything may happen between two requests
					step(1)
				}
			}})
		}
		resume := func() {
			srv.paused.Store(false)
			for _, m := range q {
				m.sess.release()
			}
		}
		step = func(depth int) {
			if !p.more() {
				return
			}
			op, arg := p.next()%8, p.next()
			m := q[op%2]
			switch op {
			case 0, 1:
				if depth > 0 && !m.sess.releasing && !srv.paused.Load() && len(m.sess.held) == 0 {
					return // it would go to the other session's worker at once: the plain case
				}
				forward(m, arg*(8<<10))
			case 2:
				srv.paused.Store(true)
			case 3:
				resume()
			case 4: // the connection is lost, and the client attaches again
				m = q[arg%2]
				m.sess.detach(m.conn)
				if !m.lost {
					m.want = nil
				}
				attach(m)
			case 5: // the worker ends
				m = q[arg%2]
				if m.lost {
					return
				}
				m.out.Reset()
				n := len(m.want)
				m.want, m.lost = nil, true
				m.sess.lost("test")
				// Requests at the worker are answered as well.
				if e := errorsByCode(t, m.out)[pb.ErrorCode_ERROR_SESSION_LOST]; e < n {
					t.Fatalf("%d held requests, %d answers", n, e)
				}
			case 6: // many small requests, up to the count limit
				if depth > 0 {
					return
				}
				for range arg * 8 {
					forward(q[0], 0)
				}
			case 7:
				if depth == 0 {
					check()
				}
			}
			if depth == 0 {
				check()
			}
		}
		for p.more() {
			step(0)
		}
		resume()
		// A step inside the release may have paused execution again.
		for range 2 {
			resume()
		}
		check()
		for i, m := range q {
			if len(m.want) != 0 && !srv.paused.Load() {
				t.Fatalf("session %d still holds %d requests after a resume", i, len(m.want))
			}
		}
	})
}
