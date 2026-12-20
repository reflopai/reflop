// SPDX-License-Identifier: Apache-2.0

package server

import (
	"net"
	"strings"
	"sync"
	"time"
)

// Limits for peers that have not authenticated yet (SEC_SWEEP M1, L8).
const (
	// preAuthMaxFrame bounds every frame before AuthResult. Hello, Pair and
	// Authenticate are a few hundred bytes.
	preAuthMaxFrame = 64 << 10
	// maxPreAuthPerSource is how many connections one source may hold open
	// while still in the TLS or reflop handshake. A source is an IPv4
	// address or an IPv6 /64 (sourceKey).
	maxPreAuthPerSource = 16
	// Failed Pair/Authenticate audit records: a burst per source address,
	// then one per failRefill; a global cap bounds the total across sources.
	failBurst        = 10
	failRefill       = 30 * time.Second
	failGlobalBurst  = 120
	failGlobalRefill = time.Second
	// failSources caps the per-source table of the failure limiter; past
	// it a new source is limited only by the global bucket. failPrune is
	// how often a full table is swept.
	failSources = 16_384
	failPrune   = 10 * time.Second
)

// idleNoSession closes an authenticated connection that holds no session
// and no event subscription after this long without a frame (ADR-182).
// The Python client pings every 30 s. A variable for tests.
var idleNoSession = 5 * time.Minute

// sourceKey is the source a remote address counts as for the
// pre-authentication limits: the IPv4 address, or the IPv6 /64, which one
// host usually holds whole (ADR-182).
func sourceKey(remote string) string {
	host := remote
	if h, _, err := net.SplitHostPort(remote); err == nil {
		host = h
	}
	host, _, _ = strings.Cut(host, "%") // a link-local zone: the /64 still groups it
	ip := net.ParseIP(host)
	switch {
	case ip == nil:
		return host
	case ip.To4() != nil: // also an IPv4-mapped IPv6 address
		return ip.To4().String()
	}
	return ip.Mask(net.CIDRMask(64, 128)).String() + "/64"
}

// admission tracks one accepted connection from accept to close, so
// connections count against limits.max_connections while they handshake.
type admission struct {
	s       *Server
	host    string // "" when the per-source limit does not apply (SSH bridge)
	preauth sync.Once
	done    sync.Once
	seq     uint64 // admission order, for evicting the oldest
	closer  func() // closes the connection still handshaking; under s.mu
	evicted bool   // closed to make room: its counts and its slot went to the newcomer; under s.mu
}

// admit reserves a connection slot, or returns nil if the server is full or
// the source already has too many unauthenticated connections.
// Unauthenticated connections hold at most half of max_connections: when
// they do, the one that has handshaken longest is closed to make room, so
// peers that never finish a handshake cannot keep a Guest from starting
// one, and the other half stays with Guests that authenticated (ADR-182).
func (s *Server) admit(remote string, perSource bool) *admission {
	host := ""
	if perSource {
		host = sourceKey(remote)
	}
	limit := int(s.cfg().Limits.MaxConnections)
	var evict func()
	defer func() {
		if evict != nil {
			evict()
		}
	}()
	s.mu.Lock()
	defer s.mu.Unlock()
	if host != "" && s.preauth[host] >= maxPreAuthPerSource {
		return nil
	}
	if host != "" && s.npreauth >= max(limit/2, 1) {
		var oldest *admission
		for a := range s.handshaking {
			if a.closer != nil && (oldest == nil || a.seq < oldest.seq) {
				oldest = a
			}
		}
		// An evicted handler can take a moment to exit (a failed
		// authentication waits 500 ms): at most half of max_connections
		// of them at once, so handlers never exceed 1.5 x the limit.
		if oldest == nil || s.evicting >= max(limit/2, 1) {
			return nil
		}
		s.evicting++
		// The newcomer takes over the victim's connection slot, and the
		// victim's pre-authentication counts go now, not when its handler
		// returns: the totals never grow with eviction.
		evict, oldest.closer, oldest.evicted = oldest.closer, nil, true
		delete(s.handshaking, oldest)
		if s.preauth[oldest.host]--; s.preauth[oldest.host] <= 0 {
			delete(s.preauth, oldest.host)
		}
		s.npreauth--
		s.nconns--
	} else if s.nconns >= limit {
		return nil
	}
	a := &admission{s: s, host: host}
	if host != "" {
		s.preauth[host]++
		s.npreauth++
		s.admitted++
		a.seq = s.admitted
		if s.handshaking == nil {
			s.handshaking = map[*admission]struct{}{}
		}
		s.handshaking[a] = struct{}{}
	}
	s.nconns++
	return a
}

// onEvict sets how to close the connection while it handshakes.
func (a *admission) onEvict(f func()) {
	a.s.mu.Lock()
	defer a.s.mu.Unlock()
	if _, ok := a.s.handshaking[a]; ok {
		a.closer = f
	}
}

// authenticated releases the pre-authentication slot once the peer has
// authenticated. It reports false for a connection evicted meanwhile,
// which must then end: eviction and authentication exclude each other
// under s.mu, so an authenticated connection is never closed by one.
func (a *admission) authenticated() bool {
	if a == nil {
		return true
	}
	ok := true
	a.preauth.Do(func() {
		if a.host == "" {
			return
		}
		a.s.mu.Lock()
		defer a.s.mu.Unlock()
		if a.evicted { // its counts already went with the eviction
			ok = false
			return
		}
		if a.s.preauth[a.host]--; a.s.preauth[a.host] <= 0 {
			delete(a.s.preauth, a.host)
		}
		a.s.npreauth--
		delete(a.s.handshaking, a)
		a.closer = nil
	})
	return ok
}

// release frees the connection slot.
func (a *admission) release() {
	if a == nil {
		return
	}
	a.authenticated()
	a.done.Do(func() {
		a.s.mu.Lock()
		if a.evicted { // its slot went to the newcomer; its handler has exited
			a.s.evicting--
		} else {
			a.s.nconns--
		}
		a.s.mu.Unlock()
	})
}

// failLimiter rate-limits audit records written for unauthenticated peers,
// so failed handshakes cannot grow the audit log without bound (L8).
type failLimiter struct {
	mu         sync.Mutex
	perSource  map[string]*tokens
	global     tokens
	suppressed uint64
	pruned     time.Time
}

type tokens struct {
	n    float64
	last time.Time
}

func (t *tokens) take(now time.Time, burst float64, refill time.Duration) bool {
	if t.last.IsZero() {
		t.n = burst
	} else {
		t.n += float64(now.Sub(t.last)) / float64(refill)
		if t.n > burst {
			t.n = burst
		}
	}
	t.last = now
	if t.n < 1 {
		return false
	}
	t.n--
	return true
}

// allow reports whether a failure record for remote may be written, and how
// many earlier records were suppressed (to note in the record).
func (f *failLimiter) allow(remote string, now time.Time) (bool, uint64) {
	host := sourceKey(remote)
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.perSource == nil {
		f.perSource = map[string]*tokens{}
	}
	if len(f.perSource) >= failSources && now.Sub(f.pruned) >= failPrune {
		// Forget sources whose bucket has refilled; they lose nothing. At
		// most once per failPrune, so a full table costs no sweep per call.
		f.pruned = now
		for k, t := range f.perSource {
			if now.Sub(t.last) > failBurst*failRefill {
				delete(f.perSource, k)
			}
		}
	}
	t := f.perSource[host]
	if t == nil && len(f.perSource) < failSources {
		t = &tokens{}
		f.perSource[host] = t
	}
	// A source the full table has no room for is limited by the global
	// bucket alone.
	if (t != nil && !t.take(now, failBurst, failRefill)) || !f.global.take(now, failGlobalBurst, failGlobalRefill) {
		f.suppressed++
		return false, 0
	}
	n := f.suppressed
	f.suppressed = 0
	return true, n
}

// claimIdentityConn takes one of identity id's authenticated connection
// slots, or reports false when it already holds max_connections_per_identity
// of them (ADR-182); force takes one anyway. releaseIdentityConn gives it
// back.
func (s *Server) claimIdentityConn(id string, force bool) bool {
	limit := int(s.cfg().Limits.MaxConnectionsPerIdentity)
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.identConns == nil {
		s.identConns = map[string]int{}
	}
	if s.identConns[id] >= limit && !force {
		return false
	}
	s.identConns[id]++
	return true
}

func (s *Server) releaseIdentityConn(id string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.identConns[id]--; s.identConns[id] <= 0 {
		delete(s.identConns, id)
	}
}
