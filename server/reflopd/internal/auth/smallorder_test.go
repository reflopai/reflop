// SPDX-License-Identifier: Apache-2.0

package auth

import (
	"bytes"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"math/big"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
)

// The small-order encodings libsodium refuses (crypto_core/ed25519 ref10
// has_small_order): the eight points, and the non-canonical y = p and
// y = p + 1, each with x's sign bit clear and set.
var smallOrderEncodings = []string{
	"0000000000000000000000000000000000000000000000000000000000000000",
	"0100000000000000000000000000000000000000000000000000000000000000",
	"26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05",
	"c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a",
	"ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
	"edffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
	"eeffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
}

func TestSmallOrderKeys(t *testing.T) {
	if s := new(big.Int).Add(smallOrderY[3], smallOrderY[4]); new(big.Int).Mod(s, curveP).Sign() != 0 {
		t.Fatal("the two order-8 y coordinates are not each other's negation")
	}
	for _, e := range smallOrderEncodings {
		for _, sign := range []byte{0, 0x80} {
			b, _ := hex.DecodeString(e)
			b[31] |= sign
			if !smallOrder(b) {
				t.Errorf("%x not refused", b)
			}
		}
	}
	for i := 0; i < 2000; i++ {
		pub, _, _ := ed25519.GenerateKey(rand.Reader)
		if smallOrder(pub) {
			t.Fatalf("a generated key %x refused", pub)
		}
	}
}

// With the identity point as its key, a signature (R = identity, S = 0)
// verifies for any message: anyone could authenticate as that identity.
// Pairing, adding and authenticating refuse such a key.
func TestSmallOrderKeyIsRefusedEverywhere(t *testing.T) {
	pub, _ := hex.DecodeString(smallOrderEncodings[1])
	forged := make([]byte, 64)
	copy(forged, pub)
	if !ed25519.Verify(pub, []byte("any message"), forged) {
		t.Fatal("the forged signature does not verify: the test no longer shows the risk")
	}
	s, err := Open(filepath.Join(t.TempDir(), "ids"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.AddKey("mallory", pub, "tls", ""); err == nil {
		t.Error("AddKey took a small-order key")
	}
	// A store written before this check may already hold such a key: put
	// one in by hand, in place of a real key.
	real, _, _ := ed25519.GenerateKey(rand.Reader)
	if _, err := s.AddKey("mallory", real, "tls", ""); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(s.path)
	if err != nil {
		t.Fatal(err)
	}
	enc := func(k []byte) []byte { j, _ := json.Marshal(k); return j }
	if err := os.WriteFile(s.path, bytes.Replace(b, enc(real), enc(pub), 1), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := s.Reload(); err != nil {
		t.Fatal(err)
	}
	if id := s.byKeyLocked(pub); id == nil {
		t.Fatal("the hand-written key is not in the store")
	}
	if _, err := s.Authenticate(&pb.Authenticate{PublicKey: pub, Signature: forged}, make([]byte, 32), make([]byte, 32), ""); err == nil {
		t.Error("Authenticate took a small-order key")
	}
	// Pairing refuses it, and uses the invite up like any failed attempt.
	inv, err := s.CreateInvite("nina", time.Hour)
	if err != nil {
		t.Fatal(err)
	}
	invID, _ := hex.DecodeString(inv.ID)
	pair := &pb.Pair{InviteId: invID, PublicKey: pub, Mac: make([]byte, 32), Signature: forged}
	if _, err := s.Redeem(pair, nil, nil); err == nil || !strings.Contains(err.Error(), "unusable public key") {
		t.Errorf("Redeem: %v, want the small-order refusal", err)
	}
	if _, err := s.Redeem(pair, nil, nil); err == nil || !strings.Contains(err.Error(), "already used") {
		t.Errorf("second Redeem: %v, want the invite used up", err)
	}
}
