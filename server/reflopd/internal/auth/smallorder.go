// SPDX-License-Identifier: Apache-2.0

package auth

import (
	"encoding/hex"
	"math/big"
	"slices"
)

// A public key of small order (a point of order 1, 2, 4 or 8) has
// signatures anyone can make without a private key: with R the identity
// and S = 0, the identity point verifies for every message. Pairing,
// adding and authenticating refuse such keys (ADR-182). Go's ed25519.Verify
// does not check the key's order.

var (
	curveP = new(big.Int).Sub(new(big.Int).Lsh(big.NewInt(1), 255), big.NewInt(19))

	// smallOrderY holds the y coordinates of the eight small-order points:
	// 0 (order 4), 1 (order 1), p-1 (order 2) and the two of order 8.
	smallOrderY = []*big.Int{
		big.NewInt(0), big.NewInt(1), new(big.Int).Sub(curveP, big.NewInt(1)),
		yOf("26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05"),
		yOf("c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a"),
	}
)

// yOf reads the y coordinate of an encoded point: little-endian, without
// the sign bit of x, reduced mod p (so a non-canonical encoding y + p
// counts as y).
func yOf(enc string) *big.Int {
	b, err := hex.DecodeString(enc)
	if err != nil {
		panic(err)
	}
	return pointY(b)
}

func pointY(b []byte) *big.Int {
	le := slices.Clone(b)
	le[31] &= 0x7f
	slices.Reverse(le)
	return new(big.Int).Mod(new(big.Int).SetBytes(le), curveP)
}

// smallOrder reports whether pub encodes a point of small order. Every
// point with one of these y coordinates is, whichever sign x has.
func smallOrder(pub []byte) bool {
	if len(pub) != 32 {
		return false
	}
	y := pointY(pub)
	for _, s := range smallOrderY {
		if y.Cmp(s) == 0 {
			return true
		}
	}
	return false
}
