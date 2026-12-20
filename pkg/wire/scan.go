// SPDX-License-Identifier: Apache-2.0

package wire

import (
	"errors"
	"fmt"

	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/reflect/protoreflect"
)

// ErrMalformed is returned for bytes that are not a well-formed protobuf
// message.
var ErrMalformed = errors.New("malformed message")

// ErrTooCostly is returned by DecodedCost's callers for a message whose
// decoded form would be far larger than its bytes.
var ErrTooCostly = errors.New("message would decode too large")

// Field is one field of an encoded message, as Walk sees it: the varint or
// fixed value, or the bytes of a length-delimited field (aliasing the
// message).
type Field struct {
	Num   protowire.Number
	Type  protowire.Type
	Value uint64
	Bytes []byte
}

// Walk calls fn for each top-level field of the encoded message b, in
// order, without decoding anything below it. Groups are refused: no reflop
// message has one.
func Walk(b []byte, fn func(Field) error) error {
	for len(b) > 0 {
		num, typ, n := protowire.ConsumeTag(b)
		if n < 0 || num <= 0 {
			return ErrMalformed
		}
		b = b[n:]
		f := Field{Num: num, Type: typ}
		switch typ {
		case protowire.VarintType:
			f.Value, n = protowire.ConsumeVarint(b)
		case protowire.Fixed32Type:
			var v uint32
			v, n = protowire.ConsumeFixed32(b)
			f.Value = uint64(v)
		case protowire.Fixed64Type:
			f.Value, n = protowire.ConsumeFixed64(b)
		case protowire.BytesType:
			f.Bytes, n = protowire.ConsumeBytes(b)
		default:
			return ErrMalformed
		}
		if n < 0 {
			return ErrMalformed
		}
		b = b[n:]
		if err := fn(f); err != nil {
			return err
		}
	}
	return nil
}

// Rough heap costs of decoding with the Go protobuf runtime: a message
// struct with its internal state, and an element of a repeated field
// (slice slot, string or slice header, and growth slack).
const (
	messageCost = 128
	elementCost = 48
)

// DecodedCost estimates, from the encoded message b of type md, the heap
// that decoding it would take: messages and repeated elements at a fixed
// cost each, bytes and strings at their length. It walks the encoding
// once and decodes nothing, so a frame can be refused before
// proto.Unmarshal turns a few bytes per element into a large tree.
func DecodedCost(b []byte, md protoreflect.MessageDescriptor) (int64, error) {
	cost := int64(messageCost)
	err := Walk(b, func(f Field) error {
		fd := md.Fields().ByNumber(f.Num)
		if fd == nil {
			cost += int64(len(f.Bytes)) // kept as unknown bytes
			return nil
		}
		if fd.IsList() || fd.IsMap() {
			cost += elementCost
		}
		switch {
		case f.Type != protowire.BytesType:
			return nil
		case fd.Message() != nil:
			c, err := DecodedCost(f.Bytes, fd.Message())
			if err != nil {
				return err
			}
			cost += c
		case fd.IsList() && fd.Kind() != protoreflect.StringKind && fd.Kind() != protoreflect.BytesKind:
			// A packed list of scalars: one element per value.
			n, err := packedCount(f.Bytes, fd.Kind())
			if err != nil {
				return err
			}
			cost += int64(n) * 8
		default:
			cost += int64(len(f.Bytes))
		}
		return nil
	})
	return cost, err
}

func packedCount(b []byte, k protoreflect.Kind) (int, error) {
	switch k {
	case protoreflect.Fixed32Kind, protoreflect.Sfixed32Kind, protoreflect.FloatKind:
		return len(b) / 4, nil
	case protoreflect.Fixed64Kind, protoreflect.Sfixed64Kind, protoreflect.DoubleKind:
		return len(b) / 8, nil
	}
	n := 0
	for _, c := range b {
		if c < 0x80 {
			n++
		}
	}
	return n, nil
}

// CheckCost refuses an encoded message whose decoded form DecodedCost puts
// above 2 × its bytes + slack.
func CheckCost(b []byte, md protoreflect.MessageDescriptor, slack int64) error {
	c, err := DecodedCost(b, md)
	if err != nil {
		return err
	}
	if limit := 2*int64(len(b)) + slack; c > limit {
		return fmt.Errorf("%w: %s of %d bytes decodes to about %d", ErrTooCostly, md.FullName(), len(b), c)
	}
	return nil
}
