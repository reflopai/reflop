// SPDX-License-Identifier: Apache-2.0

package server

import (
	"bytes"
	"fmt"

	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/reflect/protoreflect"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/pkg/wire"
)

// A client frame is read in two steps (ADR-181). A shallow walk finds the
// request id, the end flag and the body's field. The bodies reflopd only
// routes to the worker (graphs, executes, uploads, fetches, frees, reseeds,
// fence clears) are then forwarded as the client encoded them: the worker
// decodes and checks them (I11) in its own cgroup, under its own limits.
// Every other body is decoded here, and only after DecodedCost shows that
// its decoded form stays within a small multiple of its bytes. So a frame
// never grows reflopd by much more than the bytes it holds, whatever its
// shape: a frame of many tiny repeated messages used to decode into a tree
// dozens of times its size.

var (
	envDesc    = (&pb.Envelope{}).ProtoReflect().Descriptor()
	workerDesc = (&pb.WorkerEnvelope{}).ProtoReflect().Descriptor()

	numRegister = field(envDesc, "register_graph")
	numExecute  = field(envDesc, "execute")
	numUpload   = field(envDesc, "upload_tensor")
	numClient   = field(workerDesc, "client")

	// forwarded are the bodies reflopd forwards undecoded.
	forwarded = map[protowire.Number]bool{
		numRegister: true, numExecute: true, numUpload: true,
		field(envDesc, "fetch"): true, field(envDesc, "free"): true,
		field(envDesc, "reseed"): true, field(envDesc, "clear_guard_fence"): true,
	}
)

func field(md protoreflect.MessageDescriptor, name protoreflect.Name) protowire.Number {
	fd := md.Fields().ByName(name)
	if fd == nil {
		panic("no field " + string(name) + " in " + string(md.FullName()))
	}
	return fd.Number()
}

// decodeSlack is what a decoded body may take beyond 4 × its bytes: the
// fixed cost of its messages, for the small control messages.
const decodeSlack = 1 << 20

// request is one client request: decoded (env), or for a forwarded kind
// the body's field and bytes as the client encoded them.
type request struct {
	rid  uint64
	end  bool
	env  *pb.Envelope // decoded kinds; nil for forwarded ones
	kind protowire.Number
	body []byte // forwarded kinds: aliases the read buffer until held
	cost int64  // memory it takes while held

	// What reflopd reads from a forwarded body (scan), aliasing body.
	hash     []byte       // execute: graph hash
	datasets [][]byte     // execute: dataset ids the bindings name
	graph    *graphCounts // register: node, input and op counts
	final    bool         // upload: the stream's last frame
	scanned  bool
}

// scan reads what reflopd needs from a forwarded body. A body it cannot
// walk is a malformed frame, refused when read like any other, so the
// connection ends as it did when reflopd decoded every frame.
func (r *request) scan() error {
	var err error
	switch r.kind {
	case numExecute:
		r.hash, r.datasets, err = executeInfo(r.body)
	case numRegister:
		var g graphCounts
		g, err = graphOps(r.body)
		r.graph = &g
	case numUpload:
		r.final, err = uploadFinal(r.body)
	}
	r.scanned = err == nil
	return err
}

// handshakeKinds are the bodies decoded before authentication.
var handshakeKinds = map[protowire.Number]bool{
	field(envDesc, "hello"): true, field(envDesc, "pair"): true, field(envDesc, "authenticate"): true,
}

// parseFrame reads frame b as a request. Unknown and repeated top-level
// fields are refused here (I11); a forwarded body is checked by the worker.
// Before authentication (preauth) only the handshake's bodies are decoded:
// any other comes back undecoded, for the handshake to refuse.
func parseFrame(b []byte, preauth bool) (*request, error) {
	r := &request{}
	var seenRID, seenEnd bool
	err := wire.Walk(b, func(f wire.Field) error {
		switch f.Num {
		case 1:
			if f.Type != protowire.VarintType || seenRID {
				return wire.ErrMalformed
			}
			r.rid, seenRID = f.Value, true
		case 2:
			if f.Type != protowire.VarintType || seenEnd || f.Value > 1 {
				return wire.ErrMalformed
			}
			r.end, seenEnd = f.Value == 1, true
		default:
			fd := envDesc.Fields().ByNumber(f.Num)
			if fd == nil {
				return fmt.Errorf("%w in %s", wire.ErrUnknownField, envDesc.FullName())
			}
			if fd.ContainingOneof() == nil || f.Type != protowire.BytesType || r.kind != 0 {
				return wire.ErrMalformed
			}
			r.kind, r.body = f.Num, f.Bytes
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if preauth && !handshakeKinds[r.kind] {
		r.cost = int64(len(r.body)) + 64
		return r, nil
	}
	if forwarded[r.kind] {
		r.cost = int64(len(r.body)) + 64
		return r, r.scan()
	}
	cost, err := wire.DecodedCost(b, envDesc)
	if err != nil {
		return nil, err
	}
	if limit := 4*int64(len(b)) + decodeSlack; cost > limit {
		return nil, fmt.Errorf("%w: a frame of %d bytes would decode to about %d", wire.ErrTooCostly, len(b), cost)
	}
	env := &pb.Envelope{}
	if err := wire.Unmarshal(b, env); err != nil {
		return nil, err
	}
	if err := wire.CheckEnums(env.ProtoReflect()); err != nil {
		return nil, err
	}
	r.env, r.body, r.cost = env, nil, cost
	return r, nil
}

// envRequest is the request for an envelope reflopd holds decoded (tests,
// the self-test): a forwarded kind is encoded, as a client would send it.
func envRequest(env *pb.Envelope) *request {
	r := &request{rid: env.RequestId, end: env.End, env: env}
	if b, err := proto.Marshal(env); err == nil {
		r.cost, _ = wire.DecodedCost(b, envDesc)
	}
	if env.Body == nil {
		return r
	}
	if fd := env.ProtoReflect().WhichOneof(envDesc.Oneofs().ByName("body")); forwarded[bodyNumber(env)] {
		body, err := proto.MarshalOptions{Deterministic: true}.Marshal(env.ProtoReflect().Get(fd).Message().Interface())
		if err != nil {
			panic(err)
		}
		r.env, r.kind, r.body = nil, fd.Number(), body
		if err := r.scan(); err != nil {
			panic(err) // reflopd's own encoding
		}
	}
	return r
}

// bodyNumber is the field number of env's body, or 0.
func bodyNumber(env *pb.Envelope) protowire.Number {
	if fd := env.ProtoReflect().WhichOneof(envDesc.Oneofs().ByName("body")); fd != nil {
		return fd.Number()
	}
	return 0
}

// hold makes a forwarded body independent of the read buffer, which the
// next read overwrites.
func (r *request) hold() {
	if r.body != nil {
		// What scan read aliases the old buffer and is not counted in
		// r.cost: drop it; dispatch walks the copy again.
		r.body = bytes.Clone(r.body)
		r.hash, r.datasets, r.graph, r.scanned = nil, nil, nil, false
	}
}

// workerFrame encodes the request for the worker, with the session's own
// request id: WorkerEnvelope{client: Envelope{id, end, body}}, after a
// 4-byte gap for the frame header.
func (r *request) workerFrame(id uint64) []byte {
	inner := protowire.SizeTag(1) + protowire.SizeVarint(id) +
		protowire.SizeTag(r.kind) + protowire.SizeBytes(len(r.body))
	if r.end {
		inner += protowire.SizeTag(2) + 1
	}
	b := make([]byte, 4, 4+protowire.SizeTag(numClient)+protowire.SizeBytes(inner))
	b = protowire.AppendTag(b, numClient, protowire.BytesType)
	b = protowire.AppendVarint(b, uint64(inner))
	b = protowire.AppendTag(b, 1, protowire.VarintType)
	b = protowire.AppendVarint(b, id)
	if r.end {
		b = protowire.AppendTag(b, 2, protowire.VarintType)
		b = protowire.AppendVarint(b, 1)
	}
	b = protowire.AppendTag(b, r.kind, protowire.BytesType)
	return protowire.AppendBytes(b, r.body)
}

// Fields reflopd reads from forwarded bodies, by a walk that follows the
// protobuf merge rules: a repeated field collects every occurrence, a
// scalar keeps the last.

// executeInfo returns an Execute body's graph hash and the dataset ids its
// bindings name (every one, so each is checked).
func executeInfo(body []byte) (hash []byte, datasets [][]byte, err error) {
	err = wire.Walk(body, func(f wire.Field) error {
		switch {
		case f.Num == 1 && f.Type == protowire.BytesType:
			hash = f.Bytes
		case f.Num == 2 && f.Type == protowire.BytesType:
			id, ok, err := bindingDataset(f.Bytes)
			if ok {
				datasets = append(datasets, id)
			}
			return err
		}
		return nil
	})
	return hash, datasets, err
}

// bindingDataset returns the dataset id a Binding body ends up with, as
// decoding would: value is a oneof, so a later handle, inline or scalar
// replaces a dataset, two dataset occurrences merge, and within them the
// last dataset_id wins.
func bindingDataset(b []byte) (id []byte, ok bool, err error) {
	err = wire.Walk(b, func(f wire.Field) error {
		switch f.Num {
		case 1, 2, 3:
			id, ok = nil, false
		case 4:
			if f.Type != protowire.BytesType {
				return nil
			}
			if !ok {
				id, ok = []byte{}, true
			}
			return wire.Walk(f.Bytes, func(d wire.Field) error {
				if d.Num == 1 && d.Type == protowire.BytesType {
					id = d.Bytes
				}
				return nil
			})
		}
		return nil
	})
	return id, ok, err
}

// graphCounts is what the register audit record says of a graph.
type graphCounts struct {
	nodes, inputs int
	ops           map[uint32]int // nodes by op id
}

// graphOps counts a RegisterGraph body's nodes (by op id) and inputs.
func graphOps(body []byte) (g graphCounts, err error) {
	g.ops = map[uint32]int{}
	err = wire.Walk(body, func(gf wire.Field) error {
		if gf.Num != 1 || gf.Type != protowire.BytesType {
			return nil
		}
		return wire.Walk(gf.Bytes, func(f wire.Field) error {
			switch {
			case f.Num == 3 && f.Type == protowire.BytesType:
				g.inputs++
			case f.Num == 4 && f.Type == protowire.BytesType:
				var op uint32
				err := wire.Walk(f.Bytes, func(n wire.Field) error {
					if n.Num == 1 && n.Type == protowire.VarintType {
						op = uint32(n.Value)
					}
					return nil
				})
				g.nodes++
				g.ops[op]++
				return err
			}
			return nil
		})
	})
	return g, err
}

// uploadFinal reports an UploadTensor body's final flag.
func uploadFinal(body []byte) (final bool, err error) {
	err = wire.Walk(body, func(f wire.Field) error {
		if f.Num == 5 && f.Type == protowire.VarintType {
			final = f.Value != 0
		}
		return nil
	})
	return final, err
}
