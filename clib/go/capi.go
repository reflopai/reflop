// SPDX-License-Identifier: Apache-2.0

// Command libreflop builds the reFLOP C API as a shared library:
//
//	go build -buildmode=c-shared -o libreflop.so ./clib/go
package main

/*
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
// Same layout as include/reflop.h (which adds const qualifiers; the ABI is
// identical). The public header is not included here because cgo writes its
// own prototypes without const.
typedef int reflop_dtype;
typedef struct { uint8_t bytes[16]; } reflop_handle;
typedef struct { uint8_t bytes[32]; } reflop_graph_id;
typedef struct { int32_t node; uint32_t index; } reflop_value;
typedef uint64_t reflop_session;
typedef uint64_t reflop_graph;
// lasterror.c: thread-local storage for reflop_last_error().
void reflop_set_error(const char *msg, size_t n);
const char *reflop_get_error(void);
*/
import "C"

import (
	"errors"
	"fmt"
	"math"
	"sync"
	"unsafe"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
)

const version = "0.9.6"

// Return codes besides 0 (include/reflop.h).
const (
	errGeneric = -1
	errRange   = -34 // REFLOP_ERANGE: the caller's buffer is too small
)

var (
	mu       sync.Mutex
	nextObj  uint64
	sessions = map[uint64]*conn{}
	graphs   = map[uint64]*builder{}
	verC     = C.CString(version)
)

// fail records err for the calling thread and returns -1. Exported
// functions run on the C thread that called them, so the message is
// per-thread (SEC_SWEEP L1).
func fail(err error) C.int { return failWith(errGeneric, err) }

func failWith(code C.int, err error) C.int {
	msg := sanitize(err.Error())
	cs := C.CString(msg)
	C.reflop_set_error(cs, C.size_t(len(msg)))
	C.free(unsafe.Pointer(cs))
	return code
}

func ok() C.int { return 0 }

// guard turns a panic into an error return. Go ends the whole program for a
// panic that leaves an exported function, and the program is the caller's.
// Every exported function that takes arguments defers it (or its own form).
func guard(rc *C.int) {
	if p := recover(); p != nil {
		*rc = fail(internal(p))
	}
}

func internal(p any) error { return fmt.Errorf("internal error in libreflop: %v", p) }

//export reflop_last_error
func reflop_last_error() *C.char { return (*C.char)(unsafe.Pointer(C.reflop_get_error())) }

//export reflop_version
func reflop_version() *C.char { return verC }

func sess(s C.reflop_session) (*conn, bool) {
	mu.Lock()
	defer mu.Unlock()
	c, ok := sessions[uint64(s)]
	return c, ok
}

func graph(g C.reflop_graph) (*builder, bool) {
	mu.Lock()
	defer mu.Unlock()
	b, ok := graphs[uint64(g)]
	return b, ok
}

func newID() uint64 {
	nextObj++
	return nextObj
}

//export reflop_connect
func reflop_connect(server *C.char, device *C.char, out *C.reflop_session) (rc C.int) {
	defer guard(&rc)
	if out == nil {
		return fail(errNullOut)
	}
	srv, dev := "", "auto"
	if server != nil {
		srv = C.GoString(server)
	}
	if device != nil {
		dev = C.GoString(device)
	}
	c, err := connect(srv, dev)
	if err != nil {
		return fail(err)
	}
	mu.Lock()
	id := newID()
	sessions[id] = c
	mu.Unlock()
	*out = C.reflop_session(id)
	return ok()
}

//export reflop_close
func reflop_close(s C.reflop_session) (rc C.int) {
	defer guard(&rc)
	// Forget the handle first: a second close, or a call that starts after
	// this one, gets "invalid session handle". Calls already running finish
	// before the close is sent, or fail with "the session is closed".
	mu.Lock()
	c, found := sessions[uint64(s)]
	delete(sessions, uint64(s))
	mu.Unlock()
	if !found {
		return fail(errBad("session"))
	}
	c.closeSession()
	return ok()
}

type badErr string

func (e badErr) Error() string { return "invalid " + string(e) + " handle" }
func errBad(what string) error { return badErr(what) }

// errNullOut is checked before any work: a NULL out found after a connect,
// upload or register would leave a session or handle nobody can name.
var errNullOut = errors.New("out is NULL")

const maxDims = 64

func meta(dtype C.reflop_dtype, ndim C.int, shape *C.int64_t) (*pb.TensorMeta, error) {
	m := &pb.TensorMeta{Dtype: pb.DType(dtype)}
	if ndim < 0 || ndim > maxDims {
		return nil, fmt.Errorf("ndim must be between 0 and %d", maxDims)
	}
	if ndim > 0 {
		if shape == nil {
			return nil, errors.New("shape is NULL")
		}
		sh := unsafe.Slice((*int64)(unsafe.Pointer(shape)), int(ndim))
		m.Shape = append([]int64(nil), sh...)
	}
	return m, nil
}

//export reflop_upload
func reflop_upload(s C.reflop_session, dtype C.reflop_dtype, ndim C.int, shape *C.int64_t, data unsafe.Pointer,
	nbytes C.size_t, out *C.reflop_handle) (rc C.int) {
	defer guard(&rc)
	if out == nil {
		return fail(errNullOut)
	}
	c, found := sess(s)
	if !found {
		return fail(errBad("session"))
	}
	m, err := meta(dtype, ndim, shape)
	if err != nil {
		return fail(err)
	}
	// The byte count must be exactly shape x dtype size, checked before any
	// memory is read (SEC_SWEEP L2: size_t is never narrowed).
	want, err := tensorBytes(m)
	if err != nil {
		return fail(err)
	}
	if uint64(nbytes) != want {
		return fail(fmt.Errorf("nbytes is %d, but the shape and dtype need %d bytes", uint64(nbytes), want))
	}
	if want > math.MaxInt {
		return fail(errors.New("tensor is too large for this platform"))
	}
	var buf []byte
	if want > 0 {
		if data == nil {
			return fail(errors.New("data is NULL"))
		}
		// Read in place: upload sends synchronously and keeps no reference.
		buf = unsafe.Slice((*byte)(data), int(want))
	}
	h, err := c.upload(m, buf)
	if err != nil {
		return fail(err)
	}
	C.memcpy(unsafe.Pointer(&out.bytes[0]), unsafe.Pointer(&h[0]), 16)
	return ok()
}

func handle(h C.reflop_handle) []byte { return C.GoBytes(unsafe.Pointer(&h.bytes[0]), 16) }

//export reflop_fetch
func reflop_fetch(s C.reflop_session, h C.reflop_handle, buf unsafe.Pointer, capacity C.size_t, nbytes *C.size_t) (rc C.int) {
	defer guard(&rc)
	c, found := sess(s)
	if !found {
		return fail(errBad("session"))
	}
	if nbytes == nil {
		return fail(errors.New("nbytes is NULL; it receives the tensor size"))
	}
	if buf == nil && capacity > 0 {
		return fail(errors.New("buf is NULL but cap is not 0"))
	}
	if buf == nil {
		// Size query: known for every handle this session made, without a
		// request (a fetch would download the whole tensor).
		if n, known := c.size(handle(h)); known {
			*nbytes = C.size_t(n)
			return ok()
		}
	}
	data, err := c.fetch(handle(h))
	if err != nil {
		return fail(err)
	}
	*nbytes = C.size_t(len(data))
	if buf == nil {
		return ok() // size query
	}
	// A short buffer is an error, never a silent partial copy (SEC_SWEEP L3).
	if uint64(len(data)) > uint64(capacity) {
		return failWith(errRange, fmt.Errorf("the tensor has %d bytes but the buffer holds %d", len(data), uint64(capacity)))
	}
	if len(data) > 0 {
		C.memcpy(buf, unsafe.Pointer(&data[0]), C.size_t(len(data)))
	}
	return ok()
}

//export reflop_free
func reflop_free(s C.reflop_session, h C.reflop_handle) (rc C.int) {
	defer guard(&rc)
	c, found := sess(s)
	if !found {
		return fail(errBad("session"))
	}
	if err := c.free(handle(h)); err != nil {
		return fail(err)
	}
	return ok()
}

//export reflop_graph_new
func reflop_graph_new() C.reflop_graph {
	mu.Lock()
	defer mu.Unlock()
	id := newID()
	graphs[id] = newBuilder()
	return C.reflop_graph(id)
}

//export reflop_graph_free
func reflop_graph_free(g C.reflop_graph) {
	mu.Lock()
	delete(graphs, uint64(g))
	mu.Unlock()
}

// badValue is the value of a failed reflop_graph_input or reflop_op_end.
// Every call that takes a value refuses it.
var badValue = C.reflop_value{node: -2}

//export reflop_graph_input
func reflop_graph_input(g C.reflop_graph, dtype C.reflop_dtype, ndim C.int, shape *C.int64_t) (v C.reflop_value) {
	defer func() {
		if p := recover(); p != nil {
			fail(internal(p))
			v = badValue
		}
	}()
	b, found := graph(g)
	if !found {
		fail(errBad("graph"))
		return badValue
	}
	m, err := meta(dtype, ndim, shape)
	if err != nil {
		fail(err)
		return badValue
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	in := b.input(m)
	return C.reflop_value{node: C.int32_t(in.node), index: C.uint32_t(in.index)}
}

func withGraph(g C.reflop_graph, f func(*builder) error) C.int {
	b, found := graph(g)
	if !found {
		return fail(errBad("graph"))
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := f(b); err != nil {
		return fail(err)
	}
	return ok()
}

func gv(v C.reflop_value) value { return value{int32(v.node), uint32(v.index)} }

//export reflop_op_begin
func reflop_op_begin(g C.reflop_graph, op *C.char) (rc C.int) {
	defer guard(&rc)
	return withGraph(g, func(b *builder) error { return b.begin(C.GoString(op)) })
}

//export reflop_arg_tensor
func reflop_arg_tensor(g C.reflop_graph, v C.reflop_value) (rc C.int) {
	defer guard(&rc)
	return withGraph(g, func(b *builder) error {
		r, err := ref(gv(v))
		if err != nil {
			return err
		}
		return b.push(&pb.Arg{Value: &pb.Arg_Tensor{Tensor: r}})
	})
}

//export reflop_arg_tensors
func reflop_arg_tensors(g C.reflop_graph, vs *C.reflop_value, n C.int) (rc C.int) {
	defer guard(&rc)
	if n < 0 || (n > 0 && vs == nil) {
		return fail(errors.New("invalid tensor list"))
	}
	return withGraph(g, func(b *builder) error {
		l := &pb.TensorList{}
		for _, v := range unsafe.Slice(vs, int(n)) {
			r, err := ref(gv(v))
			if err != nil {
				return err
			}
			l.Items = append(l.Items, r)
		}
		return b.push(&pb.Arg{Value: &pb.Arg_Tensors{Tensors: l}})
	})
}

//export reflop_arg_int
func reflop_arg_int(g C.reflop_graph, v C.int64_t) (rc C.int) {
	defer guard(&rc)
	return withGraph(g, func(b *builder) error { return b.push(&pb.Arg{Value: &pb.Arg_I{I: int64(v)}}) })
}

//export reflop_arg_ints
func reflop_arg_ints(g C.reflop_graph, v *C.int64_t, n C.int) (rc C.int) {
	defer guard(&rc)
	if n < 0 || (n > 0 && v == nil) {
		return fail(errors.New("invalid int list"))
	}
	return withGraph(g, func(b *builder) error {
		vals := append([]int64(nil), unsafe.Slice((*int64)(unsafe.Pointer(v)), int(n))...)
		return b.push(&pb.Arg{Value: &pb.Arg_Ints{Ints: &pb.Int64List{Values: vals}}})
	})
}

//export reflop_arg_float
func reflop_arg_float(g C.reflop_graph, v C.double) (rc C.int) {
	defer guard(&rc)
	return withGraph(g, func(b *builder) error { return b.push(&pb.Arg{Value: &pb.Arg_F{F: float64(v)}}) })
}

//export reflop_arg_bool
func reflop_arg_bool(g C.reflop_graph, v C.int) (rc C.int) {
	defer guard(&rc)
	return withGraph(g, func(b *builder) error { return b.push(&pb.Arg{Value: &pb.Arg_B{B: v != 0}}) })
}

//export reflop_arg_dtype
func reflop_arg_dtype(g C.reflop_graph, v C.reflop_dtype) (rc C.int) {
	defer guard(&rc)
	return withGraph(g, func(b *builder) error { return b.push(&pb.Arg{Value: &pb.Arg_Dtype{Dtype: pb.DType(v)}}) })
}

//export reflop_arg_enum
func reflop_arg_enum(g C.reflop_graph, v *C.char) (rc C.int) {
	defer guard(&rc)
	return withGraph(g, func(b *builder) error { return b.enum(C.GoString(v)) })
}

//export reflop_arg_device
func reflop_arg_device(g C.reflop_graph) (rc C.int) {
	defer guard(&rc)
	return withGraph(g, func(b *builder) error {
		return b.push(&pb.Arg{Value: &pb.Arg_Device{Device: &pb.Device{}}}) // filled at register time
	})
}

//export reflop_arg_none
func reflop_arg_none(g C.reflop_graph) (rc C.int) {
	defer guard(&rc)
	return withGraph(g, func(b *builder) error { return b.push(&pb.Arg{Value: &pb.Arg_None{None: true}}) })
}

//export reflop_op_end
func reflop_op_end(g C.reflop_graph, out *C.reflop_value) (rc C.int) {
	defer guard(&rc)
	if out != nil {
		*out = badValue // until the node is there, so an unchecked error cannot leave an older value
	}
	return withGraph(g, func(b *builder) error {
		v, err := b.end()
		if err == nil && out != nil {
			out.node, out.index = C.int32_t(v.node), C.uint32_t(v.index)
		}
		return err
	})
}

//export reflop_graph_output
func reflop_graph_output(g C.reflop_graph, v C.reflop_value, dtype C.reflop_dtype, ndim C.int, shape *C.int64_t) (rc C.int) {
	defer guard(&rc)
	return withGraph(g, func(b *builder) error {
		m, err := meta(dtype, ndim, shape)
		if err != nil {
			return err
		}
		return b.output(gv(v), m)
	})
}

//export reflop_register
func reflop_register(s C.reflop_session, g C.reflop_graph, out *C.reflop_graph_id) (rc C.int) {
	defer guard(&rc)
	if out == nil {
		return fail(errNullOut)
	}
	c, found := sess(s)
	if !found {
		return fail(errBad("session"))
	}
	b, found := graph(g)
	if !found {
		return fail(errBad("graph"))
	}
	p, gr := b.snapshot()
	if p != nil {
		return fail(fmt.Errorf("%s is still open: call reflop_op_end before reflop_register", p.op.Name))
	}
	gr.Device = c.device
	for _, n := range gr.Nodes {
		for _, a := range n.Args {
			if d := a.GetDevice(); d != nil {
				a.Value = &pb.Arg_Device{Device: c.device}
			}
		}
	}
	h, err := c.register(gr)
	if err != nil {
		return fail(err)
	}
	if len(h) != 32 {
		return fail(errors.New("the server sent a graph hash of the wrong length"))
	}
	C.memcpy(unsafe.Pointer(&out.bytes[0]), unsafe.Pointer(&h[0]), 32)
	return ok()
}

//export reflop_execute
func reflop_execute(s C.reflop_session, id C.reflop_graph_id, inputs *C.reflop_handle, nIn C.int,
	outputs *C.reflop_handle, nOut C.int) (rc C.int) {
	defer guard(&rc)
	c, found := sess(s)
	if !found {
		return fail(errBad("session"))
	}
	if nIn < 0 || nOut < 0 || (nIn > 0 && inputs == nil) || (nOut > 0 && outputs == nil) {
		return fail(errors.New("invalid input or output array"))
	}
	var in [][]byte
	for _, h := range unsafe.Slice(inputs, int(nIn)) {
		in = append(in, handle(h))
	}
	outs := unsafe.Slice(outputs, int(nOut))
	newH, err := c.execute(C.GoBytes(unsafe.Pointer(&id.bytes[0]), 32), in, int(nOut))
	if err != nil {
		return fail(err)
	}
	for i := range outs {
		C.memcpy(unsafe.Pointer(&outs[i].bytes[0]), unsafe.Pointer(&newH[i][0]), 16)
	}
	return ok()
}

//export reflop_clear_guard
func reflop_clear_guard(s C.reflop_session) (rc C.int) {
	defer guard(&rc)
	c, found := sess(s)
	if !found {
		return fail(errBad("session"))
	}
	if err := c.clearGuard(); err != nil {
		return fail(err)
	}
	return ok()
}

func main() {}
