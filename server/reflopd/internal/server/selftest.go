// SPDX-License-Identifier: Apache-2.0

package server

import (
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/reflopai/reflop/pkg/opset"
	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/server/reflopd/internal/gpu"
	"github.com/reflopai/reflop/server/reflopd/internal/sandbox"
	"github.com/reflopai/reflop/server/reflopd/internal/supervisor"
)

func opID(name string) uint32 {
	o, _ := opset.ByName(name)
	return o.ID
}

func f32bytes(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
	}
	return b
}

// SelfTest runs a functional check (and, with security, external isolation
// checks) on a fresh worker per device.
//
// A GPU whose memory is all in use (the worker cannot create a CUDA
// context) is skipped and returned in skipped, as long as another device
// passes. The GPU is not broken: the Owner's own programs or a desktop
// session hold its memory, and the daemon serves it once that is freed
// (Prepare, retryPending). Every worker still applies the sandbox and fails
// closed on its own; the device that passed shows the sandbox works here.
func (s *Server) SelfTest(ctx context.Context, out io.Writer, security bool) (skipped []string, err error) {
	passed := 0
	for _, slot := range s.devices() {
		sess := &Session{Device: slot, srv: s, numerics: s.allowedNumerics(nil), routes: map[uint64]*route{}, quiet: true}
		copy(sess.ID[:], []byte(fmt.Sprintf("selftest-%d-%d", slot.PB.Kind, time.Now().UnixNano()%1e6)))
		t0 := time.Now()
		w, err := s.spawnWorker(ctx, sess)
		if err != nil {
			if gpuFull(slot, err) {
				why := gpuFullNote(slot, gpu.MemoryUse)
				fmt.Fprintf(out, "  %s: skipped: %s\n", slot.Name, why)
				skipped = append(skipped, slot.Name+": "+why)
				continue
			}
			return skipped, fmt.Errorf("%s: %w", slot.Name, err)
		}
		fmt.Fprintf(out, "  %s: worker ready in %s (%s)\n", slot.Name, time.Since(t0).Truncate(time.Millisecond), describeSandbox(w))
		err = s.matmulCheck(w, slot)
		if err == nil && security {
			err = isolationChecks(out, w)
		}
		w.Kill("self-test done")
		<-w.Done()
		removeScratch(s.layout.SessionScratch(sess.hex()))
		if err != nil {
			return skipped, fmt.Errorf("%s: %w", slot.Name, err)
		}
		fmt.Fprintf(out, "  %s: matmul OK\n", slot.Name)
		passed++
	}
	if passed == 0 && len(skipped) > 0 {
		return skipped, fmt.Errorf("no device could be tested: %s", strings.Join(skipped, "; "))
	}
	return skipped, nil
}

// gpuFull reports whether a worker for slot failed to start only because the
// GPU had no free memory (for example cuDevicePrimaryCtxRetain returning
// CUDA_ERROR_OUT_OF_MEMORY).
func gpuFull(slot *DeviceSlot, err error) bool {
	m := strings.ToLower(err.Error())
	return slot.GPU != nil && strings.Contains(m, "cuda") && strings.Contains(m, "out of memory")
}

func gpuFullNote(slot *DeviceSlot, use func(gpu.GPU) (uint64, uint64, bool)) string {
	held := ""
	if used, total, ok := use(*slot.GPU); ok {
		held = fmt.Sprintf(" (%d of %d MiB in use)", used, total)
	}
	return "the GPU has no free memory for a worker" + held + ". Other programs hold it; `nvidia-smi` lists them"
}

func (s *Server) matmulCheck(w *supervisor.Worker, slot *DeviceSlot) error {
	mm := opID("aten.mm.default")
	meta := &pb.TensorMeta{Dtype: pb.DType_DTYPE_FLOAT32, Shape: []int64{2, 2}}
	g := &pb.Graph{OpsetVersion: 1, Device: slot.PB,
		Inputs: []*pb.GraphInput{{Kind: pb.GraphInput_KIND_TENSOR, Meta: meta}, {Kind: pb.GraphInput_KIND_TENSOR, Meta: meta}},
		Nodes: []*pb.Node{{OpId: mm, Args: []*pb.Arg{
			{Value: &pb.Arg_Tensor{Tensor: &pb.ValueRef{Ref: &pb.ValueRef_GraphInput{GraphInput: 0}}}},
			{Value: &pb.Arg_Tensor{Tensor: &pb.ValueRef{Ref: &pb.ValueRef_GraphInput{GraphInput: 1}}}},
		}}},
		Outputs:    []*pb.ValueRef{{Ref: &pb.ValueRef_NodeOutput{NodeOutput: &pb.NodeOutput{Node: 0, Output: 0}}}},
		OutputMeta: []*pb.TensorMeta{meta},
	}
	call := func(env *pb.Envelope) (*pb.Envelope, error) {
		if err := w.Send(&pb.WorkerEnvelope{Body: &pb.WorkerEnvelope_Client{Client: env}}); err != nil {
			return nil, err
		}
		for {
			r, err := w.Recv()
			if err != nil {
				return nil, err
			}
			if c := r.GetClient(); c != nil && c.RequestId == env.RequestId {
				if e := c.GetError(); e != nil {
					return nil, fmt.Errorf("%s: %s", e.Code, e.Message)
				}
				return c, nil
			}
		}
	}
	reg, err := call(&pb.Envelope{RequestId: 1, Body: &pb.Envelope_RegisterGraph{RegisterGraph: &pb.RegisterGraph{Graph: g}}})
	if err != nil {
		return fmt.Errorf("register: %w", err)
	}
	a := &pb.SmallTensor{Meta: meta, Data: f32bytes([]float32{1, 2, 3, 4})}
	b := &pb.SmallTensor{Meta: meta, Data: f32bytes([]float32{5, 6, 7, 8})}
	res, err := call(&pb.Envelope{RequestId: 2, Body: &pb.Envelope_Execute{Execute: &pb.Execute{
		GraphHash: reg.GetGraphRegistered().GraphHash,
		Bindings:  []*pb.Binding{{Value: &pb.Binding_Inline{Inline: a}}, {Value: &pb.Binding_Inline{Inline: b}}},
		Outputs:   []*pb.OutputSpec{{Kind: pb.OutputSpec_KIND_RETURN}},
	}}})
	if err != nil {
		return fmt.Errorf("execute: %w", err)
	}
	got := res.GetExecuteResult().Returned[0].Data
	want := f32bytes([]float32{19, 22, 43, 50})
	if string(got) != string(want) {
		return fmt.Errorf("matmul returned wrong values")
	}
	return nil
}

// landlockApplied is the self-test's Landlock check: a domain applied, on a
// kernel that has Landlock. ABI 0 is a failure, not a pass (ADR-186).
func landlockApplied(r sandbox.HelperReport) bool { return r.Landlock && r.LandlockABI > 0 }

// sameNS reports whether the worker (pid) shares reflopd's namespace of a
// kind; an unreadable one counts as shared, so the check fails closed.
func sameNS(pid, kind string) bool {
	own, err1 := os.Readlink("/proc/self/ns/" + kind)
	its, err2 := os.Readlink("/proc/" + pid + "/ns/" + kind)
	return err1 != nil || err2 != nil || own == its
}

// isolationChecks verifies the sandbox from the outside (release builds
// carry no probe code inside the worker; tests/security/isolation runs the
// in-worker probes in test builds).
func isolationChecks(out io.Writer, w *supervisor.Worker) error {
	pid := strconv.Itoa(w.PID())
	st, err := os.ReadFile("/proc/" + pid + "/status")
	if err != nil {
		return err
	}
	field := func(k string) string {
		for _, l := range strings.Split(string(st), "\n") {
			if v, ok := strings.CutPrefix(l, k+":"); ok {
				return strings.TrimSpace(v)
			}
		}
		return ""
	}
	var fails []string
	check := func(ok bool, what string) {
		mark := "ok  "
		if !ok {
			mark = "FAIL"
			fails = append(fails, what)
		}
		fmt.Fprintf(out, "    [%s] %s\n", mark, what)
	}
	check(field("NoNewPrivs") == "1", "no_new_privs is set")
	check(field("Seccomp") == "2", "seccomp filter mode is active")
	check(field("CapEff") == "0000000000000000", "no effective capabilities")
	env, _ := os.ReadFile("/proc/" + pid + "/environ")
	leaked := []string{}
	for _, kv := range strings.Split(string(env), "\x00") {
		k, _, _ := strings.Cut(kv, "=")
		switch k {
		case "", "CUBLAS_WORKSPACE_CONFIG", "LANG", "HOME", "TMPDIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "CUDA_MODULE_LOADING", "CUDA_DEVICE_ORDER",
			"TORCHINDUCTOR_DISABLE", "PYTORCH_NVML_BASED_CUDA_CHECK", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH":
		default:
			leaked = append(leaked, k)
		}
	}
	check(len(leaked) == 0, "environment contains only the allowlist")
	socks, err := openSockets("/proc/" + pid)
	extra := extraSockets("/proc/"+pid, socks, w.PID(), len(w.Spec.GPUUUIDs) > 0)
	check(err == nil && len(extra) == 0, "only the expected sockets are open")
	if err != nil {
		fmt.Fprintf(out, "           cannot list the worker's open files: %v\n", err)
	}
	// Name each extra socket so the Owner can tell what opened it (GH#241).
	for _, x := range extra {
		fmt.Fprintf(out, "           extra socket: fd %d: %s\n", x.FD, describeSocket("/proc/"+pid, x.Inode))
	}
	check(landlockApplied(w.Report), fmt.Sprintf("landlock domain applied (abi %d)", w.Report.LandlockABI))
	if w.Report.Landlock && !w.Report.Scoped {
		fmt.Fprintf(out, "    [note] signals not scoped by Landlock (abi %d < 6): seccomp alone keeps the worker's signals to itself\n", w.Report.LandlockABI)
	}
	// What reflopd set up for the worker, checked on the running process.
	if w.Spec.UserNS {
		check(!sameNS(pid, "user") && !sameNS(pid, "net"), "own user and network namespaces")
	}
	if w.Spec.CG != nil {
		self, _ := os.ReadFile("/proc/self/cgroup")
		cg, err := os.ReadFile("/proc/" + pid + "/cgroup")
		check(err == nil && string(cg) != string(self), "own cgroup")
	}
	if len(fails) > 0 {
		return fmt.Errorf("isolation checks failed: %s", strings.Join(fails, "; "))
	}
	return nil
}
