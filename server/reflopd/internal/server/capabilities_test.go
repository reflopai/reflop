// SPDX-License-Identifier: Apache-2.0

package server

import (
	"bytes"
	"errors"
	"log"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/reflopai/reflop/pkg/opset"
	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/config"
	"github.com/reflopai/reflop/server/reflopd/internal/paths"
	"github.com/reflopai/reflop/server/reflopd/internal/usage"
)

// A Tier 2 capability the Owner turns off is neither offered as a capability
// (`reflop status` lists it) nor through its operators.
func TestCapabilitiesFollowTheOwnersToggles(t *testing.T) {
	cells := []uint32{}
	for _, n := range []string{"aten._thnn_fused_lstm_cell.default", "aten._thnn_fused_lstm_cell_backward_impl.default",
		"aten._thnn_fused_gru_cell.default", "aten._thnn_fused_gru_cell_backward.default"} {
		o, ok := opset.ByName(n)
		if !ok || o.Capability != "rnn_fused" {
			t.Fatalf("%s: %+v %v", n, o, ok)
		}
		cells = append(cells, o.ID)
	}
	abs, _ := opset.ByName("aten.abs.default")
	slot := &DeviceSlot{PB: &pb.Device{Kind: pb.DeviceKind_DEVICE_CUDA}, Caps: []string{"linalg", "rnn_fused", "fp8"},
		Enabled: append([]uint32{abs.ID}, cells...)}
	for _, on := range []bool{false, true} {
		s := testServer(8)
		s.config.Ops.Capabilities["rnn_fused"] = on
		ready := []*DeviceSlot{slot}
		s.slots.Store(&ready)
		c := s.capabilitiesFor(&auth.Identity{Name: "alice"})
		if got := slices.Contains(c.Capabilities, "rnn_fused"); got != on {
			t.Errorf("rnn_fused %v: advertised %v (%v)", on, got, c.Capabilities)
		}
		for _, id := range cells {
			if got := slices.Contains(c.EnabledOpIds, id); got != on {
				t.Errorf("rnn_fused %v: op %d enabled %v", on, id, got)
			}
		}
		if !slices.Contains(c.Capabilities, "linalg") || !slices.Contains(c.EnabledOpIds, abs.ID) {
			t.Errorf("rnn_fused %v: other capabilities or ops dropped: %v %v", on, c.Capabilities, c.EnabledOpIds)
		}
	}
}

// rnn_sequence off drops reflop.lstm/gru on every slot; rnn_fused off keeps
// them (the worker then writes the cells out, ADR-077).
func TestRNNSequenceSwitch(t *testing.T) {
	var ids []uint32
	for _, n := range []string{"reflop.lstm.default", "reflop.lstm_backward.default", "reflop.gru.default",
		"reflop.gru_backward.default"} {
		o, ok := opset.ByName(n)
		if !ok || o.Capability != "rnn_sequence" {
			t.Fatalf("%s: %+v %v", n, o, ok)
		}
		ids = append(ids, o.ID)
	}
	for _, kind := range []pb.DeviceKind{pb.DeviceKind_DEVICE_CUDA, pb.DeviceKind_DEVICE_CPU} {
		for _, c := range []struct {
			key    string
			on, ok bool
		}{{"rnn_sequence", false, false}, {"rnn_sequence", true, true}, {"rnn_fused", false, true}} {
			s := testServer(8)
			s.config.Ops.Capabilities[c.key] = c.on
			slot := &DeviceSlot{PB: &pb.Device{Kind: kind}, Caps: []string{"rnn_sequence", "rnn_fused"}, Enabled: ids}
			for _, id := range ids {
				if got := slices.Contains(s.filterOps(slot), id); got != c.ok {
					t.Errorf("%v, %s %v: op %d enabled %v", kind, c.key, c.on, id, got)
				}
			}
		}
	}
}

// fused_attention off drops reflop.sdpa on GPU slots only (ADR-071).
func TestFusedAttentionSwitchIsForGPUs(t *testing.T) {
	var ids []uint32
	for _, n := range []string{"reflop.sdpa.default", "reflop.sdpa_backward.default"} {
		o, ok := opset.ByName(n)
		if !ok {
			t.Fatalf("%s missing from the opset", n)
		}
		ids = append(ids, o.ID)
	}
	for _, kind := range []pb.DeviceKind{pb.DeviceKind_DEVICE_CUDA, pb.DeviceKind_DEVICE_CPU} {
		for _, on := range []bool{false, true} {
			s := testServer(8)
			s.config.Ops.Capabilities["fused_attention"] = on
			slot := &DeviceSlot{PB: &pb.Device{Kind: kind}, Caps: []string{"fused_attention"}, Enabled: ids}
			got := s.filterOps(slot)
			want := on || kind == pb.DeviceKind_DEVICE_CPU
			for _, id := range ids {
				if slices.Contains(got, id) != want {
					t.Errorf("%v, fused_attention %v: op %d enabled %v", kind, on, id, !want)
				}
			}
		}
	}
}

// cuda_graphs (ADR-076) reaches GPU workers only, on unless turned off.
func TestCUDAGraphsSwitch(t *testing.T) {
	for _, kind := range []pb.DeviceKind{pb.DeviceKind_DEVICE_CUDA, pb.DeviceKind_DEVICE_CPU} {
		for _, set := range []string{"default", "on", "off"} {
			s := testServer(8)
			switch set {
			case "default":
				delete(s.config.Ops.Capabilities, "cuda_graphs")
			case "on", "off":
				s.config.Ops.Capabilities["cuda_graphs"] = set == "on"
			}
			got := s.cudaGraphs(&DeviceSlot{PB: &pb.Device{Kind: kind}})
			if want := kind == pb.DeviceKind_DEVICE_CUDA && set != "off"; got != want {
				t.Errorf("%v, cuda_graphs %s: %v, want %v", kind, set, got, want)
			}
		}
	}
}

// A client that predicts output layouts from the GPU's compute capability
// says so in OpenSession; the worker must hear it, or it refuses the layouts
// an older client would get wrong (GH#237).
func TestCapabilityMetasReachTheWorker(t *testing.T) {
	s := testServer(8)
	slot := &DeviceSlot{PB: &pb.Device{Kind: pb.DeviceKind_DEVICE_CUDA}}
	for _, on := range []bool{false, true} {
		if got := s.workerInit(&Session{Device: slot, capabilityMetas: on}, true).CapabilityMetas; got != on {
			t.Fatalf("capability_metas %v reached the worker as %v", on, got)
		}
	}
}

// ADR-172: the attention kernels a worker's reflop.sdpa runs are facts about
// one GPU. An identity that may use several gets them only if all of them
// report the same set (else none: a wrong no, not a wrong yes).
func TestSdpaCapabilitiesAreThoseOfEveryGPU(t *testing.T) {
	s := testServer(8)
	t4 := &DeviceSlot{PB: &pb.Device{Kind: pb.DeviceKind_DEVICE_CUDA, Index: 0},
		Caps: []string{"linalg", "sdpa_efficient_float32"}}
	a100 := &DeviceSlot{PB: &pb.Device{Kind: pb.DeviceKind_DEVICE_CUDA, Index: 1},
		Caps: []string{"linalg", "sdpa_flash", "sdpa_efficient_float32", "sdpa_efficient_bfloat16"}}
	cpu := &DeviceSlot{PB: &pb.Device{Kind: pb.DeviceKind_DEVICE_CPU}, Caps: []string{"linalg"}}
	ready := []*DeviceSlot{t4, a100, cpu}
	s.slots.Store(&ready)
	c := s.capabilitiesFor(&auth.Identity{Name: "alice"}).Capabilities
	for _, k := range c {
		if strings.HasPrefix(k, "sdpa_") {
			t.Fatalf("GPUs that differ: %v", c)
		}
	}
	if !slices.Contains(c, "linalg") {
		t.Fatalf("capabilities %v", c)
	}
	same := &DeviceSlot{PB: &pb.Device{Kind: pb.DeviceKind_DEVICE_CUDA, Index: 2},
		Caps: []string{"sdpa_efficient_bfloat16", "sdpa_efficient_float32", "sdpa_flash"}}
	two := []*DeviceSlot{a100, same, cpu}
	s.slots.Store(&two)
	if c := s.capabilitiesFor(&auth.Identity{Name: "alice"}).Capabilities; !slices.Contains(c, "sdpa_flash") {
		t.Fatalf("GPUs that agree: %v", c)
	}
	one := []*DeviceSlot{a100, cpu}
	s.slots.Store(&one)
	if c := s.capabilitiesFor(&auth.Identity{Name: "alice"}).Capabilities; !slices.Contains(c, "sdpa_flash") {
		t.Fatalf("one GPU: %v", c)
	}
}

// The capabilities the Owner turned off reach the worker by name, so its
// dtype gates (complex, fp8) hold as well as the operators (GH#364).
func TestCapabilitiesOffReachTheWorker(t *testing.T) {
	cfg := config.Defaults()
	if got := capabilitiesOff(cfg); len(got) != 0 {
		t.Fatalf("defaults: %v", got)
	}
	cfg.Ops.Capabilities["fp8"] = false
	cfg.Ops.Capabilities["complex"] = false
	cfg.Ops.Capabilities["session_profiler"] = false // hidden only (ADR-171)
	if got := capabilitiesOff(cfg); !slices.Equal(got, []string{"complex", "fp8"}) {
		t.Fatalf("got %v", got)
	}
	// A session's worker gets them; the device probe does not, so the
	// device's table keeps the operators a later reload may turn back on.
	s := testServer(8)
	s.config = cfg
	abs, _ := opset.ByName("aten.abs.default")
	for _, enabled := range [][]uint32{nil, {abs.ID}} {
		slot := &DeviceSlot{PB: &pb.Device{Kind: pb.DeviceKind_DEVICE_CPU}, Enabled: enabled}
		init := s.workerInit(&Session{Device: slot}, false)
		if want := enabled != nil; (len(init.CapabilitiesOff) > 0) != want || init.EnabledOpsRestricted != want {
			t.Errorf("enabled %v: capabilities_off %v, restricted %v", enabled, init.CapabilitiesOff,
				init.EnabledOpsRestricted)
		}
	}
}

// GH#364: a reload that changes [ops] says the running sessions keep their
// operator set; a reload with a misspelt name fails and keeps the old config.
func TestOpsReload(t *testing.T) {
	dir := t.TempDir()
	s := testServer(8)
	var logged strings.Builder
	s.logger = log.New(&logged, "", 0)
	s.layout = paths.Layout{Config: dir, State: dir}
	ids, err := auth.Open(filepath.Join(dir, "identities"))
	if err != nil {
		t.Fatal(err)
	}
	s.ids = ids
	if s.usage, err = usage.Open(filepath.Join(dir, "usage.json"), filepath.Join(dir, "audit"), ids.All); err != nil {
		t.Fatal(err)
	}
	alice, err := ids.AddKey("alice", bytes.Repeat([]byte{1}, 32), "ssh", "")
	if err != nil {
		t.Fatal(err)
	}
	s.sessions["x"] = &Session{Identity: auth.Identity{ID: alice.ID}} // counted; no worker to push to
	write := func(body string) {
		if err := os.WriteFile(s.layout.ConfigFile(), []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write("[ops]\ndisabled = [\"aten.mm.default\"]\n")
	if err := s.Reload(); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(logged.String(), "the 1 running session(s) keep theirs") {
		t.Fatalf("log: %q", logged.String())
	}
	if s.opsGen.Load() != 1 {
		t.Fatalf("ops generation %d after one change", s.opsGen.Load())
	}
	logged.Reset()
	if err := s.Reload(); err != nil || logged.Len() != 0 || s.opsGen.Load() != 1 {
		t.Fatalf("unchanged [ops]: %v %q, generation %d", err, logged.String(), s.opsGen.Load())
	}
	write("[ops]\ndisabled = [\"aten.mm\"]\n")
	if err := s.Reload(); err == nil || !strings.Contains(err.Error(), "aten.mm.default") {
		t.Fatalf("misspelt name: %v", err)
	}
	if got := s.cfg().Ops.Disabled; !slices.Equal(got, []string{"aten.mm.default"}) {
		t.Fatalf("config after a failed reload: %v", got)
	}
}

// Guests are not told of dtypes the worker refuses; the probe's info stays
// whole (#390's review).
func TestAdvertisedDtypesFollowTheSwitches(t *testing.T) {
	info := &pb.DeviceInfo{Dtypes: []pb.DType{pb.DType_DTYPE_FLOAT32, pb.DType_DTYPE_COMPLEX64,
		pb.DType_DTYPE_COMPLEX128, pb.DType_DTYPE_FLOAT8_E4M3FN}}
	cfg := config.Defaults()
	if got := advertisedInfo(info, cfg); got != info {
		t.Fatal("copied with every switch on")
	}
	cfg.Ops.Capabilities["complex"] = false
	got := advertisedInfo(info, cfg).Dtypes
	if !slices.Equal(got, []pb.DType{pb.DType_DTYPE_FLOAT32, pb.DType_DTYPE_FLOAT8_E4M3FN}) {
		t.Fatalf("advertised %v", got)
	}
	if len(info.Dtypes) != 4 {
		t.Fatalf("the probe's info changed: %v", info.Dtypes)
	}
}

// A worker that took [ops] before a reload changed them is not published:
// the reload's count and reflopd kill would miss it (#390's review).
func TestSessionStartedBeforeAnOpsReloadIsRefused(t *testing.T) {
	s := testServer(8)
	slot := &DeviceSlot{PB: &pb.Device{Kind: pb.DeviceKind_DEVICE_CPU}, Enabled: []uint32{1}}
	sess := &Session{ID: [16]byte{9}, Device: slot}
	s.workerInit(sess, false)
	s.opsGen.Add(1) // a reload that changed [ops]
	if err := s.publishSession(sess, nil); !errors.Is(err, errOpsChanged) {
		t.Fatalf("published a stale worker: %v", err)
	}
	s.workerInit(sess, false)
	if err := s.publishSession(sess, nil); err != nil {
		t.Fatal(err)
	}
}
