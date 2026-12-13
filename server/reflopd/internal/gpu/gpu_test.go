// SPDX-License-Identifier: Apache-2.0

package gpu

import (
	"os"
	"path/filepath"
	"testing"
)

func TestDetectDoesNotPanic(t *testing.T) {
	inf := Detect()
	t.Logf("%+v", inf)
}

func TestParseMemoryUse(t *testing.T) {
	if u, tot, ok := parseMemoryUse("11723, 12227\n"); !ok || u != 11723 || tot != 12227 {
		t.Fatalf("got %d %d %v", u, tot, ok)
	}
	for _, s := range []string{"", "[N/A], [N/A]", "11723", "1, 0"} {
		if _, _, ok := parseMemoryUse(s); ok {
			t.Errorf("%q parsed", s)
		}
	}
}

func TestSelectGPUsByIndexAndUUID(t *testing.T) {
	a := GPU{Index: 2, UUID: "GPU-00000000-1111-2222-3333-000000000000"}
	b := GPU{Index: 0, UUID: "GPU-00000000-1111-2222-3333-111111111111"}
	info := Info{GPUs: []GPU{b, a}}
	selected, err := Select(info, []string{"2", a.StableUUID()}, []int{0})
	if err != nil || len(selected.GPUs) != 1 || selected.GPUs[0] != a {
		t.Fatalf("explicit selection: %v, %v", selected.GPUs, err)
	}
	a.Index, b.Index = b.Index, a.Index
	info.GPUs = []GPU{a, b}
	selected, err = Select(info, []string{a.StableUUID()}, nil)
	if err != nil || len(selected.GPUs) != 1 || selected.GPUs[0] != a {
		t.Fatalf("UUID selection after index change: %v, %v", selected.GPUs, err)
	}
	if _, err := Select(info, []string{"1"}, nil); err == nil {
		t.Fatal("accepted a missing physical index")
	}
	if selected, err = Select(info, nil, []int{2}); err != nil || len(selected.GPUs) != 1 || selected.GPUs[0] != b {
		t.Fatalf("[devices] cuda selection: %v, %v", selected.GPUs, err)
	}
	// A configured index that matches no GPU used to leave CPU only (GH#281).
	if _, err := Select(info, nil, []int{0, 3}); err == nil {
		t.Fatal("[devices] cuda accepted a missing physical index")
	}
}

// A GPU in PCI domain 1 must not take the minor of the domain-0 GPU at the
// same bus, device and function.
func TestMinorForBusComparesTheDomain(t *testing.T) {
	dir := t.TempDir()
	for name, minor := range map[string]string{"0000:01:00.0": "0", "0001:01:00.0": "1", "0000:41:00.0": "2"} {
		if err := os.MkdirAll(filepath.Join(dir, name), 0o755); err != nil {
			t.Fatal(err)
		}
		info := "Model: \t\t NVIDIA\nDevice Minor: \t " + minor + "\n"
		if err := os.WriteFile(filepath.Join(dir, name, "information"), []byte(info), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for bus, want := range map[string]int{
		"00000000:01:00.0": 0,
		"00000001:01:00.0": 1,
		"0001:01:00.0":     1,
		"00000000:41:00.0": 2,
		"00000000:41:00.1": -1,
		"00000002:01:00.0": -1,
		"01:00.0":          0,
		"garbage":          -1,
	} {
		if got := minorIn(dir, bus); got != want {
			t.Errorf("minorIn(%q) = %d, want %d", bus, got, want)
		}
	}
}
