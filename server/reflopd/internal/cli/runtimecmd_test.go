// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/reflopai/reflop/server/reflopd/internal/gpu"
	"github.com/reflopai/reflop/server/reflopd/internal/runtime"
)

// prune keeps the runtime that REFLOP_RUNTIME_VARIANT and the installed
// service's --variant pick, and does not remove every runtime unless told
// to (GH#276).
func TestRuntimePruneKeepsRuntimesInUse(t *testing.T) {
	l, run := ownerHome(t)
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("REFLOP_RUNTIME_VARIANT", "cpu")
	lock, err := runtime.Load()
	if err != nil {
		t.Fatal(err)
	}
	arch, err := runtime.Arch()
	if err != nil {
		t.Fatal(err)
	}
	id := func(v string) string { return lock.ID(v, arch) }
	install := func(variant string) {
		t.Helper()
		dir := filepath.Join(l.Runtime, id(variant))
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		b, _ := json.Marshal(runtime.Marker{ID: id(variant), Variant: variant})
		if err := os.WriteFile(filepath.Join(dir, "READY.json"), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	installed := func(variant string) bool {
		_, ok := runtime.Find(l.Runtime, id(variant))
		return ok
	}
	for _, v := range []string{"cpu", "cu126", "cu132"} {
		install(v)
	}
	unit := filepath.Join(os.Getenv("XDG_CONFIG_HOME"), "systemd", "user", unitName)
	os.MkdirAll(filepath.Dir(unit), 0o755)
	if err := os.WriteFile(unit, []byte(userUnit([]string{"/opt/reflopd", "serve", "--variant=cu126"})), 0o644); err != nil {
		t.Fatal(err)
	}
	run(ExitOK, "runtime", "prune")
	if !installed("cpu") || !installed("cu126") || installed("cu132") {
		t.Fatalf("prune kept cpu=%v cu126=%v cu132=%v, want cpu and cu126",
			installed("cpu"), installed("cu126"), installed("cu132"))
	}

	os.Remove(unit)
	t.Setenv("REFLOP_RUNTIME_VARIANT", "cu132")
	mustContain(t, run(ExitUsage, "runtime", "prune"), "every installed runtime")
	if !installed("cpu") || !installed("cu126") {
		t.Fatal("a refused prune removed a runtime")
	}
	run(ExitOK, "runtime", "prune", "--force")
	if installed("cpu") || installed("cu126") {
		t.Fatal("prune --force kept a runtime")
	}
}

// A runtime a running reflopd uses is kept even when prune cannot reach the
// daemon's status socket (a different XDG_RUNTIME_DIR, for example).
func TestRuntimePruneKeepsARuntimeMarkedInUse(t *testing.T) {
	l, run := ownerHome(t)
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("REFLOP_RUNTIME_VARIANT", "cpu")
	lock, err := runtime.Load()
	if err != nil {
		t.Fatal(err)
	}
	arch, err := runtime.Arch()
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range []string{"cpu", "cu126"} {
		dir := filepath.Join(l.Runtime, lock.ID(v, arch))
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		b, _ := json.Marshal(runtime.Marker{ID: lock.ID(v, arch), Variant: v})
		if err := os.WriteFile(filepath.Join(dir, "READY.json"), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := runtime.Use(l.Runtime, lock.ID("cu126", arch)); err != nil {
		t.Fatal(err)
	}
	mustContain(t, run(ExitOK, "runtime", "prune"), "a running reflopd uses it")
	if _, ok := runtime.Find(l.Runtime, lock.ID("cu126", arch)); !ok {
		t.Fatal("prune removed a runtime in use")
	}
}

// systemd removes quotes and backslash escapes from ExecStart= words, so
// quoted flags select the same runtime as unquoted ones.
func TestUnitWords(t *testing.T) {
	for in, want := range map[string]string{
		`/opt/reflopd serve --variant=cu126 --gpu 0`:         "/opt/reflopd|serve|--variant=cu126|--gpu|0",
		`/opt/reflopd serve "--variant=cu126" '--gpu' "0"`:   "/opt/reflopd|serve|--variant=cu126|--gpu|0",
		`"/opt/my dir/reflopd" serve --variant="cu126"`:      "/opt/my dir/reflopd|serve|--variant=cu126",
		`/opt/reflopd serve --gpu=GPU\ 0  --variant 'cu132'`: "/opt/reflopd|serve|--gpu=GPU 0|--variant|cu132",
	} {
		if got := strings.Join(unitWords(in), "|"); got != want {
			t.Errorf("unitWords(%q) = %q, want %q", in, got, want)
		}
	}
}

// runtime install picks what serve picks: over the GPUs [devices] cuda
// selects, so a GPU the service does not serve cannot change the variant.
func TestServeChoiceUsesConfiguredGPUs(t *testing.T) {
	t.Setenv("REFLOP_RUNTIME_VARIANT", "")
	lock, err := runtime.Load()
	if err != nil {
		t.Fatal(err)
	}
	inf := gpu.Info{Driver: "595.71.05", DriverMajor: 595, DriverMinor: 71, GPUs: []gpu.GPU{
		{Index: 0, Name: "old", CCMajor: 6, CCMinor: 1, DeviceMinor: 0},
		{Index: 1, Name: "new", CCMajor: 12, CCMinor: 0, DeviceMinor: 1},
	}}
	for _, c := range []struct {
		configured []int
		want       string
	}{{nil, "cpu"}, {[]int{0}, "cu126"}, {[]int{1}, "cu132"}} {
		ch, err := serveChoice(lock, inf, nil, c.configured, "")
		if err != nil || ch.Variant != c.want {
			t.Errorf("[devices] cuda %v: %v, %v; want %s", c.configured, ch.Variant, err, c.want)
		}
	}
	if _, err := serveChoice(lock, inf, nil, []int{5}, ""); err == nil {
		t.Error("a stale [devices] cuda index picked a runtime")
	}
	t.Setenv("REFLOP_RUNTIME_VARIANT", "cpu")
	if ch, _ := serveChoice(lock, inf, nil, []int{1}, ""); ch.Variant != "cpu" {
		t.Errorf("REFLOP_RUNTIME_VARIANT ignored: %s", ch.Variant)
	}
}
