// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"fmt"
	"strconv"
	"strings"
	"sync"

	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/gpu"
)

// An identity paired with a GPU is stored as alice@<gpu-uuid>: the UUID
// binds the pairing to that card even if GPUs are reordered (ADR-047).
// reflopd shows it as alice@gpu0, with the card's physical index now, and
// takes that form wherever it takes a name (ADR-101).

// gpuIndex caches, for one command, the map from stable GPU UUIDs to
// physical indexes; Main clears it.
var gpuIndex struct {
	sync.Mutex
	m map[string]int
}

// gpuIndexOf maps stable GPU UUIDs to physical indexes, asking the daemon
// (or nvidia-smi when it is stopped) once per command.
func gpuIndexOf() map[string]int {
	gpuIndex.Lock()
	defer gpuIndex.Unlock()
	if gpuIndex.m == nil {
		gpuIndex.m = gpuIndexSource()
	}
	return gpuIndex.m
}

func resetGPUIndex() {
	gpuIndex.Lock()
	gpuIndex.m = nil
	gpuIndex.Unlock()
}

// gpuIndexSource finds the map; tests replace it.
var gpuIndexSource = detectGPUIndex

func detectGPUIndex() map[string]int {
	m := map[string]int{}
	gpus, err := ownerGPUs()
	if err != nil {
		for _, g := range gpu.Detect().GPUs {
			if u := g.StableUUID(); u != "" {
				m[u] = g.Index
			}
		}
		return m
	}
	for _, g := range gpus {
		if g.UUID != "" {
			m[strings.ToLower(g.UUID)] = g.Index
		}
	}
	return m
}

// shown is how reflopd prints an identity's name: alice@gpu0 for one paired
// with physical GPU 0, the stored name when that GPU is not in this machine
// now, and alice for one paired before 0.2.10.
func shown(name string) string { return auth.ShortName(name, gpuIndexOf()) }

// gpuLabel is an identity's GPU as `reflopd users` prints it: gpu0, or the
// UUID of a GPU that is not in this machine now.
func gpuLabel(uuid string) string {
	if uuid == "" {
		return ""
	}
	if i, ok := gpuIndexOf()[uuid]; ok {
		return fmt.Sprintf("gpu%d", i)
	}
	return uuid
}

// gpuSelector reads a --gpu value: a physical index (0, or gpu0 as names
// show it) or a full UUID, which it returns unchanged.
func gpuSelector(selector string) string {
	if rest, ok := strings.CutPrefix(selector, "gpu"); ok && rest != "" && strings.Trim(rest, "0123456789") == "" {
		return rest
	}
	return selector
}

// splitShown turns alice@gpu0 into the Guest's name and the GPU selector 0,
// so commands that take a name and --gpu take the name as shown too. Any
// other name comes back unchanged.
func splitShown(name, selector string) (string, string, error) {
	base, index, ok := auth.ParseShortName(name)
	if !ok {
		return name, selector, nil
	}
	n := strconv.Itoa(index)
	if selector != "" && gpuSelector(selector) != n {
		return "", "", exitWith(ExitUsage, fmt.Errorf("%s is the identity on GPU %d, but --gpu says %s", name, index, selector))
	}
	return base, n, nil
}

// matchesName says whether the identity stored as full answers to name: its
// Guest's name (every GPU, ADR-062), its name as shown, or its stored name.
func matchesName(full, name string) bool {
	return name != "" && (full == name || auth.OfGuest(full, name) || shown(full) == name)
}

// clean is text for the Owner's terminal from records and replies that
// Guest requests can shape (audit fields, worker error messages, status):
// it drops C0 and C1 control characters, DEL and the Unicode bidirectional
// controls, and turns tabs and line breaks into spaces, so the text can
// neither move the cursor or set the terminal title (ESC sequences need ESC)
// nor pass for other lines or reorder what is shown.
func clean(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for _, r := range s {
		switch {
		case r == '\t' || r == '\n' || r == '\r':
			b.WriteByte(' ')
		case r < 0x20 || r == 0x7f || (r >= 0x80 && r <= 0x9f):
		case r == 0x061c || r == 0x200e || r == 0x200f || (r >= 0x202a && r <= 0x202e) || (r >= 0x2066 && r <= 0x2069):
		default:
			b.WriteRune(r)
		}
	}
	return b.String()
}

// cleanAll is clean for each string.
func cleanAll(ss []string) []string {
	out := make([]string, len(ss))
	for i, s := range ss {
		out[i] = clean(s)
	}
	return out
}
