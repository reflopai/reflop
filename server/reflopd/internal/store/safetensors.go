// SPDX-License-Identifier: Apache-2.0

package store

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
)

// MaxHeader bounds the safetensors JSON header (§10.2).
const MaxHeader = 1 << 20

var stDTypes = map[string]int{
	"BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "I32": 4, "I64": 8, "F16": 2, "BF16": 2, "F32": 4, "F64": 8,
}

// snapshotDTypes are the dtypes a worker writes into snapshots and
// checkpoints (reflop_worker/safetensors.py DTYPES): datasets plus complex
// and fp8.
var snapshotDTypes = map[string]int{
	"BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "I32": 4, "I64": 8, "F16": 2, "BF16": 2, "F32": 4, "F64": 8,
	"C64": 8, "C128": 16, "F8_E4M3": 1, "F8_E5M2": 1,
}

// SnapshotDTypeToPB maps snapshot dtype names to wire dtypes.
var SnapshotDTypeToPB = map[string]pb.DType{
	"BOOL": pb.DType_DTYPE_BOOL, "U8": pb.DType_DTYPE_UINT8, "I8": pb.DType_DTYPE_INT8, "I16": pb.DType_DTYPE_INT16,
	"I32": pb.DType_DTYPE_INT32, "I64": pb.DType_DTYPE_INT64, "F16": pb.DType_DTYPE_FLOAT16,
	"BF16": pb.DType_DTYPE_BFLOAT16, "F32": pb.DType_DTYPE_FLOAT32, "F64": pb.DType_DTYPE_FLOAT64,
	"C64": pb.DType_DTYPE_COMPLEX64, "C128": pb.DType_DTYPE_COMPLEX128, "F8_E4M3": pb.DType_DTYPE_FLOAT8_E4M3FN,
	"F8_E5M2": pb.DType_DTYPE_FLOAT8_E5M2,
}

// STTensor is one parsed tensor entry.
type STTensor struct {
	DType string
	Shape []int64
	Begin int64
	End   int64
}

// ParseSafetensors validates a safetensors file strictly: header length
// and JSON shape, dtype whitelist, in-bounds offsets with no overlaps or gaps
// consistent with dtype × shape, and no trailing bytes.
func ParseSafetensors(r io.ReaderAt, size int64, maxNumel uint64) (map[string]STTensor, error) {
	return parseST(r, size, maxNumel, stDTypes)
}

// ParseSnapshot is ParseSafetensors for snapshot and checkpoint files,
// which may also hold complex and fp8 tensors.
func ParseSnapshot(r io.ReaderAt, size int64, maxNumel uint64) (map[string]STTensor, error) {
	return parseST(r, size, maxNumel, snapshotDTypes)
}

func parseST(r io.ReaderAt, size int64, maxNumel uint64, dtypes map[string]int) (map[string]STTensor, error) {
	if size < 8 {
		return nil, errors.New("safetensors: file too short")
	}
	var hl [8]byte
	if _, err := r.ReadAt(hl[:], 0); err != nil {
		return nil, err
	}
	n := binary.LittleEndian.Uint64(hl[:])
	if n == 0 || n > MaxHeader || int64(n)+8 > size {
		return nil, errors.New("safetensors: bad header length")
	}
	hdr := make([]byte, n)
	if _, err := r.ReadAt(hdr, 8); err != nil {
		return nil, err
	}
	// The worker's parser decodes UTF-8 strictly and refuses a name with a
	// lone surrogate; Go would replace both with U+FFFD (ADR-188).
	if !utf8.Valid(hdr) {
		return nil, errors.New("safetensors: header is not valid UTF-8")
	}
	dec := json.NewDecoder(bytes.NewReader(hdr))
	dec.UseNumber()
	tok, err := dec.Token()
	if err != nil || tok != json.Delim('{') {
		return nil, errors.New("safetensors: header must be a JSON object")
	}
	out := map[string]STTensor{}
	seen := map[string]bool{}
	var metaSpan [2]int64 // __metadata__'s value, which may hold lone surrogates
	dataLen := size - 8 - int64(n)
	for dec.More() {
		kt, err := dec.Token()
		if err != nil {
			return nil, fmt.Errorf("safetensors: %w", err)
		}
		key, ok := kt.(string)
		if !ok {
			return nil, errors.New("safetensors: bad key")
		}
		if seen[key] {
			return nil, fmt.Errorf("safetensors: duplicate key %q", key)
		}
		seen[key] = true
		if key == "__metadata__" {
			// Ignored, but only in its standard form: strings to strings.
			start := dec.InputOffset()
			var raw json.RawMessage
			if err := dec.Decode(&raw); err != nil {
				return nil, err
			}
			metaSpan = [2]int64{start, dec.InputOffset()}
			m, err := objectNoDup(raw)
			if err != nil {
				return nil, fmt.Errorf("safetensors: __metadata__: %w", err)
			}
			for _, v := range m {
				var str string
				if len(v) == 0 || v[0] != '"' || json.Unmarshal(v, &str) != nil {
					return nil, errors.New("safetensors: __metadata__ must map strings to strings")
				}
			}
			continue
		}
		if len(key) > maxKey {
			return nil, fmt.Errorf("safetensors: tensor name of %d bytes; at most %d", len(key), maxKey)
		}
		var rawEntry json.RawMessage
		if err := dec.Decode(&rawEntry); err != nil {
			return nil, fmt.Errorf("safetensors: tensor %q: %w", key, err)
		}
		raw, err := objectNoDup(rawEntry)
		if err != nil {
			return nil, fmt.Errorf("safetensors: tensor %q: %w", key, err)
		}
		if len(raw) != 3 || raw["dtype"] == nil || raw["shape"] == nil || raw["data_offsets"] == nil {
			return nil, fmt.Errorf("safetensors: tensor %q: unexpected fields", key)
		}
		var t STTensor
		var offs []int64
		var serr, oerr error
		t.Shape, serr = intList(raw["shape"])
		offs, oerr = intList(raw["data_offsets"])
		if json.Unmarshal(raw["dtype"], &t.DType) != nil || serr != nil || oerr != nil || len(offs) != 2 {
			return nil, fmt.Errorf("safetensors: tensor %q: malformed entry", key)
		}
		item, ok := dtypes[t.DType]
		if !ok {
			return nil, fmt.Errorf("safetensors: tensor %q: dtype %q not allowed", key, t.DType)
		}
		if len(t.Shape) > 16 {
			return nil, fmt.Errorf("safetensors: tensor %q: too many dims", key)
		}
		// The product of the non-zero dims is bounded too, as the worker
		// bounds it: a zero dim beside huge ones still keeps them in int64.
		numel, nonzero := uint64(1), uint64(1)
		for _, d := range t.Shape {
			if d < 0 {
				return nil, fmt.Errorf("safetensors: tensor %q: negative dim", key)
			}
			if d != 0 {
				if nonzero > maxNumel/uint64(d) {
					return nil, fmt.Errorf("safetensors: tensor %q: too many elements", key)
				}
				nonzero *= uint64(d)
			}
			numel *= uint64(d)
		}
		if numel > maxNumel {
			return nil, fmt.Errorf("safetensors: tensor %q: too many elements", key)
		}
		t.Begin, t.End = offs[0], offs[1]
		if t.Begin < 0 || t.Begin > t.End || t.End > dataLen || uint64(t.End-t.Begin) != numel*uint64(item) {
			return nil, fmt.Errorf("safetensors: tensor %q: data_offsets out of bounds or inconsistent with shape", key)
		}
		out[key] = t
	}
	if _, err := dec.Token(); err != nil {
		return nil, errors.New("safetensors: malformed header")
	}
	// The worker refuses a lone surrogate in a tensor name (it encodes
	// names), not in __metadata__, which it only type-checks.
	scan := hdr
	if metaSpan[1] > metaSpan[0] {
		scan = append([]byte(nil), hdr...)
		for i := metaSpan[0]; i < metaSpan[1]; i++ {
			scan[i] = ' '
		}
	}
	if loneSurrogate(scan) {
		return nil, errors.New("safetensors: header has an unpaired surrogate escape")
	}
	// JSON whitespace may follow the object, as the worker's parser allows.
	rest := bytes.TrimRight(hdr[dec.InputOffset():], " \t\n\r")
	if len(rest) != 0 {
		return nil, errors.New("safetensors: trailing bytes in header")
	}
	type span struct{ b, e int64 }
	var spans []span
	for _, t := range out {
		spans = append(spans, span{t.Begin, t.End})
	}
	// By start, then end: an empty tensor at the same offset as another
	// sorts first, whatever order the header listed them in.
	sort.Slice(spans, func(i, j int) bool {
		if spans[i].b != spans[j].b {
			return spans[i].b < spans[j].b
		}
		return spans[i].e < spans[j].e
	})
	var end int64
	for _, s := range spans {
		if s.b < end {
			return nil, errors.New("safetensors: overlapping tensors")
		}
		if s.b > end {
			return nil, errors.New("safetensors: unreferenced bytes between tensors")
		}
		end = s.e
	}
	if end != dataLen {
		return nil, errors.New("safetensors: trailing or unreferenced bytes after the tensor data")
	}
	return out, nil
}

// maxKey bounds a tensor name (the worker's MAX_KEY).
const maxKey = 256

// objectNoDup decodes a JSON object, refusing a key given twice (Go's
// decoder keeps the last; the worker refuses it).
func objectNoDup(raw json.RawMessage) (map[string]json.RawMessage, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	if tok, err := dec.Token(); err != nil || tok != json.Delim('{') {
		return nil, errors.New("not an object")
	}
	out := map[string]json.RawMessage{}
	for dec.More() {
		kt, err := dec.Token()
		if err != nil {
			return nil, err
		}
		k, _ := kt.(string)
		if _, dup := out[k]; dup {
			return nil, fmt.Errorf("duplicate key %q", k)
		}
		var v json.RawMessage
		if err := dec.Decode(&v); err != nil {
			return nil, err
		}
		out[k] = v
	}
	if _, err := dec.Token(); err != nil {
		return nil, err
	}
	return out, nil
}

// intList decodes a JSON array of integers: no null (Go would read 0), no
// fraction, no exponent, no bool.
func intList(raw json.RawMessage) ([]int64, error) {
	var items []json.RawMessage
	if err := json.Unmarshal(raw, &items); err != nil || items == nil {
		return nil, errors.New("not a list")
	}
	out := make([]int64, len(items))
	for i, it := range items {
		s := string(bytes.TrimSpace(it))
		if s == "" || strings.ContainsAny(s, ".eE") || (s[0] != '-' && (s[0] < '0' || s[0] > '9')) {
			return nil, fmt.Errorf("element %d is not an integer", i)
		}
		v, err := strconv.ParseInt(s, 10, 64)
		if err != nil {
			return nil, err
		}
		out[i] = v
	}
	return out, nil
}

// loneSurrogate reports whether a JSON text has a \u escape of a UTF-16
// surrogate that is not half of a pair.
func loneSurrogate(b []byte) bool {
	hex4 := func(i int) (int, bool) {
		if i+4 > len(b) {
			return 0, false
		}
		v, err := strconv.ParseUint(string(b[i:i+4]), 16, 16)
		return int(v), err == nil
	}
	for i := 0; i < len(b); i++ {
		if b[i] != '\\' {
			continue
		}
		i++ // the escaped character
		if i >= len(b) || b[i] != 'u' {
			continue
		}
		v, ok := hex4(i + 1)
		if !ok {
			return false // the decoder refuses it
		}
		i += 4
		switch {
		case v >= 0xDC00 && v <= 0xDFFF:
			return true // a low half alone
		case v >= 0xD800 && v <= 0xDBFF:
			if i+2 >= len(b) || b[i+1] != '\\' || b[i+2] != 'u' {
				return true
			}
			lo, ok := hex4(i + 3)
			if !ok || lo < 0xDC00 || lo > 0xDFFF {
				return true
			}
			i += 6
		}
	}
	return false
}
