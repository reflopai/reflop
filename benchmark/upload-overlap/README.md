# Upload overlap

Does a batch uploaded every step overlap the server's work, or do the two add up? (GH#108)

Everything runs on one machine: a throwaway `reflopd` built from this checkout, and a proxy in front of it
(`../per-latency/delay_proxy.py --mbit`) that adds a round trip and caps the bandwidth each way. The proxy holds at
most 4 MiB of unsent bytes per direction and then stops reading, so the Guest feels backpressure as it would from
a TCP window.

## Running it

```sh
make build && ./benchmark/setup.sh
benchmark/.venv/bin/python benchmark/upload-overlap/run.py --mbit 100 --rtt-ms 5 --sizes 256:3,1024:12,8192:100
benchmark/.venv/bin/python benchmark/upload-overlap/run.py --direct --sizes 65536:0 --cases upload_only  # loopback
```

`--sizes` lists `batch KiB:matmuls`. The matmuls (4096 × 4096, float32, resident on the server) are the step's
work. Pick them so the step without uploads takes about as long as the upload alone, which is where overlap
matters most. It refuses to start while another process uses the GPU (`--force` overrides). Output goes to
`results/<time>/` (gitignored): `summary.md`, `raw.jsonl`, `run.json` and `logs.txt`.

## Cases

`guest.py` times a captured step that takes a `(rows, 1024)` float32 input, in a fresh session per case:

| Case | Loop |
|---|---|
| `compute_only` | the input is uploaded once and reused: the step without uploads |
| `upload_only` | a new input every step, and a step that only sums it: the upload alone |
| `both` | a new input every step, and the full step; reads the loss every 20 steps |
| `both_read1` | the same, reading the loss after every step, then uploading the next input |
| `both_read1_ahead` | the same reads, but the next input is uploaded before the read |

Overlap is (compute only + upload only − both) / min(compute only, upload only): 100% when `both` takes the
longer of the two, 0% when it takes their sum.

## Results

2026-12-09, RTX 5070, reFLOP at `5e48fff` (0.7.2 and later), 100 Mbit/s, 5 ms round trip, 20 steps:

| batch KiB | compute only | upload only | both | overlap | read every step | next upload before the read |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 20.4 | 21.7 | 22.7 | 95% | 48.4 | 27.5 |
| 1024 | 78.2 | 84.9 | 88.8 | 95% | 173.4 | 92.3 |
| 8192 | 656.0 | 674.1 | 706.7 | 95% | 1353.5 | 692.8 |

ms per step. Uploads already overlap the server's work, also when a batch (8 MiB) is larger than what the link
buffers, so reFLOP needs no prefetch of its own. Reading a value every step serializes the two (upload + compute +
a round trip). Uploading the next batch before the read brings the step back to about the longer of the two. The
Guest guide says so under "Uploading a batch every step".
