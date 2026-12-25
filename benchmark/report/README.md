# reFLOP benchmark reports

Each report compares one run of the [live suite](../README.md) with an earlier one, except the one-machine runs,
which stand alone. `data/` holds the runs' JSON with private details removed (`python -m live.sanitize`), so
`python -m live.report` regenerates every table; section 2 of each report is the hand-written analysis.

| Report | reFLOP | Compared with | Setup |
|---|---|---|---|
| [2026-12-25-0.9.8-local](2026-12-25-0.9.8-local/README.md) | 0.9.8; **one-machine run** | none | Guest and Owner on one machine (RTX 5070, Linux): a throwaway reflopd over loopback, 0.17 ms round trip to the GPU. A check of 0.9.8's behavior, not comparable with the LAN runs |
| [2026-12-18-0.9.0-local](2026-12-18-0.9.0-local/README.md) | 0.9.0; **one-machine run** | none | Guest and Owner on one machine (RTX 5070, Linux): a throwaway reflopd over loopback, 0.33 ms round trip to the GPU. A check of 0.9.0's behavior, not comparable with the LAN runs |
| [2026-12-13-0.8.2-local](2026-12-13-0.8.2-local/README.md) | 0.8.2; **one-machine run** | none | Guest and Owner on one machine (RTX 5070, Linux): a throwaway reflopd over loopback, 0.17 ms round trip to the GPU. A check of 0.8.2's behavior, not comparable with the LAN runs |
| [2026-12-11-0.8.0-local](2026-12-11-0.8.0-local/README.md) | 0.8.0; **one-machine run** | none | Guest and Owner on one machine (RTX 5070, Linux): a throwaway reflopd over loopback, 0.19 ms round trip to the GPU. A check of 0.8.0's behavior, not comparable with the LAN runs |
| [2026-12-06-0.7.0-high-latency](2026-12-06-0.7.0-high-latency/README.md) | 0.7.0; **higher-latency run** | 0.6.0 (2026-12-02) | Owner RTX 5070 (Linux); Guest a MacBook (macOS, arm64) over Tailscale TLS, direct path from another network, 15.5 ms round trip (the others: about 4 ms over a LAN) |
| [2026-12-02-0.6.0](2026-12-02-0.6.0/README.md) | 0.6.0 (CUDA graphs, ADR-076; built from `v0.5.1-2-g0db7425`) | 0.4.5 (2026-11-28) | Owner RTX 5070 (Linux); Guest a MacBook (macOS, arm64) over Tailscale TLS, direct LAN path |
| [2026-11-29-fused-attention](2026-11-29-fused-attention/README.md) | `main` after PR #91 (fused attention, GH#74); b01 and b02 only | 0.4.5 (2026-11-28) | Owner RTX 5070 (Linux); Guest a MacBook (macOS, arm64) over Tailscale TLS, direct LAN path |
| [2026-11-28-0.4.5](2026-11-28-0.4.5/README.md) | 0.4.5 | 0.4.4 (2026-11-28) | Owner RTX 5070 (Linux); Guest a MacBook (macOS, arm64) over Tailscale TLS, direct LAN path |
| [2026-11-28-0.4.4](2026-11-28-0.4.4/README.md) | 0.4.4 | 0.4.1 (2026-11-28) | Owner RTX 5070 (Linux); Guest a MacBook (macOS, arm64) over Tailscale TLS, direct LAN path |
| [2026-11-28](2026-11-28/README.md) | 0.4.1 | 0.2.2 (2026-11-21) | Owner RTX 5070 (Linux); Guest a MacBook (macOS, arm64) over Tailscale TLS, direct LAN path |

The README's charts come from the [per-latency study](../per-latency/README.md) and the
[LLM fine-tuning study](../llm-lora/README.md) (0.9.8, 25 December 2026), and its projection is extrapolated from
the latter; the README links here for everything else. The fused-attention report covers b01 and b02 only.

The README never takes its numbers from the one-machine runs either, since there is no network in them.

Higher-latency runs are published on purpose, to show how reFLOP behaves when the round trip is longer. They are
marked as such in the table and at the top of the report, and the README never takes its numbers from them.
2026-12-06-0.7.0-high-latency ran with a 15.5 ms round trip to the GPU, about four times the LAN runs'. Its
comparison with 0.6.0 mixes release changes with the network; its section 2.3 shows how the round trip enters
each number.

[historical/](historical/README.md) keeps the 14 and 15 November 2026 reports of the harness the live suite
replaced. Their scripts are no longer in the tree; they are in git history before the live suite was added.
