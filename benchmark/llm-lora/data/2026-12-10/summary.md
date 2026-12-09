# LLM fine-tuning: reFLOP against native CUDA (NVIDIA GeForce RTX 5070)

batch 4 x 512 tokens, bf16, AdamW, gradient checkpointing on, LoRA r=16 on all linear layers; loss read every 1 step(s); median of 3 x 10 steps.

## Native CUDA

| model | ms/step | tokens/s | peak reserved MiB | first / last loss |
|---|---:|---:|---:|---|
| qwen2.5-0.5b (full, batch 2) | 129.6 | 7901 | 6634 | 13.605 / 12.019 |
| qwen2.5-0.5b | 252.7 | 8104 | 5570 | 13.582 / 11.949 |
| qwen2.5-1.5b | 629.0 | 3256 | 8076 | 13.506 / 11.960 |

## reFLOP throughput as % of native CUDA

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-0.5b (full, batch 2) | eager | 1 GbE | — | — | — | — | — | — |
| qwen2.5-0.5b (full, batch 2) | eager | 10 GbE | — | — | — | — | — | — |
| qwen2.5-0.5b (full, batch 2) | capture | 1 GbE | 76% | — | — | — | — | — |
| qwen2.5-0.5b (full, batch 2) | capture | 10 GbE | — | — | — | — | — | — |
| qwen2.5-0.5b | eager | 1 GbE | 28% | 28% | 28% | 28% | 27% | 25% |
| qwen2.5-0.5b | eager | 10 GbE | 28% | 28% | 26% | 26% | 25% | 24% |
| qwen2.5-0.5b | capture | 1 GbE | 68% | 67% | 70% | 68% | 63% | 56% |
| qwen2.5-0.5b | capture | 10 GbE | 73% | 72% | 70% | 69% | 63% | 56% |
| qwen2.5-1.5b | eager | 1 GbE | 45% | 44% | 43% | 42% | 42% | 40% |
| qwen2.5-1.5b | eager | 10 GbE | 45% | 45% | 45% | 44% | 42% | 40% |
| qwen2.5-1.5b | capture | 1 GbE | 83% | 82% | 82% | 79% | 78% | 73% |
| qwen2.5-1.5b | capture | 10 GbE | 82% | 81% | 81% | 80% | 77% | 73% |

## reFLOP ms per step

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-0.5b (full, batch 2) | eager | 1 GbE | — | — | — | — | — | — |
| qwen2.5-0.5b (full, batch 2) | eager | 10 GbE | — | — | — | — | — | — |
| qwen2.5-0.5b (full, batch 2) | capture | 1 GbE | 171.2 | — | — | — | — | — |
| qwen2.5-0.5b (full, batch 2) | capture | 10 GbE | — | — | — | — | — | — |
| qwen2.5-0.5b | eager | 1 GbE | 891.9 | 899.4 | 903.7 | 911.1 | 944.0 | 997.8 |
| qwen2.5-0.5b | eager | 10 GbE | 902.7 | 904.5 | 965.4 | 969.0 | 1002.6 | 1031.7 |
| qwen2.5-0.5b | capture | 1 GbE | 371.5 | 375.4 | 358.9 | 369.0 | 399.0 | 449.3 |
| qwen2.5-0.5b | capture | 10 GbE | 348.4 | 353.2 | 358.5 | 368.2 | 398.9 | 449.9 |
| qwen2.5-1.5b | eager | 1 GbE | 1401.3 | 1417.1 | 1469.0 | 1492.3 | 1510.3 | 1560.0 |
| qwen2.5-1.5b | eager | 10 GbE | 1401.5 | 1407.6 | 1412.7 | 1424.6 | 1515.3 | 1561.7 |
| qwen2.5-1.5b | capture | 1 GbE | 760.3 | 765.1 | 770.1 | 791.4 | 811.5 | 862.8 |
| qwen2.5-1.5b | capture | 10 GbE | 767.6 | 775.0 | 774.5 | 788.8 | 819.7 | 867.3 |

## Uploading the weights (s)

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-0.5b | | 1 GbE | 8.0 | 8.0 | 8.0 | 8.0 | 8.0 | 8.1 |
| qwen2.5-0.5b | | 10 GbE | 1.8 | 1.8 | 1.8 | 1.8 | 1.8 | 1.9 |
| qwen2.5-1.5b | | 1 GbE | 25.4 | 25.4 | 25.4 | 25.4 | 25.5 | 25.5 |
| qwen2.5-1.5b | | 10 GbE | 4.4 | 4.4 | 4.6 | 4.5 | 4.6 | 4.5 |

## Per run

| model | mode | round trips per step | where | VRAM peak MiB | replays |
|---|---|---:|---|---:|---:|
| qwen2.5-0.5b (full, batch 2) | native |  |  | 6958 |  |
| qwen2.5-0.5b (full, batch 2) | eager | 1.0 | 5 aten._local_scalar_dense.default | 10942 |  |
| qwen2.5-0.5b (full, batch 2) | capture | 1.0 | 5 aten._local_scalar_dense.default | 11064 | 35 |
| qwen2.5-0.5b | native |  |  | 5896 |  |
| qwen2.5-0.5b | eager | 1.0 | 5 aten._local_scalar_dense.default | 6552 |  |
| qwen2.5-0.5b | capture | 1.0 | 5 aten._local_scalar_dense.default | 6552 | 398 |
| qwen2.5-1.5b | native |  |  | 8402 |  |
| qwen2.5-1.5b | eager | 1.0 | 5 aten._local_scalar_dense.default | 9692 |  |
| qwen2.5-1.5b | capture | 1.0 | 5 aten._local_scalar_dense.default | 9684 | 398 |

## Errors

- qwen2.5-0.5b (full, batch 2) eager: OutOfMemoryError: [OUT_OF_MEMORY/E3_EXECUTE]: out of device memory: Tried to allocate 594.00 MiB; the device is shared with other sessions
- qwen2.5-0.5b (full, batch 2) capture: OutOfMemoryError: [OUT_OF_MEMORY/E3_EXECUTE]: running a graph failed: out of device memory: Tried to allocate 594.00 MiB; the device is shared with other sessions

% native = native ms/step / reFLOP ms/step. Links are delay_proxy.py on loopback: a round trip added in both directions, each direction capped at 1 or 10 Gbit/s, a window sized to the link.
