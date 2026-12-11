# LLM fine-tuning: reFLOP against native CUDA (NVIDIA GeForce RTX 5070)

batch 4 x 512 tokens, bf16, AdamW, gradient checkpointing on, LoRA r=16 on all linear layers; loss read every 1 step(s); median of 3 x 10 steps.

## Native CUDA

| model | ms/step | tokens/s | peak reserved MiB | first / last loss |
|---|---:|---:|---:|---|
| qwen2.5-0.5b (full, batch 2) | 130.7 | 7836 | 6634 | 13.605 / 12.021 |
| qwen2.5-0.5b | 270.4 | 7575 | 5570 | 13.582 / 11.949 |
| qwen2.5-1.5b | 672.8 | 3044 | 8076 | 13.506 / 11.960 |

## reFLOP throughput as % of native CUDA

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-0.5b (full, batch 2) | eager | 1 GbE | 29% | 29% | 28% | 27% | 24% | 20% |
| qwen2.5-0.5b (full, batch 2) | eager | 10 GbE | 29% | 28% | 28% | 27% | 24% | 20% |
| qwen2.5-0.5b (full, batch 2) | gcapture | 1 GbE | 71% | 69% | 67% | 64% | 56% | 46% |
| qwen2.5-0.5b (full, batch 2) | gcapture | 10 GbE | 71% | 69% | 67% | 64% | 56% | 46% |
| qwen2.5-0.5b | eager | 1 GbE | 30% | 29% | 29% | 28% | 27% | 24% |
| qwen2.5-0.5b | eager | 10 GbE | 30% | 29% | 29% | 29% | 26% | 24% |
| qwen2.5-0.5b | gcapture | 1 GbE | 75% | 74% | 73% | 71% | 66% | 59% |
| qwen2.5-0.5b | gcapture | 10 GbE | 75% | 74% | 73% | 71% | 66% | 59% |
| qwen2.5-1.5b | eager | 1 GbE | 47% | 47% | 46% | 46% | 44% | 41% |
| qwen2.5-1.5b | eager | 10 GbE | 47% | 46% | 46% | 45% | 43% | 41% |
| qwen2.5-1.5b | gcapture | 1 GbE | 84% | 82% | 83% | 82% | 78% | 74% |
| qwen2.5-1.5b | gcapture | 10 GbE | 82% | 82% | 82% | 81% | 78% | 73% |

## reFLOP ms per step

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-0.5b (full, batch 2) | eager | 1 GbE | 444.9 | 454.4 | 470.2 | 488.9 | 549.3 | 650.0 |
| qwen2.5-0.5b (full, batch 2) | eager | 10 GbE | 447.8 | 458.9 | 469.4 | 492.7 | 550.8 | 649.9 |
| qwen2.5-0.5b (full, batch 2) | gcapture | 1 GbE | 183.8 | 189.3 | 194.2 | 203.9 | 234.5 | 284.5 |
| qwen2.5-0.5b (full, batch 2) | gcapture | 10 GbE | 183.6 | 188.5 | 193.6 | 203.8 | 234.4 | 284.0 |
| qwen2.5-0.5b | eager | 1 GbE | 910.1 | 919.8 | 929.0 | 949.4 | 1007.5 | 1110.2 |
| qwen2.5-0.5b | eager | 10 GbE | 909.0 | 917.1 | 928.9 | 947.7 | 1024.3 | 1124.4 |
| qwen2.5-0.5b | gcapture | 1 GbE | 359.7 | 365.1 | 369.8 | 379.9 | 410.4 | 460.6 |
| qwen2.5-0.5b | gcapture | 10 GbE | 359.5 | 364.3 | 369.5 | 380.2 | 410.2 | 460.2 |
| qwen2.5-1.5b | eager | 1 GbE | 1435.6 | 1445.3 | 1454.1 | 1477.9 | 1535.8 | 1634.8 |
| qwen2.5-1.5b | eager | 10 GbE | 1436.2 | 1448.9 | 1460.3 | 1493.1 | 1553.6 | 1655.1 |
| qwen2.5-1.5b | gcapture | 1 GbE | 804.7 | 819.5 | 813.1 | 818.4 | 860.5 | 909.0 |
| qwen2.5-1.5b | gcapture | 10 GbE | 825.3 | 822.6 | 824.9 | 833.4 | 862.6 | 922.1 |

## Uploading the weights (s)

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-0.5b | | 1 GbE | 7.9 | 7.9 | 7.9 | 7.9 | 8.0 | 8.0 |
| qwen2.5-0.5b | | 10 GbE | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 1.0 |
| qwen2.5-1.5b | | 1 GbE | 25.3 | 25.3 | 25.3 | 25.3 | 25.4 | 25.4 |
| qwen2.5-1.5b | | 10 GbE | 2.5 | 2.5 | 2.5 | 2.6 | 2.6 | 2.6 |

## Per run

| model | mode | round trips per step | where | VRAM peak MiB | replays |
|---|---|---:|---|---:|---:|
| qwen2.5-0.5b (full, batch 2) | native |  |  | 6958 |  |
| qwen2.5-0.5b (full, batch 2) | eager | 2.0 | 5 aten._local_scalar_dense.default; 5 aten._local_scalar_dense.default | 6888 |  |
| qwen2.5-0.5b (full, batch 2) | gcapture | 2.0 | 5 reflop/tensor.py:__torch_function__; 5 aten._local_scalar_dense.default | 7900 | 398 |
| qwen2.5-0.5b | native |  |  | 5896 |  |
| qwen2.5-0.5b | eager | 2.0 | 5 aten._local_scalar_dense.default; 5 aten._local_scalar_dense.default | 6326 |  |
| qwen2.5-0.5b | gcapture | 2.0 | 5 aten._local_scalar_dense.default; 5 reflop/tensor.py:__torch_function__ | 7550 | 398 |
| qwen2.5-1.5b | native |  |  | 8402 |  |
| qwen2.5-1.5b | eager | 2.0 | 5 aten._local_scalar_dense.default; 5 aten._local_scalar_dense.default | 9298 |  |
| qwen2.5-1.5b | gcapture | 2.0 | 5 aten._local_scalar_dense.default; 5 reflop/tensor.py:__torch_function__ | 9376 | 398 |

% native = native ms/step / reFLOP ms/step. Links are delay_proxy.py on loopback: a round trip added in both directions, each direction capped at 1 or 10 Gbit/s, a window sized to the link.
