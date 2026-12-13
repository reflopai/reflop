# LLM fine-tuning: reFLOP against native CUDA (NVIDIA GeForce RTX 5070)

batch 4 x 512 tokens, bf16, AdamW, gradient checkpointing on, LoRA r=16 on all linear layers; loss read every 1 step(s); median of 3 x 10 steps.

## Native CUDA

| model | ms/step | tokens/s | peak reserved MiB | first / last loss |
|---|---:|---:|---:|---|
| qwen2.5-0.5b (full, batch 2) | 129.8 | 7891 | 6634 | 13.605 / 12.021 |
| qwen2.5-0.5b | 273.8 | 7481 | 5570 | 13.582 / 11.949 |
| qwen2.5-1.5b | 675.2 | 3033 | 8076 | 13.506 / 11.959 |

## reFLOP throughput as % of native CUDA

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-0.5b (full, batch 2) | eager | 1 GbE | 29% | 28% | 27% | 26% | 23% | 20% |
| qwen2.5-0.5b (full, batch 2) | eager | 10 GbE | 28% | 28% | 27% | 26% | 23% | 20% |
| qwen2.5-0.5b (full, batch 2) | gcapture | 1 GbE | 70% | 68% | 66% | 63% | 55% | 45% |
| qwen2.5-0.5b (full, batch 2) | gcapture | 10 GbE | 70% | 68% | 66% | 63% | 55% | 45% |
| qwen2.5-0.5b | eager | 1 GbE | 30% | 30% | 29% | 29% | 27% | 25% |
| qwen2.5-0.5b | eager | 10 GbE | 30% | 30% | 29% | 29% | 27% | 25% |
| qwen2.5-0.5b | gcapture | 1 GbE | 76% | 75% | 74% | 72% | 66% | 59% |
| qwen2.5-0.5b | gcapture | 10 GbE | 76% | 75% | 74% | 72% | 66% | 59% |
| qwen2.5-1.5b | eager | 1 GbE | 47% | 46% | 46% | 45% | 43% | 41% |
| qwen2.5-1.5b | eager | 10 GbE | 47% | 46% | 46% | 45% | 44% | 41% |
| qwen2.5-1.5b | gcapture | 1 GbE | 84% | 84% | 83% | 82% | 79% | 75% |
| qwen2.5-1.5b | gcapture | 10 GbE | 84% | 84% | 83% | 82% | 79% | 75% |

## reFLOP ms per step

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-0.5b (full, batch 2) | eager | 1 GbE | 455.0 | 465.5 | 476.3 | 497.1 | 558.9 | 657.7 |
| qwen2.5-0.5b (full, batch 2) | eager | 10 GbE | 456.0 | 465.9 | 476.3 | 497.4 | 558.1 | 659.5 |
| qwen2.5-0.5b (full, batch 2) | gcapture | 1 GbE | 186.1 | 190.9 | 196.4 | 206.9 | 236.5 | 286.5 |
| qwen2.5-0.5b (full, batch 2) | gcapture | 10 GbE | 185.8 | 190.8 | 196.4 | 206.3 | 235.9 | 286.1 |
| qwen2.5-0.5b | eager | 1 GbE | 915.8 | 925.3 | 936.2 | 956.1 | 1016.7 | 1115.0 |
| qwen2.5-0.5b | eager | 10 GbE | 916.4 | 926.0 | 935.2 | 956.7 | 1016.4 | 1115.1 |
| qwen2.5-0.5b | gcapture | 1 GbE | 361.1 | 366.2 | 371.6 | 381.9 | 412.4 | 462.6 |
| qwen2.5-0.5b | gcapture | 10 GbE | 362.1 | 367.1 | 371.9 | 382.1 | 412.6 | 462.5 |
| qwen2.5-1.5b | eager | 1 GbE | 1450.0 | 1462.4 | 1472.9 | 1491.1 | 1552.4 | 1654.6 |
| qwen2.5-1.5b | eager | 10 GbE | 1450.8 | 1457.5 | 1469.1 | 1488.4 | 1547.1 | 1647.7 |
| qwen2.5-1.5b | gcapture | 1 GbE | 802.7 | 807.5 | 812.9 | 823.0 | 853.7 | 903.7 |
| qwen2.5-1.5b | gcapture | 10 GbE | 802.3 | 807.5 | 812.6 | 822.3 | 852.7 | 903.1 |

## Uploading the weights (s)

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-0.5b | | 1 GbE | 7.9 | 7.9 | 7.9 | 7.9 | 8.0 | 8.0 |
| qwen2.5-0.5b | | 10 GbE | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 1.0 |
| qwen2.5-1.5b | | 1 GbE | 25.3 | 25.3 | 25.3 | 25.3 | 25.4 | 25.4 |
| qwen2.5-1.5b | | 10 GbE | 2.5 | 2.5 | 2.6 | 2.6 | 2.6 | 2.6 |

## Per run

| model | mode | round trips per step | where | VRAM peak MiB | replays |
|---|---|---:|---|---:|---:|
| qwen2.5-0.5b (full, batch 2) | native |  |  | 6958 |  |
| qwen2.5-0.5b (full, batch 2) | eager | 2.0 | 5 aten._local_scalar_dense.default; 5 aten._local_scalar_dense.default | 6888 |  |
| qwen2.5-0.5b (full, batch 2) | gcapture | 2.0 | 5 reflop/tensor.py:__torch_function__; 5 aten._local_scalar_dense.default | 7900 | 398 |
| qwen2.5-0.5b | native |  |  | 5896 |  |
| qwen2.5-0.5b | eager | 2.0 | 5 aten._local_scalar_dense.default; 5 aten._local_scalar_dense.default | 6326 |  |
| qwen2.5-0.5b | gcapture | 2.0 | 5 aten._local_scalar_dense.default; 5 reflop/tensor.py:__torch_function__ | 7548 | 398 |
| qwen2.5-1.5b | native |  |  | 8402 |  |
| qwen2.5-1.5b | eager | 2.0 | 5 aten._local_scalar_dense.default; 5 aten._local_scalar_dense.default | 9298 |  |
| qwen2.5-1.5b | gcapture | 2.0 | 5 aten._local_scalar_dense.default; 5 reflop/tensor.py:__torch_function__ | 9374 | 398 |

% native = native ms/step / reFLOP ms/step. Links are delay_proxy.py on loopback: a round trip added in both directions, each direction capped at 1 or 10 Gbit/s, a window sized to the link.
