# LLM fine-tuning: reFLOP against native CUDA (NVIDIA GeForce RTX 5070)

batch 2 x 512 tokens, bf16, AdamW, gradient checkpointing on, LoRA r=16 on all linear layers; loss read every 1 step(s); median of 3 x 10 steps.

## Native CUDA

| model | ms/step | tokens/s | peak reserved MiB | first / last loss |
|---|---:|---:|---:|---|
| qwen2.5-0.5b (full, batch 2) | 123.9 | 8265 | 6634 | 13.605 / 12.021 |
| qwen2.5-0.5b | 120.3 | 8512 | 3390 | 13.605 / 11.943 |
| qwen2.5-1.5b | 298.3 | 3433 | 5806 | 13.487 / 11.938 |
| qwen2.5-3b | 545.2 | 1878 | 9014 | 13.556 / 11.933 |

## reFLOP throughput as % of native CUDA

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-0.5b (full, batch 2) | eager | 1 GbE | 33% | 32% | 31% | 29% | 26% | 21% |
| qwen2.5-0.5b (full, batch 2) | eager | 10 GbE | 33% | 32% | 31% | 30% | 26% | 21% |
| qwen2.5-0.5b (full, batch 2) | gcapture | 1 GbE | 86% | 83% | 80% | 76% | 64% | 51% |
| qwen2.5-0.5b (full, batch 2) | gcapture | 10 GbE | 86% | 83% | 81% | 76% | 64% | 51% |
| qwen2.5-0.5b | eager | 1 GbE | 18% | 18% | 17% | 17% | 16% | 14% |
| qwen2.5-0.5b | eager | 10 GbE | 18% | 18% | 17% | 17% | 16% | 14% |
| qwen2.5-0.5b | gcapture | 1 GbE | 92% | 89% | 85% | 79% | 66% | 52% |
| qwen2.5-0.5b | gcapture | 10 GbE | 92% | 89% | 86% | 80% | 66% | 52% |
| qwen2.5-1.5b | eager | 1 GbE | 32% | 32% | 31% | 31% | 29% | 26% |
| qwen2.5-1.5b | eager | 10 GbE | 32% | 32% | 31% | 31% | 29% | 26% |
| qwen2.5-1.5b | gcapture | 1 GbE | 99% | 98% | 96% | 93% | 85% | 74% |
| qwen2.5-1.5b | gcapture | 10 GbE | 99% | 98% | 96% | 93% | 85% | 75% |
| qwen2.5-3b | eager | 1 GbE | 40% | 40% | 39% | 38% | 37% | 35% |
| qwen2.5-3b | eager | 10 GbE | 40% | 40% | 39% | 38% | 37% | 34% |
| qwen2.5-3b | gcapture | 1 GbE | 101% | 100% | 99% | 97% | 92% | 85% |
| qwen2.5-3b | gcapture | 10 GbE | 101% | 100% | 99% | 97% | 92% | 85% |

## reFLOP ms per step

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-0.5b (full, batch 2) | eager | 1 GbE | 375.3 | 390.7 | 399.6 | 423.2 | 480.6 | 578.8 |
| qwen2.5-0.5b (full, batch 2) | eager | 10 GbE | 377.5 | 387.5 | 393.9 | 417.6 | 476.5 | 578.4 |
| qwen2.5-0.5b (full, batch 2) | gcapture | 1 GbE | 143.9 | 149.2 | 154.1 | 163.7 | 194.2 | 244.3 |
| qwen2.5-0.5b (full, batch 2) | gcapture | 10 GbE | 143.9 | 148.7 | 153.7 | 163.7 | 193.8 | 244.0 |
| qwen2.5-0.5b | eager | 1 GbE | 673.4 | 681.0 | 693.6 | 713.6 | 770.8 | 870.0 |
| qwen2.5-0.5b | eager | 10 GbE | 668.8 | 679.7 | 689.7 | 709.5 | 767.8 | 869.7 |
| qwen2.5-0.5b | gcapture | 1 GbE | 130.7 | 135.9 | 141.3 | 151.4 | 181.7 | 231.9 |
| qwen2.5-0.5b | gcapture | 10 GbE | 130.5 | 135.7 | 140.7 | 150.8 | 181.0 | 231.3 |
| qwen2.5-1.5b | eager | 1 GbE | 923.6 | 943.5 | 956.4 | 974.0 | 1033.9 | 1134.9 |
| qwen2.5-1.5b | eager | 10 GbE | 932.7 | 944.7 | 957.0 | 976.7 | 1042.5 | 1132.7 |
| qwen2.5-1.5b | gcapture | 1 GbE | 300.3 | 305.7 | 310.8 | 320.3 | 351.2 | 401.1 |
| qwen2.5-1.5b | gcapture | 10 GbE | 300.5 | 305.8 | 310.5 | 320.6 | 350.6 | 400.3 |
| qwen2.5-3b | eager | 1 GbE | 1361.8 | 1373.5 | 1400.4 | 1421.2 | 1481.5 | 1559.7 |
| qwen2.5-3b | eager | 10 GbE | 1354.0 | 1363.8 | 1398.5 | 1418.1 | 1479.4 | 1582.6 |
| qwen2.5-3b | gcapture | 1 GbE | 542.1 | 546.1 | 551.8 | 561.3 | 592.0 | 641.3 |
| qwen2.5-3b | gcapture | 10 GbE | 541.0 | 546.2 | 550.3 | 560.7 | 590.6 | 640.3 |

## Uploading the weights (s)

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-0.5b | | 1 GbE | 7.9 | 7.9 | 7.9 | 7.9 | 8.0 | 8.0 |
| qwen2.5-0.5b | | 10 GbE | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.1 |
| qwen2.5-1.5b | | 1 GbE | 25.3 | 25.3 | 25.3 | 25.3 | 25.4 | 25.4 |
| qwen2.5-1.5b | | 10 GbE | 2.6 | 2.6 | 2.7 | 2.6 | 2.7 | 2.7 |
| qwen2.5-3b | | 1 GbE | 50.4 | 50.4 | 50.4 | 50.4 | 50.5 | 50.5 |
| qwen2.5-3b | | 10 GbE | 5.1 | 5.2 | 5.4 | 5.3 | 5.3 | 5.3 |

## Per run

| model | mode | round trips per step | where | VRAM peak MiB | replays |
|---|---|---:|---|---:|---:|
| qwen2.5-0.5b (full, batch 2) | native |  |  | 6958 |  |
| qwen2.5-0.5b (full, batch 2) | eager | 2.0 | 5 aten._local_scalar_dense.default; 5 aten._local_scalar_dense.default | 7168 |  |
| qwen2.5-0.5b (full, batch 2) | gcapture | 2.0 | 5 reflop/tensor.py:__torch_function__; 5 aten._local_scalar_dense.default | 7192 | 398 |
| qwen2.5-0.5b | native |  |  | 3716 |  |
| qwen2.5-0.5b | eager | 2.0 | 5 aten._local_scalar_dense.default; 5 aten._local_scalar_dense.default | 3620 |  |
| qwen2.5-0.5b | gcapture | 2.0 | 5 reflop/tensor.py:__torch_function__; 5 aten._local_scalar_dense.default | 4140 | 398 |
| qwen2.5-1.5b | native |  |  | 6132 |  |
| qwen2.5-1.5b | eager | 2.0 | 5 aten._local_scalar_dense.default; 5 aten._local_scalar_dense.default | 6036 |  |
| qwen2.5-1.5b | gcapture | 2.0 | 5 reflop/tensor.py:__torch_function__; 5 aten._local_scalar_dense.default | 6110 | 398 |
| qwen2.5-3b | native |  |  | 9340 |  |
| qwen2.5-3b | eager | 2.0 | 5 aten._local_scalar_dense.default; 5 aten._local_scalar_dense.default | 9200 |  |
| qwen2.5-3b | gcapture | 2.0 | 5 aten._local_scalar_dense.default; 5 reflop/tensor.py:__torch_function__ | 9316 | 398 |

% native = native ms/step / reFLOP ms/step. Links are delay_proxy.py on loopback: a round trip added in both directions, each direction capped at 1 or 10 Gbit/s, a window sized to the link.
