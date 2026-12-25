# LLM fine-tuning: reFLOP against native CUDA (NVIDIA GeForce RTX 5070)

batch 2 x 512 tokens, bf16, AdamW, gradient checkpointing on, LoRA r=16 on all linear layers; loss read every 1 step(s); median of 3 x 10 steps.

## Native CUDA

| model | ms/step | tokens/s | peak reserved MiB | first / last loss |
|---|---:|---:|---:|---|
| qwen2.5-0.5b (full, batch 2) | 121.1 | 8457 | 6634 | 13.605 / 12.020 |
| qwen2.5-0.5b | 117.6 | 8711 | 3390 | 13.605 / 11.944 |
| qwen2.5-1.5b | 292.1 | 3506 | 5806 | 13.487 / 11.938 |
| qwen2.5-3b | 534.4 | 1916 | 9014 | 13.556 / 11.933 |

## reFLOP throughput as % of native CUDA

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-0.5b (full, batch 2) | eager | 1 GbE | 34% | 33% | 32% | 30% | 26% | 22% |
| qwen2.5-0.5b (full, batch 2) | eager | 10 GbE | 34% | 33% | 32% | 30% | 26% | 22% |
| qwen2.5-0.5b (full, batch 2) | gcapture | 1 GbE | 86% | 83% | 80% | 75% | 63% | 50% |
| qwen2.5-0.5b (full, batch 2) | gcapture | 10 GbE | 86% | 83% | 80% | 75% | 63% | 50% |
| qwen2.5-0.5b | eager | 1 GbE | 18% | 18% | 18% | 17% | 16% | 14% |
| qwen2.5-0.5b | eager | 10 GbE | 19% | 18% | 18% | 17% | 16% | 14% |
| qwen2.5-0.5b | gcapture | 1 GbE | 93% | 90% | 86% | 80% | 66% | 52% |
| qwen2.5-0.5b | gcapture | 10 GbE | 93% | 90% | 86% | 80% | 66% | 52% |
| qwen2.5-1.5b | eager | 1 GbE | 33% | 32% | 32% | 31% | 29% | 27% |
| qwen2.5-1.5b | eager | 10 GbE | 33% | 32% | 32% | 31% | 29% | 27% |
| qwen2.5-1.5b | gcapture | 1 GbE | 100% | 99% | 97% | 93% | 85% | 74% |
| qwen2.5-1.5b | gcapture | 10 GbE | 100% | 98% | 97% | 93% | 85% | 74% |
| qwen2.5-3b | eager | 1 GbE | 41% | 41% | 40% | 40% | 38% | 35% |
| qwen2.5-3b | eager | 10 GbE | 41% | 40% | 40% | 40% | 38% | 35% |
| qwen2.5-3b | gcapture | 1 GbE | 101% | 100% | 99% | 98% | 92% | 85% |
| qwen2.5-3b | gcapture | 10 GbE | 102% | 101% | 100% | 98% | 93% | 85% |

## reFLOP ms per step

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-0.5b (full, batch 2) | eager | 1 GbE | 359.9 | 369.3 | 380.7 | 403.6 | 463.4 | 563.1 |
| qwen2.5-0.5b (full, batch 2) | eager | 10 GbE | 359.0 | 368.4 | 380.5 | 401.2 | 462.1 | 562.5 |
| qwen2.5-0.5b (full, batch 2) | gcapture | 1 GbE | 140.6 | 145.9 | 151.6 | 161.3 | 191.5 | 241.1 |
| qwen2.5-0.5b (full, batch 2) | gcapture | 10 GbE | 140.6 | 145.3 | 150.9 | 161.1 | 190.9 | 241.0 |
| qwen2.5-0.5b | eager | 1 GbE | 635.8 | 647.2 | 656.8 | 677.9 | 737.6 | 835.5 |
| qwen2.5-0.5b | eager | 10 GbE | 633.3 | 643.1 | 655.0 | 674.6 | 736.1 | 835.5 |
| qwen2.5-0.5b | gcapture | 1 GbE | 126.1 | 130.6 | 136.9 | 147.8 | 178.0 | 227.7 |
| qwen2.5-0.5b | gcapture | 10 GbE | 126.3 | 131.1 | 136.5 | 147.1 | 177.6 | 227.4 |
| qwen2.5-1.5b | eager | 1 GbE | 886.6 | 899.6 | 912.7 | 930.4 | 990.5 | 1090.1 |
| qwen2.5-1.5b | eager | 10 GbE | 889.3 | 901.5 | 911.3 | 932.1 | 991.8 | 1091.7 |
| qwen2.5-1.5b | gcapture | 1 GbE | 292.0 | 295.9 | 301.9 | 313.0 | 343.4 | 393.2 |
| qwen2.5-1.5b | gcapture | 10 GbE | 291.8 | 297.0 | 302.2 | 313.1 | 343.0 | 392.9 |
| qwen2.5-3b | eager | 1 GbE | 1306.0 | 1317.5 | 1328.6 | 1348.6 | 1409.9 | 1507.6 |
| qwen2.5-3b | eager | 10 GbE | 1312.9 | 1322.2 | 1333.4 | 1347.4 | 1409.9 | 1510.0 |
| qwen2.5-3b | gcapture | 1 GbE | 527.0 | 532.0 | 537.3 | 547.7 | 578.2 | 628.2 |
| qwen2.5-3b | gcapture | 10 GbE | 526.4 | 531.2 | 536.6 | 547.3 | 577.7 | 627.7 |

## Uploading the weights (s)

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-0.5b | | 1 GbE | 7.9 | 7.9 | 7.9 | 7.9 | 8.0 | 8.0 |
| qwen2.5-0.5b | | 10 GbE | 0.8 | 0.8 | 0.9 | 0.9 | 0.9 | 0.9 |
| qwen2.5-1.5b | | 1 GbE | 25.3 | 25.3 | 25.3 | 25.3 | 25.4 | 25.4 |
| qwen2.5-1.5b | | 10 GbE | 2.5 | 2.6 | 2.5 | 2.6 | 2.6 | 2.6 |
| qwen2.5-3b | | 1 GbE | 50.4 | 50.4 | 50.4 | 50.4 | 50.5 | 50.5 |
| qwen2.5-3b | | 10 GbE | 5.0 | 5.0 | 5.2 | 5.1 | 5.1 | 5.1 |

## Per run

| model | mode | round trips per step | where | VRAM peak MiB | replays |
|---|---|---:|---|---:|---:|
| qwen2.5-0.5b (full, batch 2) | native |  |  | 6958 |  |
| qwen2.5-0.5b (full, batch 2) | eager | 2.0 | 5 aten._local_scalar_dense.default; 5 aten._local_scalar_dense.default | 6870 |  |
| qwen2.5-0.5b (full, batch 2) | gcapture | 2.0 | 5 reflop/tensor.py:__torch_function__; 5 aten._local_scalar_dense.default | 7192 | 398 |
| qwen2.5-0.5b | native |  |  | 3716 |  |
| qwen2.5-0.5b | eager | 2.0 | 5 aten._local_scalar_dense.default; 5 aten._local_scalar_dense.default | 3588 |  |
| qwen2.5-0.5b | gcapture | 2.0 | 5 reflop/tensor.py:__torch_function__; 5 aten._local_scalar_dense.default | 4138 | 398 |
| qwen2.5-1.5b | native |  |  | 6132 |  |
| qwen2.5-1.5b | eager | 2.0 | 5 aten._local_scalar_dense.default; 5 aten._local_scalar_dense.default | 6036 |  |
| qwen2.5-1.5b | gcapture | 2.0 | 5 reflop/tensor.py:__torch_function__; 5 aten._local_scalar_dense.default | 6110 | 398 |
| qwen2.5-3b | native |  |  | 9340 |  |
| qwen2.5-3b | eager | 2.0 | 5 aten._local_scalar_dense.default; 5 aten._local_scalar_dense.default | 9200 |  |
| qwen2.5-3b | gcapture | 2.0 | 5 aten._local_scalar_dense.default; 5 reflop/tensor.py:__torch_function__ | 9316 | 398 |

% native = native ms/step / reFLOP ms/step. Links are delay_proxy.py on loopback: a round trip added in both directions, each direction capped at 1 or 10 Gbit/s, a window sized to the link.
