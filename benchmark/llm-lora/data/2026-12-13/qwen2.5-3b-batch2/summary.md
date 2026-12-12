# LLM fine-tuning: reFLOP against native CUDA (NVIDIA GeForce RTX 5070)

batch 2 x 512 tokens, bf16, AdamW, gradient checkpointing on, LoRA r=16 on all linear layers; loss read every 1 step(s); median of 3 x 10 steps.

## Native CUDA

| model | ms/step | tokens/s | peak reserved MiB | first / last loss |
|---|---:|---:|---:|---|
| qwen2.5-3b | 575.5 | 1780 | 9014 | 13.556 / 11.933 |

## reFLOP throughput as % of native CUDA

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-3b | eager | 1 GbE | 43% | 42% | 42% | 41% | 40% | 37% |
| qwen2.5-3b | eager | 10 GbE | 43% | 42% | 42% | 41% | 40% | 37% |
| qwen2.5-3b | gcapture | 1 GbE | 87% | 87% | 86% | 85% | 81% | 76% |
| qwen2.5-3b | gcapture | 10 GbE | 88% | 87% | 86% | 85% | 81% | 76% |

## reFLOP ms per step

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-3b | eager | 1 GbE | 1346.2 | 1357.9 | 1366.5 | 1388.7 | 1449.4 | 1548.5 |
| qwen2.5-3b | eager | 10 GbE | 1349.1 | 1360.5 | 1370.0 | 1389.2 | 1450.1 | 1549.0 |
| qwen2.5-3b | gcapture | 1 GbE | 658.4 | 663.3 | 668.6 | 678.0 | 708.6 | 758.3 |
| qwen2.5-3b | gcapture | 10 GbE | 657.6 | 663.5 | 668.5 | 678.6 | 708.6 | 758.7 |

## Uploading the weights (s)

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-3b | | 1 GbE | 50.4 | 50.4 | 50.4 | 50.4 | 50.5 | 50.5 |
| qwen2.5-3b | | 10 GbE | 5.0 | 5.0 | 5.2 | 5.1 | 5.1 | 5.1 |

## Per run

| model | mode | round trips per step | where | VRAM peak MiB | replays |
|---|---|---:|---|---:|---:|
| qwen2.5-3b | native |  |  | 9340 |  |
| qwen2.5-3b | eager | 2.0 | 5 aten._local_scalar_dense.default; 5 aten._local_scalar_dense.default | 10048 |  |
| qwen2.5-3b | gcapture | 2.0 | 5 aten._local_scalar_dense.default; 5 reflop/tensor.py:__torch_function__ | 10294 | 398 |

% native = native ms/step / reFLOP ms/step. Links are delay_proxy.py on loopback: a round trip added in both directions, each direction capped at 1 or 10 Gbit/s, a window sized to the link.
