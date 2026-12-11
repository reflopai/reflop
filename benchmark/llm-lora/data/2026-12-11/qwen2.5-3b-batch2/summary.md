# LLM fine-tuning: reFLOP against native CUDA (NVIDIA GeForce RTX 5070)

batch 2 x 512 tokens, bf16, AdamW, gradient checkpointing on, LoRA r=16 on all linear layers; loss read every 1 step(s); median of 3 x 10 steps.

## Native CUDA

| model | ms/step | tokens/s | peak reserved MiB | first / last loss |
|---|---:|---:|---:|---|
| qwen2.5-3b | 596.6 | 1716 | 9014 | 13.556 / 11.932 |

## reFLOP throughput as % of native CUDA

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-3b | eager | 1 GbE | 43% | 43% | 43% | 42% | 40% | 38% |
| qwen2.5-3b | eager | 10 GbE | 43% | 43% | 43% | 42% | 41% | 38% |
| qwen2.5-3b | gcapture | 1 GbE | 92% | 91% | 90% | 89% | 85% | 79% |
| qwen2.5-3b | gcapture | 10 GbE | 92% | 91% | 91% | 89% | 85% | 80% |

## reFLOP ms per step

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-3b | eager | 1 GbE | 1373.1 | 1381.6 | 1394.2 | 1432.8 | 1473.7 | 1577.6 |
| qwen2.5-3b | eager | 10 GbE | 1375.2 | 1383.8 | 1391.3 | 1415.2 | 1473.2 | 1574.5 |
| qwen2.5-3b | gcapture | 1 GbE | 650.6 | 655.6 | 660.5 | 670.0 | 700.5 | 750.6 |
| qwen2.5-3b | gcapture | 10 GbE | 649.2 | 654.3 | 659.2 | 669.5 | 699.4 | 749.2 |

## Uploading the weights (s)

| model | mode | link | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5-3b | | 1 GbE | 50.4 | 50.4 | 50.4 | 50.4 | 50.5 | 50.5 |
| qwen2.5-3b | | 10 GbE | 5.2 | 5.2 | 5.3 | 5.1 | 5.1 | 5.1 |

## Per run

| model | mode | round trips per step | where | VRAM peak MiB | replays |
|---|---|---:|---|---:|---:|
| qwen2.5-3b | native |  |  | 9340 |  |
| qwen2.5-3b | eager | 2.0 | 5 aten._local_scalar_dense.default; 5 aten._local_scalar_dense.default | 10048 |  |
| qwen2.5-3b | gcapture | 2.0 | 5 aten._local_scalar_dense.default; 5 reflop/tensor.py:__torch_function__ | 10296 | 398 |

% native = native ms/step / reFLOP ms/step. Links are delay_proxy.py on loopback: a round trip added in both directions, each direction capped at 1 or 10 Gbit/s, a window sized to the link.
