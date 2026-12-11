# Retained % of native training throughput by round-trip time

Batch 32; SGD with momentum; resident inputs; 5 windows of 20 steps; retained % = native ms/step / reFLOP ms/step.

## capture, loss read every 20 steps

| workload | native ms | 0 ms | 5 ms | 20 ms | 50 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|
| gpt | 19.31 | 85% | 99% | 82% | 77% | 80% |
| unet | 17.50 | 98% | 96% | 92% | 86% | 76% |
| resnet18 | 11.99 | 98% | 96% | 91% | 82% | 70% |
| attn | 3.20 | 81% | 75% | 58% | 49% | 33% |
| cnn | 1.69 | 69% | 63% | 48% | 34% | 23% |
| lstm | 1.84 | 52% | 45% | 39% | 26% | 20% |
| gru | 1.54 | 32% | 40% | 27% | 23% | 15% |
| mlp | 0.89 | 147% | 96% | 53% | 28% | 16% |

Measured round trip (median Ping through client, proxy, reflopd and worker), ms: 0 -> 0.31, 5 -> 7.06, 20 -> 21.80, 50 -> 52.24, 100 -> 102.13
