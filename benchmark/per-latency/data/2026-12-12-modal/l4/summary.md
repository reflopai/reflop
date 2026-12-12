# Retained % of native training throughput by round-trip time

Batch 32; SGD with momentum; resident inputs; 5 windows of 20 steps; retained % = native ms/step / reFLOP ms/step.

## capture, loss read every 20 steps

| workload | native ms | 0 ms | 5 ms | 20 ms | 50 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|
| gpt | 9.81 | 97% | 94% | 88% | 74% | 66% |
| unet | 6.92 | 86% | 82% | 77% | 67% | 53% |
| resnet18 | 9.19 | 71% | 97% | 65% | 58% | 51% |
| attn | 4.43 | 281% | 234% | 168% | 106% | 66% |
| cnn | 2.32 | 139% | 117% | 85% | 55% | 34% |
| lstm | 2.27 | 125% | 105% | 79% | 52% | 33% |
| gru | 2.10 | 80% | 72% | 58% | 41% | 27% |
| mlp | 1.24 | 218% | 135% | 72% | 39% | 22% |

Measured round trip (median Ping through client, proxy, reflopd and worker), ms: 0 -> 0.35, 5 -> 6.92, 20 -> 22.06, 50 -> 52.12, 100 -> 102.18
