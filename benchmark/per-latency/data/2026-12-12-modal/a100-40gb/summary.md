# Retained % of native training throughput by round-trip time

Batch 32; SGD with momentum; resident inputs; 5 windows of 20 steps; retained % = native ms/step / reFLOP ms/step.

## capture, loss read every 20 steps

| workload | native ms | 0 ms | 5 ms | 20 ms | 50 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|
| gpt | 5.65 | 84% | 79% | 71% | 60% | 47% |
| unet | 4.40 | 73% | 70% | 63% | 51% | 40% |
| resnet18 | 6.57 | 111% | 104% | 98% | 67% | 61% |
| attn | 3.19 | 168% | 172% | 108% | 77% | 48% |
| cnn | 1.70 | 131% | 107% | 71% | 44% | 27% |
| lstm | 1.66 | 65% | 48% | 39% | 29% | 20% |
| gru | 1.53 | 46% | 48% | 34% | 27% | 19% |
| mlp | 0.90 | 206% | 127% | 60% | 30% | 16% |

Measured round trip (median Ping through client, proxy, reflopd and worker), ms: 0 -> 0.24, 5 -> 6.81, 20 -> 21.33, 50 -> 51.93, 100 -> 102.02
