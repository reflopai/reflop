# Retained % of native training throughput by round-trip time

Batch 32; SGD with momentum; resident inputs; 5 windows of 20 steps; retained % = native ms/step / reFLOP ms/step.

## capture, loss read every 20 steps

| workload | native ms | 0 ms | 5 ms | 20 ms | 50 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|
| gpt | 3.85 | 124% | 112% | 93% | 68% | 47% |
| unet | 3.29 | 74% | 68% | 59% | 47% | 34% |
| resnet18 | 4.31 | 102% | 94% | 81% | 61% | 45% |
| attn | 2.43 | 251% | 197% | 121% | 67% | 40% |
| cnn | 1.56 | 169% | 129% | 77% | 44% | 26% |
| lstm | 1.46 | 79% | 69% | 50% | 33% | 21% |
| gru | 1.39 | 70% | 61% | 45% | 30% | 20% |
| mlp | 0.69 | 222% | 117% | 49% | 24% | 13% |

Measured round trip (median Ping through client, proxy, reflopd and worker), ms: 0 -> 0.19, 5 -> 6.72, 20 -> 21.51, 50 -> 52.06, 100 -> 101.88
