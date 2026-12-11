# Retained % of native training throughput by round-trip time

Batch 32; SGD with momentum; resident inputs; 5 windows of 20 steps; retained % = native ms/step / reFLOP ms/step.

## capture, loss read every 20 steps

| workload | native ms | 0 ms | 5 ms | 20 ms | 50 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|
| gpt | 3.97 | 141% | 129% | 103% | 74% | 51% |
| unet | 2.83 | 70% | 66% | 55% | 43% | 31% |
| resnet18 | 4.38 | 97% | 92% | 79% | 62% | 46% |
| attn | 2.37 | 280% | 206% | 125% | 69% | 40% |
| cnn | 1.34 | 135% | 106% | 66% | 38% | 22% |
| lstm | 1.45 | 87% | 74% | 53% | 34% | 21% |
| gru | 1.35 | 69% | 60% | 44% | 30% | 19% |
| mlp | 0.64 | 223% | 107% | 47% | 22% | 12% |

Measured round trip (median Ping through client, proxy, reflopd and worker), ms: 0 -> 0.18, 5 -> 6.57, 20 -> 20.92, 50 -> 51.27, 100 -> 101.60
