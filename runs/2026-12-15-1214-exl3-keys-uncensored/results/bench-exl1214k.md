## exl1214k (2026-12-15T16:03:30Z)

TensorFold tf1214p engine (same build as tf1214k) on the DeepSeek-V4.1-Flash-1214 EXL3 4.0bpw pack (ExLlamaV3 1.6.3) + Keys 1214 wo_b L10-35 re-quantized to EXL3 K=6 (UNCENSORED), EXL3 round table, pool 16777216

Prompt set `v1` (identical across boots), temperature 0, thinking off. Tokens from the server's usage block; TTFT = first token delta.

### Throughput by concurrency (8 categories; the counting ceiling is excluded)

| C | aggregate tok/s | per-stream tok/s | mean TTFT (s) |
|---|---|---|---|
| C1 | 94.68 | 108.68 | 0.185 |
| C2 | 131.66 | 77.36 | 0.289 |
| C3 | 157.07 | 63.12 | 0.41 |
| C4 | 174.03 | 53.62 | 0.524 |
| C5 | 185.78 | 46.81 | 0.643 |
| C6 | 193.96 | 41.27 | 0.748 |

### Per-stream tok/s by category

| category | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|
| coding | 142.91 | 79.7 | 83.11 | 70.1 | 60.85 | 52.94 |
| json | 112.85 | 80.65 | 59.78 | 50.19 | 44.89 | 39.51 |
| narrative | 68.09 | 56.88 | 45.49 | 39.18 | 34.97 | 31.4 |
| prose | 75.01 | 59.97 | 49.87 | 44.61 | 37.4 | 35.07 |
| math | 124.23 | 97.14 | 76.48 | 67.7 | 60.2 | 49.88 |
| reasoning | 109.94 | 86.22 | 60.42 | 51.59 | 44.36 | 41.87 |
| summary | 79.29 | 56.65 | 49.53 | 38.26 | 32.17 | 29.87 |
| format | 157.14 | 101.7 | 80.28 | 67.3 | 59.65 | 49.65 |
| ceiling_count | 172.55 | 132.11 | 108.85 | 90.0 | 82.87 | 70.85 |

### Cold prefill (unique prefix)

| target | prompt tokens | TTFT (s) | prefill tok/s |
|---|---|---|---|
| 2000 | 2950 | 1.574 | 1873.6 |
| 8000 | 11592 | 4.366 | 2655.0 |
| 32000 | 46810 | 17.468 | 2679.7 |
| 64000 | 93335 | 33.88 | 2754.8 |
