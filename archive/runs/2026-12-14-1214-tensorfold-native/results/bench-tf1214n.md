## tf1214n (2026-12-14T19:54:11Z)

TensorFold 1214 native (5940208 + Mia 0001/0013/0017/0002-tool + ours), FP8+MXFP4 stock, pool 16777216

Prompt set `v1` (identical across boots), temperature 0, thinking off. Tokens from the server's usage block; TTFT = first token delta.

### Throughput by concurrency (8 categories; the counting ceiling is excluded)

| C | aggregate tok/s | per-stream tok/s | mean TTFT (s) |
|---|---|---|---|
| C1 | 60.66 | 68.23 | 0.253 |
| C2 | 100.05 | 59.52 | 0.308 |
| C3 | 136.99 | 54.67 | 0.433 |
| C4 | 161.08 | 49.2 | 0.533 |
| C5 | 174.93 | 43.18 | 0.68 |
| C6 | 177.9 | 36.48 | 0.75 |

### Per-stream tok/s by category

| category | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|
| coding | 127.47 | 4.65 | 70.76 | 71.22 | 60.77 | 46.05 |
| json | 99.29 | 61.67 | 48.94 | 53.88 | 46.28 | 42.09 |
| narrative | 54.8 | 45.27 | 28.32 | 34.83 | 30.85 | 27.29 |
| prose | 51.0 | 57.3 | 37.39 | 40.66 | 33.49 | 30.86 |
| math | 77.5 | 82.99 | 69.68 | 53.79 | 57.58 | 41.41 |
| reasoning | 67.0 | 71.27 | 61.07 | 41.01 | 34.84 | 28.97 |
| summary | 65.92 | 49.05 | 39.79 | 34.61 | 25.63 | 28.1 |
| format | 2.86 | 103.96 | 81.4 | 63.57 | 56.02 | 47.04 |
| ceiling_count | 5.56 | 116.79 | 95.93 | 83.05 | 72.45 | 49.89 |

### Cold prefill (unique prefix)

| target | prompt tokens | TTFT (s) | prefill tok/s |
|---|---|---|---|
| 2000 | 2950 | 1.275 | 2314.0 |
| 8000 | 11592 | 3.858 | 3004.9 |
| 32000 | 46810 | 18.44 | 2538.5 |
| 64000 | 93335 | 31.53 | 2960.2 |
