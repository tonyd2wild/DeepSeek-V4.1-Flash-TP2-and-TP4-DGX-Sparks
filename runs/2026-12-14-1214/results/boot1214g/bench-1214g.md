## 1214g (2026-12-14T18:21:37Z)

vLLM native 1214, boot1214g = 1017g recipe on 1214 weights

Prompt set `v1` (identical across boots), temperature 0, thinking off. Tokens from the server's usage block; TTFT = first token delta.

### Throughput by concurrency (8 categories; the counting ceiling is excluded)

| C | aggregate tok/s | per-stream tok/s | mean TTFT (s) |
|---|---|---|---|
| C1 | 49.54 | 55.4 | 0.287 |
| C2 | 85.18 | 48.92 | 0.313 |
| C3 | 107.29 | 40.84 | 0.359 |
| C4 | 136.67 | 39.47 | 0.394 |
| C5 | 158.68 | 36.75 | 0.443 |
| C6 | 176.98 | 34.17 | 0.464 |

### Per-stream tok/s by category

| category | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|
| coding | 78.75 | 68.62 | 64.64 | 58.67 | 56.89 | 52.04 |
| json | 61.33 | 47.11 | 37.37 | 38.93 | 35.86 | 30.98 |
| narrative | 24.44 | 24.64 | 18.84 | 17.02 | 15.95 | 14.07 |
| prose | 30.78 | 29.18 | 24.56 | 20.64 | 19.92 | 18.5 |
| math | 72.29 | 65.96 | 55.09 | 53.2 | 48.15 | 45.24 |
| reasoning | 54.71 | 43.81 | 36.56 | 32.79 | 29.1 | 29.15 |
| summary | 36.56 | 27.26 | 24.21 | 20.47 | 18.23 | 17.6 |
| format | 84.31 | 84.82 | 65.45 | 74.05 | 69.91 | 65.77 |
| ceiling_count | 88.9 | 81.79 | 78.38 | 73.91 | 69.31 | 62.13 |

### Cold prefill (unique prefix)

| target | prompt tokens | TTFT (s) | prefill tok/s |
|---|---|---|---|
| 2000 | 2950 | 1.488 | 1982.1 |
| 8000 | 11592 | 5.017 | 2310.4 |
| 32000 | 46810 | 20.599 | 2272.5 |
| 64000 | 93335 | 40.933 | 2280.2 |
