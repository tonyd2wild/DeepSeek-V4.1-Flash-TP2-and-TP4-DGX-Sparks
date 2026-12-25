## v0110_keys_pf64k (2026-12-22T00:32:24Z)



Prompt set `v1` (identical across boots), temperature 0, thinking off. Tokens from the server's usage block; TTFT = first token delta.

### Throughput by concurrency (8 categories; the counting ceiling is excluded)

| C | aggregate tok/s | per-stream tok/s | mean TTFT (s) |
|---|---|---|---|
| C1 | 102.19 | 114.28 | 0.143 |

### Per-stream tok/s by category

| category | C1 |
|---|---|
| coding | 146.12 |
| json | 115.21 |
| narrative | 72.6 |
| prose | 88.3 |
| math | 130.17 |
| reasoning | 113.81 |
| summary | 78.44 |
| format | 169.58 |
| ceiling_count | 198.44 |

### Cold prefill (unique prefix)

| target | prompt tokens | TTFT (s) | prefill tok/s |
|---|---|---|---|
| 64000 | 93335 | 7.963 | 11720.5 |
