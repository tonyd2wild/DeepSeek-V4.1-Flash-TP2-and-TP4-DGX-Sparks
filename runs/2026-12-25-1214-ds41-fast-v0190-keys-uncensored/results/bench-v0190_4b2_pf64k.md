## v0190_4b2_pf64k (2026-12-25T21:06:11Z)



Prompt set `v1` (identical across boots), temperature 0, thinking off. Tokens from the server's usage block; TTFT = first token delta.

### Throughput by concurrency (8 categories; the counting ceiling is excluded)

| C | aggregate tok/s | per-stream tok/s | mean TTFT (s) |
|---|---|---|---|
| C1 | 106.69 | 119.48 | 0.133 |

### Per-stream tok/s by category

| category | C1 |
|---|---|
| coding | 157.76 |
| json | 114.18 |
| narrative | 70.19 |
| prose | 77.79 |
| math | 146.59 |
| reasoning | 114.47 |
| summary | 85.07 |
| format | 189.77 |
| ceiling_count | 206.34 |

### Cold prefill (unique prefix)

| target | prompt tokens | TTFT (s) | prefill tok/s |
|---|---|---|---|
| 64000 | 93335 | 5.96 | 15659.6 |
