## v0190_4b2_c1c6 (2026-12-25T21:06:32Z)



Prompt set `v1` (identical across boots), temperature 0, thinking off. Tokens from the server's usage block; TTFT = first token delta.

### Throughput by concurrency (8 categories; the counting ceiling is excluded)

| C | aggregate tok/s | per-stream tok/s | mean TTFT (s) |
|---|---|---|---|
| C1 | 108.3 | 121.26 | 0.128 |
| C2 | 170.87 | 97.84 | 0.167 |
| C3 | 217.59 | 84.22 | 0.192 |
| C4 | 271.62 | 79.0 | 0.205 |
| C5 | 295.41 | 67.7 | 0.221 |
| C6 | 338.43 | 65.3 | 0.232 |

### Per-stream tok/s by category

| category | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|
| coding | 158.83 | 135.21 | 112.17 | 97.58 | 97.1 | 93.21 |
| json | 115.54 | 98.04 | 94.65 | 86.59 | 74.5 | 70.94 |
| narrative | 71.01 | 63.93 | 51.71 | 45.07 | 40.93 | 39.31 |
| prose | 78.81 | 65.94 | 59.97 | 55.78 | 48.75 | 45.03 |
| math | 148.41 | 104.31 | 94.52 | 99.77 | 80.7 | 74.03 |
| reasoning | 116.37 | 91.74 | 76.97 | 67.13 | 52.82 | 58.45 |
| summary | 86.59 | 69.69 | 57.72 | 67.44 | 46.17 | 43.02 |
| format | 194.52 | 153.85 | 126.03 | 112.67 | 100.67 | 98.38 |
| ceiling_count | 212.81 | 162.2 | 152.49 | 151.0 | 130.44 | 122.03 |

### Cold prefill (unique prefix)

| target | prompt tokens | TTFT (s) | prefill tok/s |
|---|---|---|---|
