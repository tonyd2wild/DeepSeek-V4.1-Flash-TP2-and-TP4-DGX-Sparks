## v0110_keys_c1c6 (2026-12-22T00:32:48Z)



Prompt set `v1` (identical across boots), temperature 0, thinking off. Tokens from the server's usage block; TTFT = first token delta.

### Throughput by concurrency (8 categories; the counting ceiling is excluded)

| C | aggregate tok/s | per-stream tok/s | mean TTFT (s) |
|---|---|---|---|
| C1 | 102.23 | 114.31 | 0.14 |
| C2 | 155.72 | 88.22 | 0.182 |
| C3 | 202.77 | 77.52 | 0.222 |
| C4 | 251.31 | 72.86 | 0.221 |
| C5 | 273.25 | 63.98 | 0.247 |
| C6 | 321.97 | 62.77 | 0.271 |

### Per-stream tok/s by category

| category | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|
| coding | 147.24 | 128.59 | 103.01 | 106.22 | 82.83 | 87.89 |
| json | 114.68 | 89.73 | 81.9 | 80.49 | 76.51 | 76.97 |
| narrative | 72.4 | 58.35 | 48.9 | 45.97 | 39.02 | 37.86 |
| prose | 88.33 | 59.5 | 60.52 | 56.09 | 49.09 | 43.83 |
| math | 128.85 | 106.74 | 91.76 | 82.97 | 78.47 | 68.52 |
| reasoning | 113.8 | 77.35 | 67.56 | 57.51 | 56.74 | 50.16 |
| summary | 78.46 | 61.3 | 55.28 | 48.46 | 44.91 | 38.81 |
| format | 170.74 | 124.19 | 111.26 | 105.17 | 84.3 | 98.14 |
| ceiling_count | 196.73 | 154.09 | 135.55 | 121.55 | 108.75 | 102.66 |

### Cold prefill (unique prefix)

| target | prompt tokens | TTFT (s) | prefill tok/s |
|---|---|---|---|
