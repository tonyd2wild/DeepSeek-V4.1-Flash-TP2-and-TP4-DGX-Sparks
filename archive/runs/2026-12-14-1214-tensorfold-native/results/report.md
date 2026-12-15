## tf1214n (2026-12-14T19:54:11Z to 2026-12-14T20:00:20Z)

TensorFold 1214 native (5940208 + Mia 0001/0013/0017/0002-tool + ours), FP8+MXFP4 stock, pool 16777216

Prompt set `v1`, temperature 0, thinking off, streaming; one batch per cell (C streams released together). Short prompts (about 30-120 tokens), 150-256 token budgets.

### Decode: per-stream tok/s after the first token

| category | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|
| coding | 127.5 | 4.6 | 70.8 | 71.2 | 60.8 | 46.0 |
| json | 99.3 | 61.7 | 48.9 | 53.9 | 46.3 | 42.1 |
| math | 77.5 | 83.0 | 69.7 | 53.8 | 57.6 | 41.4 |
| reasoning | 67.0 | 71.3 | 61.1 | 41.0 | 34.8 | 29.0 |
| format | 2.9 | 104.0 | 81.4 | 63.6 | 56.0 | 47.0 |
| summary | 65.9 | 49.1 | 39.8 | 34.6 | 25.6 | 28.1 |
| prose | 51.0 | 57.3 | 37.4 | 40.7 | 33.5 | 30.9 |
| narrative | 54.8 | 45.3 | 28.3 | 34.8 | 30.8 | 27.3 |
| counting (ceiling) | 5.6 | 116.8 | 95.9 | 83.0 | 72.4 | 49.9 |

### Aggregate throughput: tok/s across all streams (wall time, TTFT included)

| category | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|
| coding | 116.3 | 9.3 | 188.6 | 249.3 | 263.1 | 242.4 |
| json | 82.5 | 100.3 | 116.9 | 159.3 | 170.2 | 183.4 |
| math | 69.1 | 148.9 | 183.8 | 189.2 | 244.0 | 215.0 |
| reasoning | 60.8 | 130.2 | 163.6 | 138.7 | 156.1 | 147.8 |
| format | 2.9 | 156.2 | 181.2 | 188.8 | 204.3 | 208.9 |
| summary | 54.2 | 77.3 | 91.0 | 103.2 | 88.2 | 127.1 |
| prose | 47.5 | 99.7 | 94.6 | 141.5 | 146.0 | 158.3 |
| narrative | 52.1 | 78.6 | 76.2 | 118.6 | 127.6 | 140.3 |
| counting (ceiling) | 5.6 | 211.7 | 258.5 | 296.8 | 321.0 | 271.2 |

### TTFT: mean time to first token (s)

| category | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|
| coding | 0.16 | 0.28 | 0.32 | 0.40 | 0.49 | 0.56 |
| json | 0.18 | 0.32 | 0.39 | 0.47 | 0.57 | 0.66 |
| math | 0.33 | 0.28 | 0.38 | 0.47 | 0.57 | 0.67 |
| reasoning | 0.32 | 0.28 | 0.37 | 0.74 | 0.56 | 1.10 |
| format | 0.24 | 0.33 | 0.43 | 0.53 | 0.64 | 0.74 |
| summary | 0.43 | 0.49 | 0.66 | 0.90 | 1.70 | 1.20 |
| prose | 0.21 | 0.23 | 0.45 | 0.37 | 0.45 | 0.52 |
| narrative | 0.15 | 0.26 | 0.47 | 0.38 | 0.46 | 0.53 |
| counting (ceiling) | 0.17 | 0.20 | 0.26 | 0.33 | 0.40 | 0.46 |

### End-to-end per stream: tok/s over the whole request, TTFT included

| category | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|
| coding | 116.3 | 4.6 | 63.6 | 62.3 | 52.9 | 40.8 |
| json | 82.5 | 50.2 | 39.9 | 41.0 | 35.1 | 31.2 |
| math | 69.1 | 74.5 | 61.6 | 47.8 | 49.5 | 36.4 |
| reasoning | 60.8 | 65.1 | 55.0 | 35.7 | 31.8 | 24.9 |
| format | 2.9 | 78.1 | 60.9 | 47.7 | 41.2 | 34.8 |
| summary | 54.2 | 40.8 | 31.9 | 27.5 | 18.4 | 21.8 |
| prose | 47.5 | 52.7 | 33.4 | 36.9 | 30.4 | 27.8 |
| narrative | 52.2 | 42.3 | 25.9 | 32.0 | 28.1 | 24.8 |
| counting (ceiling) | 5.6 | 106.8 | 86.9 | 74.6 | 64.6 | 45.5 |

### Cold prefill (unique prompt, 1-token reply; TTFT = whole prefill)

| target | prompt tokens | TTFT (s) | prefill tok/s |
|---|---|---|---|
| 2K | 2,950 | 1.27 | 2,314 |
| 8K | 11,592 | 3.86 | 3,005 |
| 32K | 46,810 | 18.44 | 2,538 |
| 64K | 93,335 | 31.53 | 2,960 |
