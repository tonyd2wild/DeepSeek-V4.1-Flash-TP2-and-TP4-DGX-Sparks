## 1214g (2026-12-14T18:21:37Z to 2026-12-14T18:27:06Z)

vLLM native 1214, boot1214g = 1017g recipe on 1214 weights

Prompt set `v1`, temperature 0, thinking off, streaming; one batch per cell (C streams released together). Short prompts (about 30-120 tokens), 150-256 token budgets.

### Decode: per-stream tok/s after the first token

| category | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|
| coding | 78.8 | 68.6 | 64.6 | 58.7 | 56.9 | 52.0 |
| json | 61.3 | 47.1 | 37.4 | 38.9 | 35.9 | 31.0 |
| math | 72.3 | 66.0 | 55.1 | 53.2 | 48.2 | 45.2 |
| reasoning | 54.7 | 43.8 | 36.6 | 32.8 | 29.1 | 29.2 |
| format | 84.3 | 84.8 | 65.4 | 74.1 | 69.9 | 65.8 |
| summary | 36.6 | 27.3 | 24.2 | 20.5 | 18.2 | 17.6 |
| prose | 30.8 | 29.2 | 24.6 | 20.6 | 19.9 | 18.5 |
| narrative | 24.4 | 24.6 | 18.8 | 17.0 | 16.0 | 14.1 |
| counting (ceiling) | 88.9 | 81.8 | 78.4 | 73.9 | 69.3 | 62.1 |

### Aggregate throughput: tok/s across all streams (wall time, TTFT included)

| category | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|
| coding | 72.3 | 125.0 | 178.3 | 212.8 | 255.0 | 282.1 |
| json | 53.1 | 80.4 | 90.8 | 121.6 | 144.6 | 146.5 |
| math | 66.0 | 118.6 | 148.3 | 191.2 | 216.3 | 247.1 |
| reasoning | 51.2 | 82.0 | 99.2 | 123.1 | 134.6 | 160.1 |
| format | 68.1 | 133.7 | 157.5 | 235.6 | 279.4 | 316.9 |
| summary | 33.3 | 44.5 | 63.0 | 72.1 | 76.9 | 83.5 |
| prose | 28.7 | 53.7 | 67.8 | 74.3 | 90.9 | 102.3 |
| narrative | 23.7 | 43.6 | 53.4 | 62.6 | 71.7 | 77.4 |
| counting (ceiling) | 82.8 | 149.8 | 218.2 | 273.7 | 319.8 | 343.3 |

### TTFT: mean time to first token (s)

| category | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|
| coding | 0.24 | 0.26 | 0.28 | 0.32 | 0.37 | 0.34 |
| json | 0.22 | 0.25 | 0.43 | 0.52 | 0.51 | 0.55 |
| math | 0.28 | 0.31 | 0.33 | 0.34 | 0.36 | 0.38 |
| reasoning | 0.27 | 0.29 | 0.32 | 0.33 | 0.49 | 0.39 |
| format | 0.31 | 0.34 | 0.34 | 0.38 | 0.39 | 0.40 |
| summary | 0.40 | 0.53 | 0.63 | 0.71 | 0.82 | 1.07 |
| prose | 0.35 | 0.26 | 0.27 | 0.28 | 0.29 | 0.29 |
| narrative | 0.23 | 0.25 | 0.26 | 0.28 | 0.30 | 0.29 |
| counting (ceiling) | 0.21 | 0.24 | 0.25 | 0.27 | 0.30 | 0.33 |

### End-to-end per stream: tok/s over the whole request, TTFT included

| category | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|
| coding | 72.3 | 63.2 | 59.5 | 53.9 | 51.7 | 48.0 |
| json | 53.2 | 41.8 | 31.7 | 31.5 | 29.6 | 26.1 |
| math | 66.0 | 60.1 | 50.7 | 49.1 | 44.5 | 41.8 |
| reasoning | 51.2 | 41.4 | 34.7 | 31.3 | 27.3 | 27.7 |
| format | 68.2 | 66.9 | 54.4 | 59.0 | 56.0 | 52.9 |
| summary | 33.3 | 24.2 | 21.8 | 18.5 | 16.3 | 15.3 |
| prose | 28.7 | 27.9 | 23.6 | 19.9 | 19.2 | 17.9 |
| narrative | 23.7 | 23.8 | 18.3 | 16.6 | 15.5 | 13.8 |
| counting (ceiling) | 82.8 | 76.0 | 72.8 | 68.5 | 64.0 | 57.5 |

### Cold prefill (unique prompt, 1-token reply; TTFT = whole prefill)

| target | prompt tokens | TTFT (s) | prefill tok/s |
|---|---|---|---|
| 2K | 2,950 | 1.49 | 1,982 |
| 8K | 11,592 | 5.02 | 2,310 |
| 32K | 46,810 | 20.60 | 2,272 |
| 64K | 93,335 | 40.93 | 2,280 |
