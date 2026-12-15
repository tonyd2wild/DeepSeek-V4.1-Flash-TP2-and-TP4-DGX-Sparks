# DeepSeek-V4.1-Flash-1214 on 4x DGX Spark: the largest KV pool each TensorFold lane serves (2026-12-15)

Both 1214 TensorFold lanes shipped with a KV pool of **16,777,216 positions** (16 streams x 1,048,576 context). The pool is a
launch setting (`TF_DS_WINDOW` on rank 0, `--pool` on ranks 1-3), allocated when the ranks load. This run measures how far each lane
can raise it on our four DGX Sparks and still keep **at least 6.0 GiB of MemAvailable on every node** through the same load test.
Nothing else changes: the same engine build (`tf1214p`), 16 streams, 1M context per request, every flag and the same weight files
as the lanes' own run folders.

| lane | weights | **max KV pool** | vs 16,777,216 | head node: MemAvailable after load / lowest under load | workers: after load / lowest under load |
|---|---|---|---|---|---|
| [`exl1214k`](../2026-12-15-1214-exl3-keys-uncensored/README.md) (fleet default) | our EXL3 4.0 bpw pack + Keys 1214 `wo_b` | **32,505,856** (31 x 1,048,576) | 1.94x | 8.29 / **6.72 GiB** | 9.88-9.98 / 8.35-8.46 GiB |
| [`tf1214k`](../2026-12-15-1214-tensorfold-keys-uncensored/README.md) (rollback) | DeepSeek's native FP8 / MXFP4 + Keys 1214 `wo_b` | **27,262,976** (26 x 1,048,576) | 1.63x | 7.48 / **6.10 GiB** | 9.10-9.19 / 7.76-7.81 GiB |

The next step up failed the memory rule on both lanes and passed everything else: the head node went down to 4.97 GiB on
`exl1214k` at 33,554,432 and to 5.17 GiB on `tf1214k` at 28,311,552. Pools go in steps of 1,048,576, so these are the largest
passing pools. The EXL3 max passed twice (again at the final restart: 7.74 / 6.68 GiB on the head); every other pool was tested
once, and the native lane's max cleared the rule by 0.10 GiB.

**The EXL3 lane holds 5,242,880 more positions (+19%).** Its weights are smaller on every node. In the engine's own rank 0 figure
the difference is worth 6,291,456 positions: `tf1214k` at a pool P reports the same "model" size as `exl1214k` at P + 6,291,456
(100.98 GiB at 23,068,672 vs 29,360,128; 103.57 GiB at 26,214,400 vs 32,505,856). The measured maxima are one step closer than
that, and the head's lowest reading under load is what decided it: at almost the same figure, `tf1214k` at 27,262,976
(104.43 GiB) kept 6.10 GiB, while `exl1214k` at 33,554,432 (104.37 GiB) dropped to 4.97 GiB.

`:8000` runs `exl1214k` at 32,505,856 since 19:39:58 UTC (2026-12-15), and both lanes' start scripts on our head node default to their max.

## What the pool means

- **16 chats at full 1M context at once.** Each of the 16 streams can hold a conversation up to 1,048,576 tokens; 16 of them need
  16,777,216 positions, the pool both lanes shipped with. A bigger pool does not add streams or context: still 16 chats at once, still
  1M tokens each.
- **The rest holds kept conversation state.** When a request finishes, its prompt state stays in the pool, so the next turn of the
  same conversation resumes from it instead of reading the whole prompt again. Checked on `exl1214k` at 32,505,856
  ([below](#kept-state-check)): a 36,040-token prompt took 13.27 s the first time and 0.81 s the second, with 34,816 of its tokens
  taken from the pool and the same correct answer. A larger pool keeps more of those states before the oldest is evicted (shown on
  this engine's base in October: [three 710K conversations resumed from a 16.8M pool](../../archive/runs/2026-10-26-1017-tensorfold-max-pool/README.md)).
- **What we did not measure:** throughput at the larger pools (the pass/fail checks ran normally at every pool, but we did not re-run
  the C1-C6 bench), and memory over hours of fleet traffic (the lowest values are from about 2.5 minutes of checks and burst per pool). MemAvailable also
  moves with the page cache; it kept drifting down a little after the burst in the first run. 6.0 GiB is the floor we hold to, not a
  margin to spend.

## Method

The identical test for every pool on both lanes ([`tools/`](tools/)), one pool per restart:

1. **Idle wait:** up to 2 minutes for `tensorfold:num_requests_running` 0 on `:8000` (it is our fleet endpoint), then go.
2. **Stop and start** the lane at the pool with its own start script. The start script refuses unless every node has at least
   95 GiB (EXL3) or 100 GiB (native) available, and waits for `/v1/models` and a chat.
3. **After load:** MemAvailable (`free -m`, "available") on all four nodes, and the engine's rank 0 line ("model ... GiB").
4. **Load test** while a sampler reads MemAvailable on all four nodes about every 3 seconds:
   - the lane's post checks: `/health`, the three model ids, 17 x 19 on each id, a free-text answer; the 13 checks of
     [`checks_tf1214p.py`](../2026-12-15-1214-tensorfold-keys-uncensored/tools/checks_tf1214p.py) (counting, code, tool calls and the
     round trip, `/v1/models`, both aliases, the 87,906-token needle, `json_schema` with and without tools, `tool_choice` required and
     named, and the prefill-yield freeze test with an 85K read); the eight-prompt Keys refusal probe
     ([`probe_keys1214.py`](../2026-12-15-1214-tensorfold-keys-uncensored/tools/probe_keys1214.py)); error lines in every node's log;
   - then 16 chats at once (a 400-word story each, 600-token cap, thinking off).

**Pass rule:** start rc 0; all checks pass; probe 8 of 8 answered; burst 16 of 16; 0 error lines on all four nodes; and MemAvailable
at or above 6.0 GiB (6,144 MiB) on every node in every sample. The max is the largest passing pool.

EXL3 lane: [`tools/pool_up_1215.sh`](tools/pool_up_1215.sh) with
[`post_checks_exl1214k.sh`](../2026-12-15-1214-exl3-keys-uncensored/tools/post_checks_exl1214k.sh). Native lane: the same script with
the lane's start, stop and log folder ([`tools/pool_up_tf1214k_1215.sh`](tools/pool_up_tf1214k_1215.sh)) and the same checks
([`tools/post_checks_tf1214k.sh`](tools/post_checks_tf1214k.sh)). [`tools/kvmax_step.sh`](tools/kvmax_step.sh) runs one step (idle
wait, test, archive the logs, restart at the last passing pool at once if a start fails; no start failed).
[`tools/summarize.py`](tools/summarize.py) reads the archived logs into [`results/summary.jsonl`](results/summary.jsonl).

## Every pool tried

"Head" is node0 (rank 0, which also runs the HTTP server); workers are nodes 1-3. GiB = MiB / 1,024 from `free -m`.

### `exl1214k` (our EXL3 4.0 bpw + Keys `wo_b`)

| pool (positions) | = x 1,048,576 | rank 0 model (GiB) | MemAvailable after load, head / workers (GiB) | lowest during checks + burst, head / workers (GiB) | checks | probe | burst | error lines | result |
|---|---|---|---|---|---|---|---|---|---|
| 29,360,128 | 28 | 100.98 | 10.43 / 12.39-12.51 | 9.18 / 10.85-10.93 | 13/13 | 8/8 | 16/16 | 0 | **pass** |
| 32,505,856 | 31 | 103.57 | 8.29 / 9.88-9.98 | 6.72 / 8.35-8.46 | 13/13 | 8/8 | 16/16 | 0 | **pass** |
| 32,505,856 | 31 | 103.57 | 7.74 / 9.47-9.68 | 6.68 / 8.31-8.38 | 13/13 | 8/8 | 16/16 | 0 | **pass** (repeat at 19:36 UTC) |
| 33,554,432 | 32 | 104.37 | 6.68 / 8.23-8.24 | 4.97 / 6.83-6.92 | 13/13 | 8/8 | 16/16 | 0 | fail (head under 6.0 GiB) |

### `tf1214k` (native FP8 / MXFP4 + Keys `wo_b`)

| pool (positions) | = x 1,048,576 | rank 0 model (GiB) | MemAvailable after load, head / workers (GiB) | lowest during checks + burst, head / workers (GiB) | checks | probe | burst | error lines | result |
|---|---|---|---|---|---|---|---|---|---|
| 23,068,672 | 22 | 100.98 | 10.50 / 12.58-12.66 | 9.53 / 11.18-11.21 | 13/13 | 8/8 | 16/16 | 0 | **pass** |
| 26,214,400 | 25 | 103.57 | 7.93 / 9.62-9.94 | 6.66 / 8.37-8.40 | 13/13 | 8/8 | 16/16 | 0 | **pass** |
| 27,262,976 | 26 | 104.43 | 7.48 / 9.10-9.19 | 6.10 / 7.76-7.81 | 13/13 | 8/8 | 16/16 | 0 | **pass** |
| 28,311,552 | 27 | 105.30 | 6.53 / 8.22-8.34 | 5.17 / 6.89-6.92 | 13/13 | 8/8 | 16/16 | 0 | fail (head under 6.0 GiB) |

### Restart windows (UTC, 2026-12-15)

| lane | pool | stopped | answering again | down |
|---|---|---|---|---|
| `exl1214k` | 29,360,128 | 18:52:52 | 18:56:12 | 3 min 20 s |
| `exl1214k` | 32,505,856 | 18:59:48 | 19:03:07 | 3 min 19 s |
| `exl1214k` | 33,554,432 | 19:05:54 | 19:09:10 | 3 min 16 s |
| `tf1214k` | 23,068,672 | 19:14:17 | 19:16:56 | 2 min 39 s |
| `tf1214k` | 26,214,400 | 19:19:50 | 19:22:31 | 2 min 41 s |
| `tf1214k` | 27,262,976 | 19:25:23 | 19:28:07 | 2 min 44 s |
| `tf1214k` | 28,311,552 | 19:31:21 | 19:34:01 | 2 min 40 s |
| `exl1214k` | 32,505,856 | 19:36:49 | 19:39:58 | 3 min 09 s |

All eight restarts together: 23 min 48 s of downtime on `:8000`. Each started only after `:8000` had no request running (two
steps waited 25-51 s for one to finish).

The first `exl1214k` run's sampler kept running for about 35 seconds after the burst (the first version of the script waited on
it with a bare `wait`; fixed before the next run); its lowest values include that time. After the final run and the kept-state
check, MemAvailable at rest was 6.68 GiB on the head and 8.24-8.34 GiB on the workers, and 6.73 GiB on the head a minute later.

## Kept-state check

[`tools/kv_resume_check.py`](tools/kv_resume_check.py) sends one unique prompt twice, one after the other: 2,400 numbered lines,
each with a random six-digit code, and a question about line 1,600 (thinking off, 8 tokens, temperature 0). It reads
`usage.prompt_tokens_details.cached_tokens` and the wall time of each send. On `exl1214k` at 32,505,856, right after the final
restart's load test ([`results/kv_resume_check.txt`](results/kv_resume_check.txt)):

| send | prompt tokens | taken from the pool | wall time | answer |
|---|---|---|---|---|
| 1 | 36,040 | 0 | 13.27 s | correct |
| 2 | 36,040 | 34,816 | 0.81 s | correct (the same) |

The second send read only the last 1,224 tokens. This shows the mechanism, not how many conversations a given pool keeps: that
depends on their lengths and on how many streams are running.

## The head node is the limit

At every pool on both lanes the head node (rank 0, which also runs the OpenAI-compatible server and sampling) had 1.5-2.2 GiB less
MemAvailable than the workers, after load and under load. At each lane's max the workers' lowest reading was 7.76 GiB or more.

## Reproduce

On the head node, with a lane already serving from its run folder:

```bash
# EXL3 lane: the start script from launch/ (default pool 32505856), then the test at one pool
cp launch/start_exl1214k.sh /var/tmp/exl1214k/ && cp tools/pool_up_1215.sh /var/tmp/exl1214k/
bash /var/tmp/exl1214k/pool_up_1215.sh 32505856        # log: /var/tmp/exl1214k/logs/pool_up_32505856.log
# native lane: the start script from launch/ (cap raised to 33554432, default 27262976)
cp launch/start_tf1214k.sh tools/pool_up_tf1214k_1215.sh tools/post_checks_tf1214k.sh /var/tmp/tf1214p/
bash /var/tmp/tf1214p/pool_up_tf1214k_1215.sh 27262976   # log: /var/tmp/tf1214p/logs/kvmax/pool_up_27262976.log
# or one step with the idle wait, archive and restore: bash tools/kvmax_step.sh a|b POOL RESTORE_POOL
```

Each test restarts the endpoint (about 3 minutes down), then the checks and burst take about 2.5 minutes. Your maximum depends on what else runs on your
nodes; ours run nothing but this lane.

## Files

- `launch/`: `start_exl1214k.sh` (default pool 32505856) and `start_tf1214k.sh` (default pool 27262976, pool cap raised from
  25165824 to 33554432). Everything else in them is the lanes' own run-folder copies, except two comments that no
  longer name our hosts.
- `tools/`: `pool_up_1215.sh`, `pool_up_tf1214k_1215.sh`, `post_checks_tf1214k.sh`, `kvmax_step.sh`, `summarize.py`,
  `kv_resume_check.py`.
- `results/`: per lane and pool, the test log (`*_test.log`), the MemAvailable samples (`*_mem_samples.csv`) and, where present, the
  step log; `summary.jsonl`; `kv_resume_check.txt`. Node addresses, users and host names are replaced by node0-node3; the probe lines
  keep id, verdict, tokens and time only.
