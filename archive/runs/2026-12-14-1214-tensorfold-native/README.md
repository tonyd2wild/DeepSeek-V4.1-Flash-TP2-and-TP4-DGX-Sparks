# DeepSeek-V4.1-Flash-1214, native weights, on TensorFold TP4 (our fleet lane since 2026-12-14)

`deepseek-ai/DeepSeek-V4.1-Flash-1214` with its weights exactly as DeepSeek published them (FP8 dense layers, MXFP4 routed experts,
no re-quantization, stock), served by TensorFold's native engine across our four DGX Sparks (TP4). It replaced the
[vLLM 1214 lane](../../../runs/2026-12-14-1214/README.md) on the fleet endpoint the same day, after about two hours.

**Status: serving since 2026-12-14 about 19:48 UTC on `:8000`.**
- Served as `deepseek-v4.1-flash` and `glm-5.3-flash`, so clients did not change. Thinking is off by default.
- Context 1,048,576 per request, 16 streams, KV pool **16,777,216 positions** (16 streams at a full 1M each).
- Started on the first try: 19:45:20 to 19:47:57 UTC, engine load 140 s. MemAvailable after the start: 16 GiB on the head, 17 GiB on each worker.
- Boot checks all pass, the full bench ran (below). The 69-scenario eval has not been run on this lane yet.

## What is in the lane

**Engine.** bertholomus's DeepSeek-V4.1 fork of TensorFold, [`deepseek-v41-zig-tp4`](https://github.com/bertholomus/TensorFold/tree/deepseek-v41-zig-tp4)
at [`5940208`](https://github.com/bertholomus/TensorFold/commit/59402086381a42c74d53053443224eec2790b4c5), the engine of his recipe
[deepseek-v4.1-tensorfold-tp4-4xgb10](https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp4-4xgb10) v0.1.1, plus seven patches
([`patches/README.md`](patches/README.md) has the order and the commands):

- **Four by Mia's AI Lab**, from [MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold)
  at `8ffa67d` (Apache-2.0), applied as published. They are referenced, not copied here:
  - `0001`: reads DeepSeek's FP8 / MXFP4 checkpoint as published, on new CUDA kernels, plus the ring's node order and links
    (`TF_DS_2D_ORDER`, `TF_DS_RDMA_GID`). This is what makes the native weights possible on this engine.
  - `0017`: decode launches in 64-row slabs (13 or more drafting streams used to fail).
  - `0013`: WP2, the K-split projection GEMMs' tiling, on Hector Isaza's measured tuning.
  - `0002`, only its `hf_text.zig` part: tool-call arguments sent as JSON strings are parsed to objects before the chat
    template renders them. The video-input part is left out.
- **Three we already carry** ([`patches/`](patches/)): `0001` (bertholomus's Triton-variant fallback, `47a8910`), `0002` (Lucas Peters's
  indexer alignment fix, `b8ae0c7`) and `0004` (ours: the opt-in `TF_SEED_RANDOM` / `TF_TOP_K_MAX` settings). Our old `0003`
  (`TF_RDMA_GID`) is not needed: Mia's `0001` has the same switch as `TF_DS_RDMA_GID`.

Built CPU-only on a fifth Spark: zig 0.17.0, nvcc 13.3 in `nvcr.io/nvidia/pytorch:26.07-py3`, `-Dsm=121`
([`launch/build.sh`](launch/build.sh), [`launch/BUILD_INFO.txt`](launch/BUILD_INFO.txt)).

**Weights.** The 1214 checkpoint itself. Each rank gets one weight file written by the engine's `tf-dsv41-rank-cache`
(`--parity`): 74.8 GiB a rank, about 11 minutes each on the head node, in a container capped at 4 GiB of memory, 4 CPUs and
500 MB/s of disk while the vLLM lane kept serving ([`tools/gen_ranks.sh`](tools/gen_ranks.sh)). The Engram tables (shards 47 and 48)
are read from the checkpoint: hardlinks on the head, a local copy on each worker ([`tools/engram_chain.sh`](tools/engram_chain.sh),
[`tools/copy_floor.py`](tools/copy_floor.py): 400 MB/s, refuses to leave less than 40 GiB free). The token map is the 1017 lane's
(1214's `tokenizer.json` and `config.json` are byte-identical to 1017's).

**Kit and template.** The kernel kit of bertholomus's recipe v0.1.1 (`6033ea4`, the same kit Mia's recipe uses). The chat
template is the one the v0.3.5 TensorFold lane served (bertholomus's, written from DeepSeek's reference encoder).

**Served settings** ([`launch/config.env`](launch/config.env); `start_tf1214n.sh` fills in the pool):
- rank 0 = Reddie (API server), ranks 1-3 = Spark4, Asusi, Bluey; both RoCE rails, `TF_DS_RDMA_GID=3`;
- `TF_DS_2D_GU=parity`, `TF_DS_2D_ORDER=0,1,2,3`, 48-row rounds, 16 streams, `TF_DS_SERVED_K=solo`, `--drafts 1`;
- Mia's AI Lab's measured round costs for native weights, `TF_DS_ROUND_MS` (21.5 ms at one row up to 179.1 at 48) and
  `TF_DS_DRAFT_MS=25`, from their `scripts/config.sh`. The EXL3 lanes' table priced native rows too low;
- pool 16,777,216, context 1,048,576;
- our fleet flags: thinking off by default, `--max-tokens 32768`, alias `glm-5.3-flash`, temperature 1.0 / top_p 1.0 / top_k 20,
  `TF_SEED_RANDOM=1`, `TF_TOP_K_MAX=56`.

The two adapted recipe scripts, [`launch/serve.sh`](launch/serve.sh) and [`launch/node_run.sh`](launch/node_run.sh), are bertholomus's
v0.1.1 `scripts/serve.sh` and `scripts/node_run.sh` with the changes listed in their headers: no separate RDMA kernel image (the
engine's embedded one, as Mia's launch does), the followers' `--pool` from `FOLLOW_FLAGS` only, `/cache` mounted read-only, and a
read-only `preflight` that checks every node's files.

**Where the files live.** Reddie and Bluey read their weight file from local disk; Asusi and Spark4 read theirs from Reddie over
NFS, at start only ([`tools/stage_workers.sh`](tools/stage_workers.sh)).

## Results (2026-12-14, our four Sparks, both rails)

Full bench with the same prompt set v1 and tool as every lane in this repo (temperature 0, thinking off, streaming, C streams
released together, tokens from the server's usage block), started 19:54 UTC on the fresh start. Raw output:
[`results/report.md`](results/report.md), [`results/bench-tf1214n.md`](results/bench-tf1214n.md), [`results/bench-tf1214n.json`](results/bench-tf1214n.json),
[`results/bench.txt`](results/bench.txt).

**Read this first: three cells stalled.** During the bench another client on the fleet endpoint sent three prompts of about
92K tokens ([`results/long_prompts_during_bench.txt`](results/long_prompts_during_bench.txt)). This engine has no chunked prefill:
while a long prompt is read, every other stream waits. Three cells were caught and took 36.6 to 43.2 s instead of about 2 s:
format at C1, the counting ceiling at C1 and coding at C2. **The headline numbers below are as measured, stalls included.**
Without the stalled format cell, the C1 mean is 68.9 tok/s (the mean of the other seven categories); that number is shown for
reference only. The same pause happens in real use whenever a long prompt arrives.

**Against the other lanes** (all from this repo's own runs):

| measured on our four Sparks | **this lane** (1214 native, TensorFold) | vLLM, 1214 native ([`boot1214g`](../../../runs/2026-12-14-1214/README.md)) | TensorFold v0.3.5, 1017 EXL3 4.0 bpw ([run](../2026-10-26-1017-tensorfold-v035-4bpw/README.md)) |
|---|---|---|---|
| aggregate tok/s at C1, 8-category mean | **60.7** (68.9 without the stalled cell) | 49.5 | 97.2 |
| per-stream tok/s at C1, 8-category mean | **68.2** | 55.4 | 110.4 |
| per-stream tok/s at C1, coding | **127.5** (116.3 aggregate) | 78.8 | 143.7 |
| aggregate tok/s at C6 | **177.9** | 177.0 | 195.5 |
| cold prefill, 93,335 tokens | **31.5 s (2,960 tok/s)** | 40.9 s (2,280 tok/s) | 36.6 s (2,550 tok/s) |
| a short reply while a long prompt is read | waits for the whole read | not measured | 1.85-2.46 s |
| KV pool | 16,777,216 positions, 1M per request | 1,460,652 tokens at 300K | 29,360,128 positions |

On the same 1214 weights, this lane is ahead of vLLM at one stream (+22% aggregate as measured, +62% on coding per stream),
level at six, and reads a 93K prompt 9.4 s sooner. The 1017 EXL3 4.0 bpw lane is still faster on throughput; our own 1214 EXL3
pack is the next step (below).

**Aggregate throughput, tok/s across all streams** (mean of the 8 categories, the counting ceiling excluded):

| C | aggregate tok/s | per-stream tok/s | mean TTFT (s) |
|---|---|---|---|
| C1 | **60.7** | 68.2 | 0.25 |
| C2 | 100.1 (coding cell stalled) | 59.5 | 0.31 |
| C3 | 137.0 | 54.7 | 0.43 |
| C4 | 161.1 | 49.2 | 0.53 |
| C5 | 174.9 | 43.2 | 0.68 |
| C6 | 177.9 | 36.5 | 0.75 |

**One stream (C1) by category:**

| category | aggregate tok/s | per-stream tok/s after the first token | vLLM 1214, per stream | TF 1017 EXL3 4.0 bpw, per stream |
|---|---|---|---|---|
| coding | 116.3 | **127.5** | 78.8 | 143.7 |
| JSON | 82.5 | **99.3** | 61.3 | 115.1 |
| math | 69.1 | **77.5** | 72.3 | 129.4 |
| reasoning | 60.8 | **67.0** | 54.7 | 110.3 |
| summary | 54.2 | **65.9** | 36.6 | 79.7 |
| narrative | 52.1 | **54.8** | 24.4 | 72.2 |
| prose | 47.5 | **51.0** | 30.8 | 84.4 |
| format (tables) | 2.9 (stalled) | 2.9 (stalled) | 84.3 | 148.3 |
| counting ceiling | 5.6 (stalled) | 5.6 (stalled) | 88.9 | 169.1 |

At C2 and above the format cells ran normally: 104.0 tok/s per stream at C2 and 47.0 at C6. Every cell at every C is in
[`results/report.md`](results/report.md).

**Cold prefill** (unique prompt, 1-token reply; TTFT is the whole prefill):

| prompt tokens | TTFT (s) | prefill tok/s | vLLM 1214 tok/s | TF 1017 EXL3 4.0 bpw tok/s |
|---|---|---|---|---|
| 2,950 | 1.27 | 2,314 | 1,982 | 1,724 |
| 11,592 | 3.86 | **3,005** | 2,310 | 2,393 |
| 46,810 | 18.44 | 2,538 | 2,272 | 2,572 |
| 93,335 | 31.53 | **2,960** | 2,280 | 2,550 |

**Boot checks** ([`tools/checks_tf1214n.py`](tools/checks_tf1214n.py), [`results/boot_checks.txt`](results/boot_checks.txt)), all pass:

| check | result |
|---|---|
| count 1 to 100 | correct, 118.8 tok/s, TTFT 0.17 s |
| code | parses, 88.3 tok/s |
| tool call | 2 calls, arguments are JSON objects; the round trip with the tool results answers in text |
| alias `glm-5.3-flash` | answers |
| long prefill with a needle | 87,906 prompt tokens, TTFT 28.9 s (3,037 tok/s), needle found |

## Limits

- **No chunked prefill.** A long prompt pauses every other stream until it is read (about 31 s for 93K tokens). The v0.3.5
  engine reads prompts in pieces; `5940208` does not.
- **No structured output**: `response_format` with a JSON schema and `tool_choice: "required"` are not in this engine.
- **No video input** (the video part of Mia's `0002` is not applied). Image input has not been checked on this lane yet.
- **Stock weights, not abliterated.** The TensorFold lane before it served 1017 with the Keys overlay; refusals can come back.
- **Workers load over NFS.** Asusi and Spark4 read their 74.8 GiB weight file from Reddie at start, so a slow start there is NFS,
  not a hang. Spark4 has about 40 GiB of disk left.
- The round-cost table is Mia's AI Lab's, measured on their cluster. A wrong table costs speed, not output.
- Not run yet on this lane: the 69-scenario eval, the image check, thinking on request, needles past 88K tokens.

## Next step

Our own EXL3 4.0 bpw quantization of 1214, due 2026-12-15, on the v0.3.5 engine. We expect it to bring back the 1017 EXL3
lane's speed and its chunked prefill. Until then this lane is the default.

## Rollback

The container is named `tp4-lane`, the same as the 1017 TensorFold lane, so either stop script removes either lane. On Reddie:

```bash
# back to vLLM 1214 (its prelaunch refuses while tp4-lane runs, so stop first)
bash /var/tmp/tf1214n/stop_tf1214n.sh && sudo bash /root/restore_1214.sh 1214g
# back to the TensorFold 1017 lane (recipe v0.3.5, EXL3 4.0 bpw, Keys overlay)
bash /var/tmp/tf1214n/stop_tf1214n.sh && bash /var/tmp/tf4/start_fleet_v035_ablit.sh 29360128
```

`restore_1214.sh` is in [`../2026-12-14-1214/tools/`](../../../runs/2026-12-14-1214/tools/).

## Reproduce

Everything below ran on Reddie as the node user, under `/var/tmp/tf1214n` on every node (the scripts use that path).

1. **Engine:** clone, check out `5940208` and apply the seven patches as in [`patches/README.md`](patches/README.md); build with
   [`launch/build.sh`](launch/build.sh) inside `nvcr.io/nvidia/pytorch:26.07-py3` with zig 0.17.0 at `/zig` and the source at
   `/work/engine` (no GPU needed). Put `tensorfold-native` (from `zig-out/native/bin`), `tf-dsv41-lanes`, `tf-dsv41-rank-cache` and
   `tf-dsv41-engram-check` in `engine-bin/`. Our build's SHA-256:
   ```
   d9e0bd46cec111eb70d688781ecf8d1720c1df716e1bd39185814d98cfe01b35  tensorfold-native
   c430e746b7b95ecb65a54fead82d024f51d321359f35e55de00f1cc00c624887  tf-dsv41-lanes
   f9f2e14012d447deceb2406d79527f80f7c60c37cd531f64ee97e4de78cfe854  tf-dsv41-rank-cache
   270ba28844f8984213e60fea2b7d39bdd1f6943ad3b87a993efbed5d29755221  tf-dsv41-engram-check
   ```
2. **Kit:** `kit/` from bertholomus's recipe at v0.1.1 (`6033ea4`). **Template:** the chat template of the v0.3.5 lane in the model folder.
3. **Per-rank weight files and token map:** [`tools/gen_ranks.sh`](tools/gen_ranks.sh) (about 45 minutes for all four).
4. **Engram tables:** [`tools/engram_chain.sh`](tools/engram_chain.sh), one worker at a time.
5. **Workers:** [`tools/stage_workers.sh`](tools/stage_workers.sh) copies the engine and kit, links the model folder and places each weight file.
6. **Serve:** [`launch/config.env`](launch/config.env), [`launch/serve.sh`](launch/serve.sh) and [`launch/node_run.sh`](launch/node_run.sh) (at
   `recipe/scripts/` on the nodes), then `bash start_tf1214n.sh 16777216` ([`launch/start_tf1214n.sh`](launch/start_tf1214n.sh)). It
   refuses while vLLM runs or a node has under 100 GiB available, runs the preflight, adds the rail-2 addresses, starts ranks 3, 2, 1
   then 0, and waits for a 4-token chat. `start_tf1214n.sh print 16777216` prints what each node runs
   ([`launch/print_launch_16777216.txt`](launch/print_launch_16777216.txt)); the real start's output is
   [`launch/start_1214n_console.log`](launch/start_1214n_console.log). Stop: [`launch/stop_tf1214n.sh`](launch/stop_tf1214n.sh).
7. **Checks:** `python3 tools/checks_tf1214n.py` (add `--skip-long` to leave out the 88K prefill, which pauses other streams).

A smaller pool if memory is tight: `start_tf1214n.sh 12582912` (12 full 1M streams, about 3.5 GiB more free per node). The scripts are
kept exactly as they ran; their "staged, not run" header lines were written before the start.

## Files

- `launch/`: `config.env`, `start_tf1214n.sh`, `stop_tf1214n.sh`, `serve.sh` and `node_run.sh` (adapted from bertholomus's recipe
  v0.1.1), `build.sh`, `BUILD_INFO.txt`, `print_launch_16777216.txt` (dry run), `start_1214n_console.log` (the start)
- `patches/`: our `0001`, `0002`, `0004` and the full apply order with Mia's AI Lab's four patches by reference
- `tools/`: `checks_tf1214n.py`, `gen_ranks.sh`, `engram_chain.sh`, `copy_floor.py`, `stage_workers.sh`
- `results/`: the bench (`report.md`, `bench-tf1214n.md`, `bench-tf1214n.json`, `bench.txt`), `boot_checks.txt`,
  `long_prompts_during_bench.txt`

Credits for this lane are in [CREDITS.md](../../../CREDITS.md).
