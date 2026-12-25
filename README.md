# DeepSeek-V4.1-Flash-1214 on 4x NVIDIA DGX Spark (ds41-fast TP4)

> **The default engine here is [ds41-fast](https://github.com/knapcio/ds41-fast) by [knapcio](https://github.com/knapcio)
> ([@majewskizby](https://x.com/majewskizby)), MIT.** The engine is their work. We add a few patches, an uncensored weights overlay by
> [Keys (drowzeys)](https://huggingface.co/drowzeys), launch files and our own measurements. Please star the upstream repo.

This repo is how we serve DeepSeek-V4.1-Flash-1214 on four DGX Sparks (GB10) as one OpenAI-compatible endpoint, with up to 1M tokens of
context per request. Each **lane** is a complete, reproducible way to serve the model: an engine, weights, launch scripts and measured
results, all in one run folder. The default is ds41-fast on DeepSeek's own FP8 / FP4 weights plus the Keys 1214 `wo_b` overlay. Our
earlier TensorFold lanes stay as rollbacks. Everything older is in [`archive/`](archive/).

## Current lanes

| lane | status | engine | weights | port | model ids | start / stop (on the head node) | run folder |
|---|---|---|---|---|---|---|---|
| **ds41-fast v0.19.0 TP4, 1214 uncensored (`p4b2`)** | **DEFAULT** (fleet `:8000` since 2026-12-25) | [ds41-fast](https://github.com/knapcio/ds41-fast) v0.19.0 (`8dfa6e0`) + 4 patches | DeepSeek-V4.1-Flash-1214 native FP8 / MXFP4 + Keys 1214 overlay on `layers.10-35.attn.wo_b` | 8000 | `deepseek-v4.1-flash`, `glm-5.3-flash`, `DeepSeek-V4.1-Flash-1214`, `deepseek-v4.1-flash-1214` | `bash start.sh` / `bash stop.sh` | [runs/2026-12-25-1214-ds41-fast-v0190-keys-uncensored](runs/2026-12-25-1214-ds41-fast-v0190-keys-uncensored/README.md) |
| ds41-fast v0.11.0 TP4, 1214 uncensored | rollback (was the default 2026-12-21 to 2026-12-25) | [ds41-fast](https://github.com/knapcio/ds41-fast) v0.11.0 (`07845c2`) + 3 patches | DeepSeek-V4.1-Flash-1214 native FP8 / FP4 + Keys 1214 overlay on `layers.10-35.attn.wo_b` | 8000 | `deepseek-v4.1-flash`, `glm-5.3-flash`, `DeepSeek-V4.1-Flash-1214` | `bash start.sh` / `bash stop.sh` | [runs/2026-12-21-1214-ds41-fast-keys-uncensored](runs/2026-12-21-1214-ds41-fast-keys-uncensored/README.md) |
| TensorFold TP4, 1214 EXL3 uncensored (`exl1214k`) | rollback (was the default 2026-12-15 to 2026-12-21; KV pool 32,505,856) | the same `tf1214p` build | [our DeepSeek-V4.1-Flash-1214 EXL3 4.0 bpw pack](https://huggingface.co/Tech2wild/DeepSeek-V4.1-Flash-1214-EXL3-4.0bpw) + Keys 1214 overlay on `layers.10-35.attn.wo_b`, re-quantized to EXL3 | 8000 | `deepseek-v4.1-flash`, `glm-5.3-flash`, `DeepSeek-V4.1-Flash-1214` | `bash <EXL_LANE_DIR>/start_exl1214k.sh 16777216` / `bash <EXL_LANE_DIR>/stop_exl1214k.sh` | [runs/2026-12-15-1214-exl3-keys-uncensored](runs/2026-12-15-1214-exl3-keys-uncensored/README.md) |
| TensorFold TP4, 1214 uncensored (`tf1214k`) | second rollback (`exl1214k`'s engine, ids and port) | TensorFold `5940208` + 28 patches (`tf1214p`) | DeepSeek-V4.1-Flash-1214 native FP8 / MXFP4 + Keys 1214 overlay on `layers.10-35.attn.wo_b` | 8000 | the same three | `bash <LANE_DIR>/start_tf1214k.sh 16777216` / `bash <LANE_DIR>/stop_tf1214k.sh` | [runs/2026-12-15-1214-tensorfold-keys-uncensored](runs/2026-12-15-1214-tensorfold-keys-uncensored/README.md) |
| TensorFold TP4, 1214 stock (`tf1214p`) | stock rollback (same engine, ids and port) | the same `tf1214p` build | DeepSeek-V4.1-Flash-1214 native FP8 / MXFP4, stock | 8000 | the same three | `bash <LANE_DIR>/start_tf1214p.sh 16777216` / `bash <LANE_DIR>/stop_tf1214p.sh` | [runs/2026-12-15-1214-tensorfold-keys-uncensored](runs/2026-12-15-1214-tensorfold-keys-uncensored/README.md) (`launch/config.env`) |
| vLLM TP4, 1214 stock | fallback (slower; different stack) | vLLM `dsv41-feat` + our patch set (1017g settings) | DeepSeek-V4.1-Flash-1214 native, stock | 8000 | `deepseek-v4.1-flash`, `glm-5.3-flash` | stop TensorFold first, then as root `bash <ROOT_DIR>/restore_1214.sh 1214g` | [runs/2026-12-14-1214](runs/2026-12-14-1214/README.md) |

Only one lane serves at a time: they share the four Sparks and port 8000. `<LANE_DIR>` and `<EXL_LANE_DIR>` are where you put the run
folders' `launch/` files on the head node (ours: `/var/tmp/tf1214p` and `/var/tmp/exl1214k`). Node addresses and users in the configs are
placeholders.

**ds41-fast v0.19.0 (`p4b2`) against v0.11.0 and the earlier EXL3 default** (2026-12-25, same prompts and method as below; [full results](runs/2026-12-25-1214-ds41-fast-v0190-keys-uncensored/README.md#headline-results-2026-12-25-4x-dgx-spark-gb10-100-native-fp8mxfp4)):

| | ds41-fast v0.19.0 (`p4b2`, default) | ds41-fast v0.11.0 (rollback) | TensorFold EXL3 uncensored (`exl1214k`) |
|---|---|---|---|
| aggregate tok/s, 1 / 2 / 4 / 6 users | **108.3 / 170.9 / 271.6 / 338.4** | 102.2 / 155.7 / 251.3 / 322.0 | 94.7 / 131.7 / 174.0 / 194.0 |
| per-stream tok/s, 1 user | **121.3** | 114.3 | 108.7 |
| mean time to first token, 1 / 6 users | **0.13 / 0.23 s** | 0.14 / 0.27 s | 0.19 / 0.75 s |
| cold prefill, 93,335 tokens | **15,660 tok/s** (5.96 s) | 11,721 tok/s (7.96 s) | 2,755 tok/s (33.88 s) |
| 103,443-token needle test | **7.79 s** (live `:8000`) | 12.17 s | — |

**The earlier lanes.** Measured (2026-12-14 / 2026-12-15, our four Sparks; prompt set v1, the 8 real-prompt categories, temperature 0, thinking off; details
in the run folders):

| | TensorFold EXL3 uncensored (`exl1214k`) | TensorFold native uncensored (`tf1214k`) | vLLM 1214 |
|---|---|---|---|
| aggregate tok/s, 1 / 2 / 4 / 6 users | **94.7 / 131.7 / 174.0 / 194.0** | 85.1 / 105.8 / 149.9 / 163.6 | 49.5 / 85.2 / 136.7 / 177.0 |
| per-stream tok/s, 1 user | **108.7** | 97.4 | 55.4 |
| mean time to first token, 1 / 6 users | 0.19 / 0.75 s | 0.21 / 0.89 s | 0.29 / 0.46 s |
| cold prefill, 11,592 / 93,335 tokens | 2,655 / 2,755 tok/s | **3,113 / 3,003 tok/s** | 2,310 / 2,280 tok/s |
| context per request | 1,048,576 | 1,048,576 | 300,000 |
| KV pool, max measured ([2026-12-15](runs/2026-12-15-1214-kv-max/README.md); 16 x 1M = 16,777,216) | **32,505,856 positions** | 27,262,976 positions | 1,460,652 tokens |
| structured output (`json_schema`, `tool_choice` required) | yes | yes | no |

The full C1-C6 tables, the other prefill sizes and the cells that overlapped outside traffic are in the
[EXL3 run folder](runs/2026-12-15-1214-exl3-keys-uncensored/README.md#results-2026-12-15-our-four-sparks).
The KV pool row is the largest pool each lane served with at least 6.0 GiB of MemAvailable left on every node through the
same load test (13 checks, the refusal probe, 16 chats at once, 0 errors); still 16 chats at once with 1M context each, and the
positions past 16 x 1M keep finished conversations' state so they resume without re-reading the prompt
([run folder](runs/2026-12-15-1214-kv-max/README.md)). The throughput rows were measured at 16,777,216. Stock `tf1214p` runs the
same engine on the same native weights as `tf1214k` (only `wo_b` values differ).

## Quick start: ds41-fast (the default)

Build ds41-fast v0.19.0 (`8dfa6e0`) with our four patches + launcher hook patch, reuse the Keys 1214 native FP8/MXFP4 pack, then `bash start.sh`.
The commands are in the [v0.19.0 run folder](runs/2026-12-25-1214-ds41-fast-v0190-keys-uncensored/README.md#reproduce) (and the previous v0.11.0
rollback in [runs/2026-12-21-1214-ds41-fast-keys-uncensored](runs/2026-12-21-1214-ds41-fast-keys-uncensored/README.md#reproduce)). For the
engine's own guide and its newest version, go to [knapcio/ds41-fast](https://github.com/knapcio/ds41-fast).

## Quick start: the TensorFold rollback lanes

1. **Hardware and network:** four DGX Sparks on a ConnectX-7 RoCE fabric (both rails), RoCE v2 GID index 3 on ours, about 100 GiB of free
   memory per node and about 80 GB of disk per node for its weight file (the head holds all four if the others read over NFS).
2. **Inputs** (once): the 1214 checkpoint on the head; the Engram tables (shards 47 and 48) on every node; one per-rank weight file each,
   written by the engine's `tf-dsv41-rank-cache --parity`; the token map; bertholomus's recipe v0.1.1 kernel kit. Scripts:
   [`archive/runs/2026-12-14-1214-tensorfold-native/tools/`](archive/runs/2026-12-14-1214-tensorfold-native/tools/) (`gen_ranks.sh`,
   `engram_chain.sh`, `stage_workers.sh`), steps in its [README](archive/runs/2026-12-14-1214-tensorfold-native/README.md#reproduce).
3. **Engine:** build `tf1214p` (TensorFold `5940208` + the patches listed in the
   [run folder](runs/2026-12-15-1214-tensorfold-keys-uncensored/README.md#engine-tf1214p)), CPU-only, in `nvcr.io/nvidia/pytorch:26.07-py3`.
4. **Stock first:** fill in `launch/config.env`, then `bash start_tf1214p.sh 16777216` and `python3 tools/checks_tf1214n.py`.
5. **Uncensored:** accept the agreement on the Keys
   [Hugging Face page](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo), download the sidecar, build and verify
   the patched weight files with `tools/keys1214_tf_patch.py` (never in place), then `bash stop_tf1214p.sh && bash start_tf1214k.sh 16777216`.
6. **EXL3 (the first rollback):** download [our 1214 EXL3 4.0 bpw pack](https://huggingface.co/Tech2wild/DeepSeek-V4.1-Flash-1214-EXL3-4.0bpw),
   apply the four TensorFold pack fixes, re-quantize the Keys sidecar's `wo_b` to EXL3 with ExLlamaV3, write it into copies of the EXL3
   weight files and verify them byte for byte, then `bash <EXL_LANE_DIR>/swap_to_exl1214k.sh`.

Each run folder's README has every command in order: steps 1-5 in the
[`tf1214k` folder](runs/2026-12-15-1214-tensorfold-keys-uncensored/README.md#reproduce), step 6 in the
[EXL3 folder](runs/2026-12-15-1214-exl3-keys-uncensored/README.md#reproduce).

## Switch and rollback

ds41-fast to EXL3: `bash <DS41_LANE_DIR>/stop.sh`, wait until all four nodes have their memory back, then
`bash <EXL_LANE_DIR>/start_exl1214k.sh 32505856`. The other way: `bash <EXL_LANE_DIR>/stop_exl1214k.sh`, wait again, then
`bash <DS41_LANE_DIR>/start.sh`. The rest of this section is about the TensorFold lanes.

All TensorFold lanes run in a container named `tp4-lane`, so any stop script stops any of them. Each switch takes about 3-5 minutes. On
the head node:

```bash
# EXL3 uncensored -> native uncensored (same engine, ids and port)
bash <EXL_LANE_DIR>/swap_back_tf1214k.sh       # = stop_exl1214k.sh, then start_tf1214k.sh 16777216
# native uncensored -> EXL3 uncensored
bash <EXL_LANE_DIR>/swap_to_exl1214k.sh        # = stop_tf1214k.sh, then start_exl1214k.sh 16777216
# any TensorFold lane -> stock native
bash <EXL_LANE_DIR>/stop_exl1214k.sh && bash <LANE_DIR>/start_tf1214p.sh 16777216
# stock native -> native uncensored
bash <LANE_DIR>/stop_tf1214p.sh && bash <LANE_DIR>/start_tf1214k.sh 16777216
# any TensorFold lane -> vLLM 1214 (its pre-launch check refuses while tp4-lane runs)
bash <LANE_DIR>/stop_tf1214p.sh && sudo bash <ROOT_DIR>/restore_1214.sh 1214g   # as root
```

## Known limits

- **ds41-fast (default):** `top_p` and `top_k` are ignored above temperature 0, answers stop at 32,768 tokens, and the 69-scenario tool
  eval has not been run on it. [All limits](runs/2026-12-21-1214-ds41-fast-keys-uncensored/README.md#known-limits). The points below are about the TensorFold and vLLM lanes.

- **The EXL3 lane reads cold prompts 8-23% slower than the native lanes** (2,755 vs 3,003 tok/s at 93K tokens, 1,874 vs 2,431 at 3K),
  in exchange for higher throughput at every concurrency and about 6 GB more free memory per node.
- **Long prompts slow everyone while they are read.** Resumable prefill (`TF_DS_PREFILL_YIELD`) lets short chats and running streams
  through between 2,048-row chunks (a short chat answered in under 1 s during an 85K read), but the read itself takes about 30-34 s per
  90K tokens. The older `tf1214n` build had no yield at all (other streams froze for the whole read).
- **Structured output** (`response_format` `json_schema`, `tool_choice` required / named) works on `tf1214p`; it did not on `tf1214n`
  or on the vLLM lane.
- No video input. Image input has not been re-checked on the 1214 TensorFold lanes (the EXL3 lane reads DeepSeek's original BF16 vision
  tower).
- Workers read their weight file (75-80 GB) from the head over NFS at start (all three on the EXL3 lane, two on the native lanes), so a
  restart takes a few minutes.
- The uncensored lane answers requests a stock model refuses, including offensive security; the 1017 uncensored lane lost its tool-eval
  points in the safety scenarios. Use the stock lane for agents that act on untrusted content.
- Not yet run on the 1214 TensorFold lanes: the 69-scenario tool eval. The EXL3 lane's six re-encoded modules and its `wo_b` were
  quantized without calibration data (ExLlamaV3's no-Hessian path; measured error in its run folder).

## Credits

The full list with links and licenses is in [CREDITS.md](CREDITS.md); third-party license and notice files are kept verbatim in
[`third_party/`](third_party/).

- **knapcio** ([GitHub](https://github.com/knapcio), [@majewskizby](https://x.com/majewskizby)) **and the ds41-fast contributors:**
  [ds41-fast](https://github.com/knapcio/ds41-fast) (MIT), the engine, server, packer and launcher of the default lane. Their own
  [credits](https://github.com/knapcio/ds41-fast/blob/main/CREDITS.md) list the many projects it builds on.
- **DeepSeek-AI:** DeepSeek-V4.1-Flash and its 1017 and 1214 updates (MIT).
- **turboderp:** [ExLlamaV3](https://github.com/turboderp-org/exllamav3) (MIT), the EXL3 format and quantizer behind our 1214 pack and
  the EXL3 lane's `wo_b` re-quantization; **anoane:** its DeepSeek V4.1 support
  ([#449](https://github.com/turboderp-org/exllamav3/pull/449)). Our pack:
  [Tech2wild/DeepSeek-V4.1-Flash-1214-EXL3-4.0bpw](https://huggingface.co/Tech2wild/DeepSeek-V4.1-Flash-1214-EXL3-4.0bpw) (MIT).
- **drowzeys (Keys):** the 1214 `wo_b` abliteration overlay,
  [keys-DeepSeekv4.1-1214-unleashed-diablo](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo) (MIT). It is gated
  behind a **Responsible Use Agreement**: accept it on Hugging Face before downloading. It is not redistributed here, nor is its EXL3
  re-quantization. Also the earlier 1017 and September overlays behind the archived uncensored lanes, and the 1017 repository's
  `patch_rank_cache_wob.py` / `apply_rank_blobs.py`, which the EXL3 lane runs from the downloaded copy.
- **bertholomus (BertholomusAI, Albert Lee):** the TensorFold DeepSeek-V4.1 TP4 engine (`deepseek-v41-zig-tp4`, `5940208`), the rank-file
  tools, the recipe v0.1.1 kit and the `serve.sh` / `node_run.sh` we adapted ([NOTICE](third_party/bertholomus-tp4-recipe/NOTICE)), the
  Triton-variant fallback, and the v0.3.5 recipe and 1017 EXL3 4.0 bpw pack of our earlier lane, whose pack settings, `serving_1017.py`
  approach and EXL3 round-cost table the EXL3 lane follows.
- **Mia's AI Lab:** the native FP8 / MXFP4 patches and 20 more engine patches (prefill yield, prefill TP4 splits, structured output, DSML
  tool fixes, idle CPU), [MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold)
  at `8ffa67d` (Apache-2.0, referenced, not copied), the measured round costs, and the `0005` idea behind our `0021`. With the authors
  their changelog credits: Hector Isaza, Mauvis Ledford, Hironori Uchikawa, SvangenStudios, BobClawblaw.
- **Ash Hart and the TensorFold contributors:** [TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0).
- **Lucas Peters:** the indexer alignment fix.
- Everyone credited for the archived lanes: LibertAI, Mia-AiLab's EXL3 layout, the vLLM team, FlashInfer,
  b12x RoCEnante (Jason Cook, Luke Alonso), bot-lab-21, WestWaters, Zeuss5 and @NNNtrance (cuda-exl3), SGLang, 0xSero, ecohash-co, and
  the community testers listed in [CREDITS.md](CREDITS.md).

## Archive

[`archive/`](archive/) keeps every earlier lane, run record, patch set, build script, bench result and write-up, moved with history
(`git log --follow` works). [`archive/README.md`](archive/README.md) lists what is there and why each one was retired, and
[`archive/README-before-cleanup.md`](archive/README-before-cleanup.md) is this page as it was before the clean-up (its history is
`README.md`'s).

Other files at the top level: [`bench/`](bench/) (prompt set v1, the C1-C6 bench and the needle test, used by every lane), `LICENSE` (MIT,
our own files), [`CREDITS.md`](CREDITS.md), [`third_party/`](third_party/).
