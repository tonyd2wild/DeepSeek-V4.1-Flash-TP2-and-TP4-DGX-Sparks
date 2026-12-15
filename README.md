# DeepSeek-V4.1-Flash-1214 on 4x NVIDIA DGX Spark (TensorFold TP4)

This repo is how we serve DeepSeek-V4.1-Flash-1214 on four DGX Sparks (GB10) as one OpenAI-compatible endpoint: TensorFold's native
Zig engine, tensor-parallel over the four nodes, reading DeepSeek's own FP8 / MXFP4 weights, with 1M tokens of context per request.
Each **lane** is a complete, reproducible way to serve the model: an engine build, weights, launch scripts and measured results, all in
one run folder. The fleet default is the uncensored lane (stock weights plus the Keys 1214 `wo_b` overlay); the same engine on fully stock
weights is the one-command rollback. Everything older (the 1017 lanes, EXL3 packs, TP2, the vLLM and SGLang eras) is in
[`archive/`](archive/).

## Current lanes

| lane | status | engine | weights | port | model ids | start / stop (on the head node) | run folder |
|---|---|---|---|---|---|---|---|
| **TensorFold TP4, 1214 uncensored** | **DEFAULT** (fleet `:8000` since 2026-12-15) | TensorFold `5940208` + 28 patches (`tf1214p`) | DeepSeek-V4.1-Flash-1214 native FP8 / MXFP4 + Keys 1214 overlay on `layers.10-35.attn.wo_b` | 8000 | `deepseek-v4.1-flash`, `glm-5.3-flash`, `DeepSeek-V4.1-Flash-1214` | `bash <LANE_DIR>/start_tf1214k.sh 16777216` / `bash <LANE_DIR>/stop_tf1214k.sh` | [runs/2026-12-15-1214-tensorfold-keys-uncensored](runs/2026-12-15-1214-tensorfold-keys-uncensored/README.md) |
| TensorFold TP4, 1214 stock | rollback (same engine, ids and port) | the same `tf1214p` build | DeepSeek-V4.1-Flash-1214 native FP8 / MXFP4, stock | 8000 | the same three | `bash <LANE_DIR>/start_tf1214p.sh 16777216` / `bash <LANE_DIR>/stop_tf1214p.sh` | [runs/2026-12-15-1214-tensorfold-keys-uncensored](runs/2026-12-15-1214-tensorfold-keys-uncensored/README.md) (`launch/config.env`) |
| vLLM TP4, 1214 stock | fallback (slower; different stack) | vLLM `dsv41-feat` + our patch set (1017g settings) | DeepSeek-V4.1-Flash-1214 native, stock | 8000 | `deepseek-v4.1-flash`, `glm-5.3-flash` | stop TensorFold first, then as root `bash <ROOT_DIR>/restore_1214.sh 1214g` | [runs/2026-12-14-1214](runs/2026-12-14-1214/README.md) |

Only one lane serves at a time: they share the four Sparks and port 8000. `<LANE_DIR>` is where you put the run folder's `launch/`
files on the head node (ours: `/var/tmp/tf1214p`). Node addresses and users in the configs are placeholders.

Measured (2026-12-14 / 2026-12-15, our four Sparks; details in the run folders):

| | TensorFold 1214 (`tf1214p`, stock or uncensored) | vLLM 1214 |
|---|---|---|
| decode, 1 user: counting / code | 153.4 / 128.2 tok/s | 88.9 / 78.8 tok/s |
| 88K-93K prompt (prefill) | 3,021 tok/s (87.9K in 29.1 s) | 2,280 tok/s (93K in 40.9 s) |
| context per request | 1,048,576 | 300,000 |
| KV pool | 16,777,216 positions | 1,460,652 tokens |
| structured output (`json_schema`, `tool_choice` required) | yes | no |

TensorFold figures are the uncensored lane's boot checks (stock `tf1214p` measured within a few percent of them); vLLM's are from its
bench run. Single stream, thinking off.

## Quick start (4x DGX Spark, TP4)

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

The run folder's README has every command in order.

## Rollback

All TensorFold lanes run in a container named `tp4-lane`, so any stop script stops any of them. On the head node:

```bash
# uncensored -> stock (same engine, ids and port; about 3-5 minutes)
bash <LANE_DIR>/stop_tf1214k.sh && bash <LANE_DIR>/start_tf1214p.sh 16777216
# stock -> uncensored
bash <LANE_DIR>/stop_tf1214p.sh && bash <LANE_DIR>/start_tf1214k.sh 16777216
# any TensorFold lane -> vLLM 1214 (its pre-launch check refuses while tp4-lane runs)
bash <LANE_DIR>/stop_tf1214p.sh && sudo bash <ROOT_DIR>/restore_1214.sh 1214g   # as root
```

## Known limits

- **Long prompts slow everyone while they are read.** Resumable prefill (`TF_DS_PREFILL_YIELD`) lets short chats and running streams
  through between 2,048-row chunks (a short chat answered in under 1 s during an 85K read), but the read itself takes about 30 s per
  90K tokens. The older `tf1214n` build had no yield at all (other streams froze for the whole read).
- **Structured output** (`response_format` `json_schema`, `tool_choice` required / named) works on `tf1214p`; it did not on `tf1214n`
  or on the vLLM lane.
- No video input. Image input has not been re-checked on the 1214 TensorFold lanes.
- Two workers read their ~80 GB weight file from the head over NFS at start, so a restart takes a few minutes.
- The uncensored lane answers requests a stock model refuses, including offensive security; the 1017 uncensored lane lost its tool-eval
  points in the safety scenarios. Use the stock lane for agents that act on untrusted content.
- Not yet run on the 1214 TensorFold lanes: the full C1-C6 bench on `tf1214p` (`tf1214m`, the same build without `0021`, measured
  C1 84.6 / C6 160.2) and the 69-scenario tool eval.

## Credits

The full list with links and licenses is in [CREDITS.md](CREDITS.md); third-party license and notice files are kept verbatim in
[`third_party/`](third_party/).

- **DeepSeek-AI:** DeepSeek-V4.1-Flash and its 1017 and 1214 updates (MIT).
- **drowzeys (Keys):** the 1214 `wo_b` abliteration overlay,
  [keys-DeepSeekv4.1-1214-unleashed-diablo](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo) (MIT). It is gated
  behind a **Responsible Use Agreement**: accept it on Hugging Face before downloading. It is not redistributed here. Also the earlier
  1017 and September overlays behind the archived uncensored lanes.
- **bertholomus (BertholomusAI, Albert Lee):** the TensorFold DeepSeek-V4.1 TP4 engine (`deepseek-v41-zig-tp4`, `5940208`), the rank-file
  tools, the recipe v0.1.1 kit and the `serve.sh` / `node_run.sh` we adapted ([NOTICE](third_party/bertholomus-tp4-recipe/NOTICE)), the
  Triton-variant fallback, and the v0.3.5 recipe and EXL3 4.0 bpw pack of our earlier lane.
- **Mia's AI Lab:** the native FP8 / MXFP4 patches and 20 more engine patches (prefill yield, prefill TP4 splits, structured output, DSML
  tool fixes, idle CPU), [MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold)
  at `8ffa67d` (Apache-2.0, referenced, not copied), the measured round costs, and the `0005` idea behind our `0021`. With the authors
  their changelog credits: Hector Isaza, Mauvis Ledford, Hironori Uchikawa, SvangenStudios, BobClawblaw.
- **Ash Hart and the TensorFold contributors:** [TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0).
- **Lucas Peters:** the indexer alignment fix.
- Everyone credited for the archived lanes: LibertAI, Mia-AiLab's EXL3 layout, turboderp (ExLlamaV3), the vLLM team, FlashInfer,
  b12x RoCEnante (Jason Cook, Luke Alonso), bot-lab-21, WestWaters, Zeuss5 and @NNNtrance (cuda-exl3), SGLang, 0xSero, ecohash-co, and
  the community testers listed in [CREDITS.md](CREDITS.md).

## Archive

[`archive/`](archive/) keeps every earlier lane, run record, patch set, build script, bench result and write-up, moved with history
(`git log --follow` works). [`archive/README.md`](archive/README.md) lists what is there and why each one was retired, and
[`archive/README-before-cleanup.md`](archive/README-before-cleanup.md) is this page as it was before the clean-up (its history is
`README.md`'s).

Other files at the top level: [`bench/`](bench/) (prompt set v1, the C1-C6 bench and the needle test, used by every lane), `LICENSE` (MIT,
our own files), [`CREDITS.md`](CREDITS.md), [`third_party/`](third_party/).
