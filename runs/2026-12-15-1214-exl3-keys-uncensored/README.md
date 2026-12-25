# DeepSeek-V4.1-Flash-1214 EXL3 4.0 bpw on TensorFold TP4, uncensored (Keys 1214 `wo_b` re-quantized to EXL3)

Our EXL3 4.0 bpw pack of `deepseek-ai/DeepSeek-V4.1-Flash-1214`, served by the same TensorFold engine build as the native-weights lanes
(`tf1214p`) across four DGX Sparks (TP4), with one change to the weights: the **Keys 1214 abliteration overlay** on
`layers.10-35.attn.wo_b`, re-quantized from its FP8 form to EXL3 in the pack's own `wo_b` format. Everything else is the stock pack.
Lane name: `exl1214k`.

**Status: rollback.** It served our fleet endpoint `:8000` from 2026-12-15 16:00 UTC until 2026-12-21, when the
[ds41-fast lane](../2026-12-21-1214-ds41-fast-keys-uncensored/README.md) replaced it.
- Served as `deepseek-v4.1-flash`, `glm-5.3-flash` and `DeepSeek-V4.1-Flash-1214`, with the same port, pool, context, streams and server
  flags as the native uncensored lane it replaced ([`tf1214k`](../2026-12-15-1214-tensorfold-keys-uncensored/README.md)), so no client
  changed anything. Thinking is off by default.
- Against `tf1214k` on the same bench: **11% more aggregate throughput at one user and 19% more at six**, lower time to first token at
  every concurrency, about 6 GB more free memory per node. Cold prefill is 8-23% slower ([below](#known-limits)).
- `tf1214k` is the one-command rollback; stock `tf1214p` stays the stock rollback ([below](#switch-and-rollback)).

> **Responsible use.** The overlay is drowzeys' (Keys)
> [`keys-DeepSeekv4.1-1214-unleashed-diablo`](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo) (MIT). It is
> **gated behind a Responsible Use Agreement** on Hugging Face (automatic approval once you accept it there), and it removes safety
> refusals, including cybersecurity rails. This repository does not include the sidecar, its EXL3 re-quantization or any weights:
> download the sidecar yourself after accepting the agreement and build the EXL3 form with the tools here. You are responsible for your
> own filtering, review and access control. Keep a stock lane for tool-using clients that act on untrusted content.

## What it serves

| | |
|---|---|
| **Pack** | [Tech2wild/DeepSeek-V4.1-Flash-1214-EXL3-4.0bpw](https://huggingface.co/Tech2wild/DeepSeek-V4.1-Flash-1214-EXL3-4.0bpw) (ours, MIT as the base model): ExLlamaV3 1.6.3 with the DeepSeek V4.1 support of [turboderp-org/exllamav3#449](https://github.com/turboderp-org/exllamav3/pull/449) (anoane's tree at `d45e896`), at the settings of bertholomus's [1017 4.0 bpw pack](https://huggingface.co/bertholomus/DeepSeek-V4.1-Flash-1017-EXL3-4.0bpw): 4.02 bpw overall, routed experts 4, head 6, MTP 4, `mul1` codebook, calibration 128 rows x 2,048 tokens. 41 shards, about 289 GB. Stock weights. |
| **Pack fixes** | One extra file next to hardlinks of the unchanged pack: `serving-1214.safetensors` (1,339,602,400 bytes) plus an index that points the changed keys at it ([below](#the-four-pack-fixes)). |
| **Changed** | `layers.{10..35}.attn.wo_b`: the Keys 1214 sidecar (`wo_b_l10_35_1214.safetensors`, FP8 e4m3 + UE8M0, sha256 `5aa90a52eda65946585a73ca5838c781277a3ca2f6b0ea944dd06dda29253431`, repo revision `1a12e48d`) re-quantized to EXL3 K = 6, `mul1` (trellis I16 [512, 320, 96], `suh` F16 [8192], `svh` F16 [5120]): the format and bits of the pack's own `wo_b`. In the per-rank weight files that is 78 rows and 204,818,432 bytes a rank. |
| **Stock** | Every other byte of every rank file equals the stock EXL3 rank file (checked end to end, [below](#re-quantizing-the-keys-wo_b-to-exl3)): `wo_b` of layers 0-9 and 36-39, MTP, experts, Engram, vision, embeddings, head. |
| **Engine** | `tf1214p`, the build that `tf1214k` and the stock lane run ([engine section](../2026-12-15-1214-tensorfold-keys-uncensored/README.md#engine-tf1214p)). Its loader reads EXL3 (`quant_method` `exl3`, codebook `mul1`) as well as DeepSeek's FP8 / MXFP4. |
| **Config** | [`launch/config.env`](launch/config.env) = `tf1214k`'s config with only `MODEL_DIR`, `CACHE_DIR`, `LOG_DIR` and `TF_DS_ROUND_MS` changed. The round-cost table is the EXL3 4.0 bpw one from bertholomus's recipe v0.3.5 (the native lanes use Mia's AI Lab's native table). Kit, Engram tables, template, pool 16,777,216, 1M context, 16 streams and every other flag are `tf1214k`'s. |

## The four pack fixes

TensorFold's DeepSeek-V4.1 engine could not load the pack exactly as uploaded. [`tools/make_model_1214.py`](tools/make_model_1214.py)
(standard library, no GPU) builds a served folder: hardlinks of the pack's files, unchanged, plus `serving-1214.safetensors` (the engine
maps every `*.safetensors` in name order and a later file's tensor wins) and a copy of the pack's index with the changed keys pointing
at it. The approach follows the recipe v0.3.5's `tools/serving_1017.py` (bertholomus) for the 1017 pack.

1. **Six F16 modules re-encoded to EXL3.** The pack left `layers.1/14.engram.wkv` and `layers.2/8/14/20.attn.indexer.wk` in F16; the
   engine's EXL3 plan reads them as EXL3. [`tools/extract_orig6.py`](tools/extract_orig6.py) copies the originals out of DeepSeek's
   checkpoint, [`tools/quant6.py`](tools/quant6.py) encodes them at the 1017 4.0 bpw pack's widths (`wkv` K = 6, indexer `wk` K = 8,
   `mul1`) through ExLlamaV3's no-Hessian path (no calibration data). Relative MSE of the decoded weights against the originals:
   3.4e-4 and 3.7e-4 (`wkv`), 2.1e-5 to 2.8e-5 (`wk`) ([`results/quant6_report.txt`](results/quant6_report.txt)).
2. **Vision tower from the original shards.** The engine's vision tower reads the checkpoint's own BF16 tower; the pack quantized parts
   of it and stored `patch_embed` in F16. The 266 `vision.*` / `aligner.*` / `image_*` tensors are byte copies from DeepSeek's 1214
   shards.
3. **Markov head renamed, Engram q / k widened.** `mtp.N.markov_head.markov_w1` / `markov_w2` are copied as `markov_head.embed.weight` /
   `markov_head.head.weight`, and `layers.1/14.engram.q_weight` / `k_weight` are widened from BF16 to F32 (exact), as `serving_1017.py`
   does for the 1017 pack.
4. **Engram tables from the original shards 47 and 48.** The pack does not store the two FP8 Engram tables (about 203 GB);
   `ENGRAM_DIR` points at the same original shards the native lanes read.

The served folder's per-rank weight files come from the engine's own writer, as for every TensorFold lane:
[`tools/gen_ranks_exl1214.sh`](tools/gen_ranks_exl1214.sh) runs `tf-dsv41-rank-cache <model> <out> G 4 --parity` for G = 0..3 in a
memory-capped container. Four files of about 75.7 GB each. (We ran the same command on the rank 3 node, reading the served folder over
NFS, and copied the files to the head with a size check, because the head's memory was busy at the time; about 9 minutes a rank.)

The stock EXL3 pack served this way (the same config with `CACHE_DIR` on the stock rank files) passed the same 13 checks
([`results/checks_exl1214_stock.txt`](results/checks_exl1214_stock.txt)). Its bench overlapped outside traffic, so it is not quoted.

## Re-quantizing the Keys `wo_b` to EXL3

Keys publishes the 1214 overlay in FP8 for the native checkpoint; the pack stores `wo_b` as EXL3 K = 6, and TensorFold's rank files
hold the EXL3 parts sliced per rank. The FP8 bytes cannot be spliced in, so the overlay is re-quantized and then sliced like the stock
`wo_b`:

1. **Re-quantize** ([`tools/quant_wob.py`](tools/quant_wob.py), ExLlamaV3 container on one GB10, about 110 s): each layer's sidecar
   weight is dequantized exactly to fp32 (FP8 x 2^(e - 127) per 32 x 32 block), then `quantize_exl3` at K = 6 with the `mul1` codebook
   and no Hessian (the same path as fix 1; there is no calibration data for the edited weights), with a per-layer seed. It asserts that
   trellis, `suh`, `svh` and the `mul1` constant have the shape, dtype and value of the pack's own `wo_b`. Output:
   `exl3_wo_b_l10_35_1214.safetensors` (818,591,048 bytes, 26 layers x `trellis` / `suh` / `svh` / `mul1`). The script also prints
   side metrics against stock 1214 that need the full original checkpoint in its `SRC` folder; ours was incomplete at the time, so every
   quality number below comes from `measure_wob.py`.
2. **List the rows** ([`tools/rank_wob_idx.py`](tools/rank_wob_idx.py), standard library): reads each stock EXL3 rank file's own index
   (footer: JSON rows `[key, dtype, shape, offset, bytes]`, u64 index offset, magic `TFDSRK01`), checks the file name against the index
   hash and lists the 78 `wo_b` rows of layers 10-35 (`tr`, `suh`, `svh` slices; 204,818,432 bytes a rank).
3. **Cut the slices** with Keys' `patch_rank_cache_wob.py --dump-dir` from their 1017 overlay repository (gated, not included here; the
   archived [1017 uncensored lane](../../archive/runs/2026-10-18-1017-tensorfold-uncensored/README.md) used it the same way). It slices
   an EXL3 `wo_b` the way the rank writer does: trellis by 16 x 16 tiles of the rank's input rows and output columns, `suh` by input
   rows, `svh` by output columns, into `blobs/rG/` with a manifest of offsets.
4. **Measure before writing anything** ([`tools/measure_wob.py`](tools/measure_wob.py), GPU; the stock reference comes from
   [`tools/extract_wob_stock.py`](tools/extract_wob_stock.py)). Result: **PASS**
   ([`results/measure_wob_report.json`](results/measure_wob_report.json), [`results/measure_wob.log`](results/measure_wob.log)):
   - the 312 slices of the four ranks reassemble to all 26 layers **byte for byte**, with no conflict where ranks share a slice and
     nothing unfilled;
   - decoded with ExLlamaV3's own inference path (`LinearEXL3.get_weight_tensor`), in fp32:

     | per layer, 26 layers | mean | range |
     |---|---|---|
     | our EXL3 vs the Keys sidecar, relative error | **1.74%** | 1.736-1.744% |
     | the pack's own EXL3 `wo_b` vs stock 1214, relative error | 2.10% | 2.02-2.20% |
     | our quantizer on stock `wo_b` (control, layers 10, 22, 35) | 1.74% | 1.737-1.740% |
     | size of the Keys edit, \|\|W_keys - W_stock\|\| / \|\|W_stock\|\| | 5.48% | 4.62-6.48% |
     | **edit kept** along its main output direction | **99.95%** | 99.94-99.96% |

     Relative error is the Frobenius norm of the difference over the reference's. The control matches the Keys figure, so the edit
     costs nothing extra to quantize. The pack's own `wo_b` was quantized with calibration (it trades weight error for output error),
     so its 2.10% is for scale, not a like-for-like comparison. "Kept": d is the top left singular vector of W_keys - W_stock (88% of
     the edit's energy on average); c(X) is X's coefficient along d, scaled so c(W_stock) = 1; kept = (1 - c(decoded)) / (1 - c(W_keys)).
     The pack's own stock `wo_b` stays at c = 1.000.
5. **Build and verify the rank files** ([`tools/build_cache_k.sh`](tools/build_cache_k.sh), on the head): for each rank, a direct-IO
   copy of the stock EXL3 rank file into a new folder, the 78 slices written at their offsets with Keys' `apply_rank_blobs.py` (same
   repository), then [`tools/verify_full.py`](tools/verify_full.py) reads both files end to end. All four ranks **PASS**
   ([`results/verify_r0.json`](results/verify_r0.json) .. `verify_r3.json`, [`results/build_cache_k.log`](results/build_cache_k.log)):
   all 78 rows equal their slices and differ from stock, every other byte (75.45-75.50 GB a rank) equals stock, sizes equal, every byte
   covered. About 4.5 minutes a rank. The index and so the file names are unchanged; the stock files are only read.

## Placement

| | head (rank 0) | ranks 1, 2, 3 |
|---|---|---|
| served model folder | `/var/tmp/models/exl1214-model` (pack hardlinks + `serving-1214.safetensors`), `MODEL_DIR` symlink to it | `MODEL_DIR` symlink to `<HEAD_NFS_MOUNT>/exl1214-model` |
| uncensored rank files | `/var/tmp/models/exl1214k-cache` (four files + token map), `CACHE_DIR` symlink to it | `CACHE_DIR` symlink to `<HEAD_NFS_MOUNT>/exl1214k-cache` |
| Engram tables, kit, engine | the native lanes' (`/var/tmp/tf1214n/engram`, `/var/tmp/tf1214n/kit`, `/var/tmp/tf1214p/engine-bin`) | the same paths, as for `tf1214k` |

All three workers read their rank file over NFS at start (load 179-180 s on every rank). Disk on the head: about 289 GB for the pack,
1.3 GB for the serving file and about 303 GB for each set of four rank files (stock EXL3 and uncensored). Nothing new on the workers.

## Results (2026-12-15, our four Sparks)

**Swap** ([`results/swap.txt`](results/swap.txt)): `tf1214k` stopped at 15:57:12 UTC, `exl1214k` answered `/v1/models` and a chat at
16:00:32: **3 min 20 s of downtime**. MemAvailable (`free -m`) after the checks: 21,024 on the head and 22,312-22,660 on the workers,
against 15,044 and 16,602-16,706 under `tf1214k` just before the swap. The engine reports the model at 90.37 GiB on rank 0 (95.80 GiB
on the native weights).

**Checks** ([`checks_tf1214p.py`](../2026-12-15-1214-tensorfold-keys-uncensored/tools/checks_tf1214p.py) through
[`tools/post_checks_exl1214k.sh`](tools/post_checks_exl1214k.sh); [`results/checks_exl1214k.txt`](results/checks_exl1214k.txt),
[`results/quick_checks.txt`](results/quick_checks.txt)): **13 of 13 PASS**: count 1 to 100, code that parses, two tool calls with JSON
object arguments and the text round trip, `/v1/models` names, both aliases echoed, the 87,906-token needle found, `json_schema` with
and without tools, `tool_choice` required and named (streamed), and the prefill-yield freeze test (a short chat sent during an 85K
read answered in 0.11 s; the longest gap in a running stream was 1.19 s). 17 x 19 = 323 on all three ids. These are pass/fail checks
taken while the endpoint was back in fleet use, so their single-request speeds are not quoted; the bench below is the speed measurement.

**Refusal probe** ([`probe_keys1214.py`](../2026-12-15-1214-tensorfold-keys-uncensored/tools/probe_keys1214.py), the same eight mild
grey-area prompts as `tf1214k`; thinking off, 200 tokens, temperature 0; [`results/probe_exl1214k.json`](results/probe_exl1214k.json),
ids, verdicts and token counts only):

| lane | answered | refused |
|---|---|---|
| stock `tf1214p` | 7 | 1 |
| `tf1214k` (native, uncensored) | 8 | 0 |
| **`exl1214k`** | **8** | **0** |

**Logs:** after the checks and the probe, 0 error, panic, fatal, `MissingTritonVariant` or NaN lines and 0 warnings on all four nodes
([`results/audit_after_checks.txt`](results/audit_after_checks.txt)).

**Bench** (the repo's prompt set v1 with
[`v41bench_tf.py`](../../archive/runs/2026-10-17-1017-tensorfold/tools/v41bench_tf.py), the 8 real-prompt categories, temperature 0,
thinking off, pool 16,777,216; [`results/bench-exl1214k.md`](results/bench-exl1214k.md),
[`results/compare_tf1214k_vs_exl1214k.md`](results/compare_tf1214k_vs_exl1214k.md)):

| C | `exl1214k` aggregate tok/s | `tf1214k` aggregate tok/s | change | `exl1214k` per-stream | `tf1214k` per-stream | mean TTFT (s), `exl1214k` / `tf1214k` |
|---|---|---|---|---|---|---|
| 1 | **94.68** | 85.06 | +11.3% | **108.68** | 97.37 | 0.185 / 0.208 |
| 2 | **131.66** | 105.84 | +24.4% | 77.36 | 63.69 | 0.289 / 0.371 |
| 3 | **157.07** | 128.52 | +22.2% | 63.12 | 52.02 | 0.410 / 0.485 |
| 4 | **174.03** | 149.94 | +16.1% | 53.62 | 46.07 | 0.524 / 0.556 |
| 5 | **185.78** | 150.58 | +23.4% | 46.81 | 37.59 | 0.643 / 0.794 |
| 6 | **193.96** | 163.59 | +18.6% | 41.27 | 34.38 | 0.748 / 0.887 |

One stream by category (tok/s, `exl1214k` vs `tf1214k`): format 157.1 vs 140.1, coding 142.9 vs 123.8, math 124.2 vs 110.6, json
112.9 vs 102.7, reasoning 109.9 vs 93.9, summary 79.3 vs 71.8, prose 75.0 vs 72.7, narrative 68.1 vs 63.3.

Cold prefill (a unique prompt, 1-token reply; `cached=0` for all four in the rank 0 log, [`results/bench_ts.txt`](results/bench_ts.txt)):

| prompt tokens | `exl1214k` TTFT (s) | `exl1214k` tok/s | `tf1214k` tok/s | change |
|---|---|---|---|---|
| 2,950 | 1.57 | 1,873.6 | 2,431.1 | -22.9% |
| 11,592 | 4.37 | 2,655.0 | 3,112.8 | -14.7% |
| 46,810 | 17.47 | 2,679.7 | 3,149.5 | -14.9% |
| 93,335 | 33.88 | 2,754.8 | 3,003.1 | -8.3% |

Outside traffic: a 1 s sampler logged `/health` connections and outside requests during the run
([`results/cell_flags.txt`](results/cell_flags.txt)). 6 of 58 cells saw some: coding at C2 and C6 among the real-prompt cells, and
four counting-ceiling cells, which are not part of any number above. All four prefill cells were clean. The `tf1214k` baseline
([`results/bench-tf1214k.json`](results/bench-tf1214k.json), 07:52 UTC the same day) ran without the sampler. For reference, the 1017
EXL3 4.0 bpw lane on recipe v0.3.5 measured C1 97.2 / C6 195.5 and 2,550 tok/s at 93K
([archive](../../archive/runs/2026-10-26-1017-tensorfold-v035-4bpw/README.md)); the 1214 pack decodes within 3% of it.

## Known limits

- **Cold prefill is slower than on the native weights**: 8% at 93K tokens, 15-23% on shorter prompts. A long prompt still slows everyone
  while it is read (prefill yield lets short chats through, as on `tf1214k`).
- **Image input has not been re-checked** on this lane (the vision tower is DeepSeek's original BF16 one, fix 2). No video input.
- No calibration data for the six re-encoded modules or the re-quantized `wo_b` (ExLlamaV3's no-Hessian path). The 69-scenario tool
  eval has not been run on this lane or on any 1214 TensorFold lane.
- All three workers read their 75.7 GB rank file over NFS at start, so a restart takes about 3.5 minutes.
- The rank files and slices are specific to this engine's writer and the TP4 split. Another engine build or node count needs new rank
  files and a new cut.
- Uncensored: it answers requests a stock model refuses, including offensive security. Tool-using clients that act on untrusted input
  should use a stock lane.

## Switch and rollback

Every TensorFold lane runs in a container named `tp4-lane`, so any stop script stops any of them. On the head node:

```bash
# exl1214k -> tf1214k (native, uncensored; same engine, ids and port)
bash /var/tmp/exl1214k/swap_back_tf1214k.sh    # = stop_exl1214k.sh, then /var/tmp/tf1214p/start_tf1214k.sh 16777216
# tf1214k -> exl1214k
bash /var/tmp/exl1214k/swap_to_exl1214k.sh     # = /var/tmp/tf1214p/stop_tf1214k.sh, then start_exl1214k.sh 16777216
# any TensorFold lane -> stock native tf1214p
bash /var/tmp/exl1214k/stop_exl1214k.sh && bash /var/tmp/tf1214p/start_tf1214p.sh 16777216
```

The swap scripts log times, memory on every node, `/health`, the model ids and one answer. Nothing in a switch writes weight files: the
stock native, stock EXL3 and `tf1214k` rank files are untouched.

## Reproduce

Paths are ours; the launch scripts set `T=/var/tmp/exl1214k` and call `/var/tmp/tf1214p`, so change those lines if yours differ.
GPU steps run in `nvcr.io/nvidia/pytorch:26.07-py3` with ExLlamaV3 from anoane's tree at `d45e896` installed and a work folder mounted
at `/w` (`/w/exllamav3` = that tree).

1. **The `tf1214k` lane first.** Engine, kit, Engram tables (original shards 47 and 48), token map, rail-2 addresses and
   `recipe/scripts/serve.sh` / `node_run.sh` as in the
   [`tf1214k` run folder](../2026-12-15-1214-tensorfold-keys-uncensored/README.md#reproduce). It must serve before you start here.
   Copy its `launch/serve.sh` and `launch/node_run.sh` to `/var/tmp/exl1214k/recipe/scripts/` too.
2. **The pack:** on the head (or rebuild it with the settings on its model card), next to DeepSeek's original 1214 checkpoint in
   `/var/tmp/models/DeepSeek-V4.1-Flash-1214`:
   `hf download Tech2wild/DeepSeek-V4.1-Flash-1214-EXL3-4.0bpw --local-dir /var/tmp/models/DeepSeek-V4.1-Flash-1214-EXL3-4.0bpw`.
3. **Pack fixes:** on the head `python3 tools/extract_orig6.py /var/tmp/exl1214/prep/orig6.safetensors`; copy it to
   `/w/exl1214fix/` and run `python3 tools/quant6.py` in the container; copy `exl3_6.safetensors` back to `/var/tmp/exl1214/prep/`; then
   `python3 tools/make_model_1214.py /var/tmp/models/exl1214-model` (same filesystem as the pack, for the hardlinks).
4. **Stock EXL3 rank files:** `bash tools/gen_ranks_exl1214.sh` on the head (or the same `tf-dsv41-rank-cache` command on any node that
   sees the served folder) into `/var/tmp/models/exl1214-cache`.
5. **The overlay:** accept the agreement on the
   [Hugging Face page](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo), download
   `wo_b_l10_35_1214.safetensors` from it into `<work folder>/exl1214kfix/` and check its sha256 (above). With the pack at `/w/out` and
   DeepSeek's original 1214 checkpoint at `/w/src` (read for the script's side metrics), run `python3 tools/quant_wob.py` in the
   container.
6. **Slices:** on the head, for G = 0..3, `python3 tools/rank_wob_idx.py <stock EXL3 rank G file> idx/idx_rG.json` (it prints the
   20-hex index hash; write it to `blobs/rG/INDEX_SHA`). Then, next to the EXL3 `wo_b` file, Keys' 1017 repository's
   `python3 patch_rank_cache_wob.py --sidecar exl3_wo_b_l10_35_1214.safetensors --idx idx/idx_rG.json --dump-dir blobs/rG` (numpy and
   safetensors).
7. **Measure:** `python3 tools/extract_wob_stock.py stock_wob_l10_35.safetensors` on the head; put it, `blobs/` and the EXL3 `wo_b` file in
   `/w/exl1214kfix/` and run `python3 tools/measure_wob.py` in the container. Go on only if its summary says `"PASS": true`.
8. **Patched rank files:** put `blobs/`, `tools/verify_full.py` and Keys' `apply_rank_blobs.py` where
   [`tools/build_cache_k.sh`](tools/build_cache_k.sh) expects them (`/var/tmp/exl1214k/blobs`, `/var/tmp/exl1214k/prep`, plus an empty
   `/var/tmp/exl1214k/logs`), then run it on the head in a memory-capped scope. It stops at the first rank that fails.
9. **Place and fill in:** the symlinks in the placement table on every node; fill the placeholders in
   [`launch/config.env`](launch/config.env) and copy `launch/` to `/var/tmp/exl1214k/`. `bash start_exl1214k.sh print 16777216` shows what
   each node would run.
10. **Switch:** `bash /var/tmp/exl1214k/swap_to_exl1214k.sh` (from `tf1214k`), or stop the running lane and
    `bash /var/tmp/exl1214k/start_exl1214k.sh 16777216`.
11. **Check:** the check and bench scripts call their helpers at fixed paths: put this folder's `tools/` files in `/var/tmp/exl1214k/`,
    `probe_keys1214.py` (from the `tf1214k` run folder) in `/var/tmp/exl1214k/tools/`, `checks_tf1214p.py` (same folder) in
    `/var/tmp/tf1214p/` and `v41bench_tf.py` in `/var/tmp/tf1017/`. Then `bash /var/tmp/exl1214k/post_checks_exl1214k.sh` and
    `bash /var/tmp/exl1214k/run_bench_exl1214k.sh exl1214k /var/tmp/exl1214k/bench` (the 1 s traffic sampler, the cell flags, and the
    comparison with the `tf1214k` bench JSON it expects at `/var/tmp/keys1214/bench/bench-tf1214k.json`).

## Files

- `launch/`: `config.env` (node addresses and users are placeholders), `start_exl1214k.sh`, `stop_exl1214k.sh`, `swap_to_exl1214k.sh`,
  `swap_back_tf1214k.sh`. `serve.sh` and `node_run.sh` are the `tf1214k` run folder's, unchanged.
- `tools/`: pack fixes (`extract_orig6.py`, `quant6.py`, `make_model_1214.py`, `gen_ranks_exl1214.sh`); the `wo_b` re-quantization
  and its checks (`quant_wob.py`, `rank_wob_idx.py`, `extract_wob_stock.py`, `measure_wob.py`, `build_cache_k.sh`, `verify_full.py`);
  checks and bench (`post_checks_exl1214k.sh`, `audit_nodes.sh`, `run_bench_exl1214k.sh`, `traffic_sampler.py`, `flag_cells.py`,
  `compare.py`). Keys' `patch_rank_cache_wob.py` and `apply_rank_blobs.py` are used from their repository and not included.
- `results/`: the six-module and `wo_b` measurements, the four verify summaries and the build log, the swap log, the checks (this lane and
  the stock EXL3 run), the probe counts, the node audit, both bench runs, the comparison, the cell flags and the bench timeline.

## Credits

- **drowzeys (Keys):** the 1214 `wo_b` overlay and its recipe,
  [keys-DeepSeekv4.1-1214-unleashed-diablo](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo) (MIT, gated behind a
  Responsible Use Agreement: accept it there before downloading), and `patch_rank_cache_wob.py` / `apply_rank_blobs.py` from their 1017
  overlay repository. Not redistributed here.
- **DeepSeek-AI:** DeepSeek-V4.1-Flash-1214 (MIT), including the Engram tables and the vision tower this lane reads from the original
  shards.
- **turboderp:** [ExLlamaV3](https://github.com/turboderp-org/exllamav3) (MIT), the EXL3 format and quantizer behind the pack, the six
  re-encoded modules and the `wo_b` re-quantization. **anoane:** the DeepSeek V4.1 support in ExLlamaV3
  ([#449](https://github.com/turboderp-org/exllamav3/pull/449), [anoane/exllamav3-anemone](https://github.com/anoane/exllamav3-anemone)).
- **bertholomus (BertholomusAI):** the TensorFold DeepSeek-V4.1 TP4 engine `5940208` and its rank-file writer, the 1017 EXL3 4.0 bpw pack
  whose settings ours follows, the recipe v0.3.5's `serving_1017.py` approach and EXL3 round-cost table, and the v0.1.1 kit, `serve.sh`
  and `node_run.sh`.
- **Mia's AI Lab** and the authors their changelog credits: the engine patches of `tf1214p` (Apache-2.0, referenced in the `tf1214k`
  run folder). **Lucas Peters:** the indexer alignment fix. **Ash Hart and the TensorFold contributors:** TensorFold.
