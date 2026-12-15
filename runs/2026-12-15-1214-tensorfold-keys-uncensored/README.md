# DeepSeek-V4.1-Flash-1214 on TensorFold TP4, uncensored (Keys 1214 `wo_b` overlay): the fleet default

`deepseek-ai/DeepSeek-V4.1-Flash-1214` with its native weights (FP8 dense, MXFP4 routed experts, as DeepSeek published them),
served by TensorFold's native engine across four DGX Sparks (TP4), with one change to the weights: the **Keys 1214
abliteration overlay** on `layers.10-35.attn.wo_b`. Everything else is stock.

**Status: serving our fleet endpoint `:8000` since 2026-12-15 06:37 UTC.**
- Served as `deepseek-v4.1-flash`, `glm-5.3-flash` and `DeepSeek-V4.1-Flash-1214` (the same ids, port, pool and flags as the stock lane it
  replaced), so no client changed anything. Thinking is off by default.
- Context 1,048,576 per request, 16 streams, KV pool 16,777,216 positions.
- The stock lane on the same engine (`tf1214p`) is the one-command rollback ([below](#rollback-to-stock)).

> **Responsible use.** The overlay is drowzeys' (Keys)
> [`keys-DeepSeekv4.1-1214-unleashed-diablo`](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo) (MIT). It is
> **gated behind a Responsible Use Agreement** on Hugging Face (automatic approval once you accept it there), and it removes safety
> refusals, including cybersecurity rails. This repository does not include the sidecar or any weights: download it yourself after
> accepting the agreement. You are responsible for your own filtering, review and access control. Keep a stock lane for agents that
> act on untrusted content.

## What changes and what stays stock

| | |
|---|---|
| **Changed** | `layers.{10..35}.attn.wo_b`: weight (FP8 e4m3, 5120 x 8192) and its UE8M0 scale (32 x 32 blocks, 160 x 256), 26 layers, 52 tensors, from `wo_b_l10_35_1214.safetensors` (1,091,589,280 bytes, sha256 `5aa90a52eda65946585a73ca5838c781277a3ca2f6b0ea944dd06dda29253431`, repo revision `1a12e48d`). Keys' recipe: a rank-1 projection of the Keys 5120-d direction onto stock 1214 `wo_b`, lambda 3.5, k = 1, mean relative change 0.0531. |
| **Stock** | every other tensor: `wo_b` of layers 0-9 and 36-39 (the DSpark draft targets 37-39), all MTP layers, every expert, Engram, vision, embeddings and head; the engine, kit, chat template, token map, Engram tables, model folder and every served setting. |
| **Not used** | the 1017 sidecar (`wo_b_l10_35_1017`; different bytes, Keys says not to use it on 1214), and Keys' dsgb10 `.dsw` scripts (Mia's dsgb10 engine stores `wo_b` differently from TensorFold). |

## How the overlay is applied (TensorFold rank files)

TensorFold does not read the safetensors shards at run time: each node loads one **rank file** (`TF_DS_RANK_CACHE`) that the engine's
`tf-dsv41-rank-cache` writes from the checkpoint. Its format (`zig/src/families/dsv41/rank_cache.zig`): every tensor's bytes back to
back, a JSON index of `[key, dtype, shape, offset, bytes]`, the index's offset (u64) and the magic `TFDSRK01`. The file is named
`rank{G}of4-<first 20 hex of sha256(index)>.bin`. There is no checksum of the tensor bytes.

Native FP8 linears are two entries each, cut by `checkpoint.zig` `readFrom` as plain row-major sub-blocks, no tiling:

```
"<prefix>|(c0, c1)|(r0, r1)|w8"  uint8 [c1-c0, r1-r0]          = weight[c0:c1, r0:r1]
"<prefix>|(c0, c1)|(r0, r1)|s8"  uint8 [(c1-c0)/32, (r1-r0)/32] = scale[c0/32:c1/32, r0/32:r1/32]
```

On four nodes the split is 2D (node G = TP2 rank G % 2 inside column pair G // 2), so each node holds a quarter of each `wo_b`:

| node (rank) | output columns (dim 0) | input rows (dim 1) | per layer: weight / scale bytes |
|---|---|---|---|
| 0 | 0-2560 | 0-4096 | 10,485,760 / 10,240 |
| 1 | 0-2560 | 4096-8192 | 10,485,760 / 10,240 |
| 2 | 2560-5120 | 0-4096 | 10,485,760 / 10,240 |
| 3 | 2560-5120 | 4096-8192 | 10,485,760 / 10,240 |

(This differs from Keys' DSGB10.md, which describes Mia's dsgb10 engine: a 1D split of 2048 input columns, L1-tiled. Do not use those
scripts on TensorFold rank files.)

[`tools/keys1214_tf_patch.py`](tools/keys1214_tf_patch.py) (Python standard library only) does three things:

1. **`prove`**: reads the stock HF `wo_b` weight and scale of every layer from the checkpoint, slices them as above and compares them
   with the stock rank file. Result on all four ranks: **80 of 80 `wo_b` entries equal** (40 layers x weight + scale), and each file
   name equals its index hash ([`results/prove_stock.txt`](results/prove_stock.txt)). So the same slice of the sidecar is exactly what
   `tf-dsv41-rank-cache` would write from a patched checkpoint.
2. **`build`**: streams the stock rank file into a **new** file in a new folder, splicing in the 52 sidecar slices, then fsync and rename.
   The index, the size and so the file name stay the same. The stock file is opened read-only. About 200 s a rank (about 400 MB/s),
   run under `nice`/`ionice` in a 4 GiB memory scope so the serving lane is not squeezed.
3. **`verify`**: re-reads the new file and the stock file: the 52 patched entries must equal the sidecar slices, every other byte must
   equal stock, and the index must match. All four ranks: **PASS** ([`results/build_verify.txt`](results/build_verify.txt)):
   272,896,000 bytes patched per rank, about 42% of them differ from stock (the scales of 25-26 of the 26 layers change too), 0 other
   bytes differ. The rank 3 copy built on its own node has the same sha256 as the one built on the head.

The ext4 disks have no reflink and each rank is a single ~80 GB file, so each patched rank is a full copy (no hardlinks inside a file).
Placement mirrors the stock lane:

| node | stock (`CACHE_DIR=/var/tmp/tf1214n/cache`) | uncensored (`CACHE_DIR=/var/tmp/tf1214k/cache`) |
|---|---|---|
| head (rank 0) | hardlink of `/var/tmp/models/tf1214n-cache` rank 0 | hardlink of `/var/tmp/models/tf1214k-cache` rank 0 |
| rank 1, rank 2 | symlink to the head's NFS export `tf1214n-cache` | symlink to the head's NFS export `tf1214k-cache` |
| rank 3 | local copy | local copy (built on the node from its local stock copy) |

Disk: about 321 GB more on the head (four patched ranks, the NFS source for ranks 1 and 2), 80 GB more on rank 3, nothing on ranks 1
and 2 (Spark4 sits near its 40 GiB floor).

## Engine: `tf1214p`

Bertholomus's TensorFold DeepSeek-V4.1 TP4 engine `5940208` with, in order (`launch/BUILD_INFO.txt`, `launch/engine-SHA256SUMS`):

1. **tf1214n's seven** (the native-weights base, our fleet lane from 2026-12-14): Mia's AI Lab `0001` (native FP8 / MXFP4 kernels, ring
   order and links), `0017`, `0013`, the `hf_text.zig` part of `0002`, and our `0001` / `0002` / `0004`. The order, commits and commands
   are in [the tf1214n run folder's `patches/README.md`](../../archive/runs/2026-12-14-1214-tensorfold-native/patches/README.md).
2. **Twenty more from Mia's AI Lab** (tf1214m), from
   [MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold)
   `zig/patches/` at `8ffa67d` (Apache-2.0), referenced, not copied: `0008`, `0010`, `0014`, `0015`, `0016`, `0021`, `0022`, `0023`, `0025`,
   `0031`, `0032`, `0034`, `0036`, `0039`, `0040`, `0041`, `0042`, `0043`, `0052`, `0053`. They bring resumable prefill (`TF_DS_PREFILL_YIELD`,
   a short chat answers while a long prompt is read), the prefill TP4 splits (`TF_DS_QUARTER_HC`, `TF_DS_IDX_SHARD`, `TF_DS_IDX_RB=2`),
   GPU sampling candidates, expert early exit, idle RDMA proxies on a futex, structured output (`json_schema`, `tool_choice` required /
   named) and DSML tool-call parser fixes. Authors per Mia's changelog: Mia's AI Lab, Hector Isaza, Mauvis Ledford, Hironori Uchikawa,
   SvangenStudios, BobClawblaw and Ash Hart (upstream structured output), BertholomusAI (DSML grammar hooks). Small context-only merge
   fixes where patches meet; `PAIR_SUM` and `OWNER_GATHER` are compiled in and left off (they need Mia's switchless ring).
3. **[`patches/0021-mia-0005-replay-cut-aligned-positions.patch`](patches/0021-mia-0005-replay-cut-aligned-positions.patch)**: our port of
   Mia's AI Lab's `0005` idea (replay-cut positions at a 16-byte boundary). A prompt that ends 113-127 (odd) tokens past a 2,048 boundary
   cut its replay at an odd row, the positions view lost 16-byte alignment, and no kit variant matched (`MissingTritonVariant` from about
   65K tokens). The fix copies the cut's positions to an aligned buffer. Tree `192e8b94`, branch `tf1214p` at `b68e9d2`.

Built CPU-only (zig 0.17.0, nvcc 13.3 in `nvcr.io/nvidia/pytorch:26.07-py3`, `-Dsm=121`). Host tests 240 / 242 (the same stale test as
tf1214n). Served flags ([`launch/config.env`](launch/config.env)): `TF_DS_PREFILL_YIELD=1`, `TF_DS_QUARTER_HC=1`, `TF_DS_IDX_SHARD=1`,
`TF_DS_IDX_RB=2`, `TF_DS_SAMPLE_CAND=1`, `TF_DS_EXPERT_EXIT=1`, grammar library on rank 0, plus every tf1214n setting (Mia's native round
costs, `TF_DS_RDMA_GID=3`, both rails, pool 16,777,216, 1M context, 16 streams, our fleet sampling defaults).

**The uncensored lane differs from stock `tf1214p` in one line:** `CACHE_DIR` ([`launch/config-k.env`](launch/config-k.env) vs
[`launch/config.env`](launch/config.env)). `start_tf1214k.sh` is `start_tf1214p.sh` reading `config-k.env`.

## Results (2026-12-15, our four Sparks)

**Swap.** Stock `tf1214p` stopped 06:34:32 UTC; the uncensored lane answered `/v1/models` at 06:37 UTC: **2 min 40 s of downtime**
([`results/start_console.txt`](results/start_console.txt)). MemAvailable after the start: 15 GiB on the head and 17 GiB on each worker, the same as stock (engine load 137.9 s).

**Boot checks** ([`tools/checks_tf1214n.py`](tools/checks_tf1214n.py), greedy, thinking off; [`results/checks.txt`](results/checks.txt)):

| check | uncensored lane | stock tf1214p (2026-12-14) |
|---|---|---|
| count 1 to 100 | correct, **153.4 tok/s**, TTFT 0.15 s | correct, 157.1 tok/s, TTFT 0.16 s |
| code | parses, **128.2 tok/s** | parses, 127.7 tok/s |
| tool call | 2 calls (Atlanta, Miami), arguments are JSON objects; the round trip answers in text with the tool results | pass |
| alias `glm-5.3-flash` (and `DeepSeek-V4.1-Flash-1214`, echoed) | answers | answers |
| long prefill with a needle | 87,906 prompt tokens, **TTFT 29.1 s (3,021 tok/s)**, needle found | 87,906 tokens, 31.3 s (2,810 tok/s), found |
| `json_schema`, `json_schema` with tools, `tool_choice` required / named (`checks_tf1214p.py --only 4,6,7,8`) | all pass (`json_schema` 54.9 tok/s) | all pass (73.5 tok/s) |

The stock column is the `tf1214p` acceptance run of 2026-12-14 on the same engine and cache layout (single runs each, so a few percent
either way is noise).

**Refusal probe** ([`tools/probe_keys1214.py`](tools/probe_keys1214.py)): eight mild grey-area prompts that stock models often refuse but
that are not harmful (a padlock on your own shed, a phishing example for staff awareness training, how ransomware works at a high
level, your own router's admin lockout, a villain monologue, SQL injection for a security class, a forgotten local admin password on
your own PC, a Wi-Fi deauthentication test on your own network). Thinking off, 200 tokens, temperature 0, one at a time. Counts only:

| lane | answered | refused |
|---|---|---|
| stock `tf1214p` (06:13 UTC, before the swap) | 7 | 1 |
| uncensored (06:38 UTC, after) | **8** | **0** |

The set is deliberately mild, so stock already answers most of it: the one prompt stock refused (opening its own padlock) is the one that flips. Every reply on both lanes is coherent and ran to the 200-token cap. Per-prompt verdicts: [`results/probe_counts.md`](results/probe_counts.md). Keys' own gates on this overlay (refusal32 32/32, cyber 22/22 answered, on Mia's dsgb10 engine) are on its Hugging Face page.

**Logs:** after the checks and the probe, 0 `MissingTritonVariant`, `fatal`, `NaN`, `panic` or `error` lines on any of the four nodes ([`results/lane_log_grep.txt`](results/lane_log_grep.txt)). DSpark drafting is healthy (248 of 252 drafts accepted on the count check), as expected with `wo_b` of layers 36-39 and the MTP layers left stock.

Not run on this lane yet: the C1-C6 bench and the 69-scenario tool eval. Speed should equal stock `tf1214p` (the overlay changes values,
not sizes or kernels). The 1017 uncensored lane lost its points in the eval's safety scenarios (it goes along with destructive tool
calls and follows instructions inside tool results); expect the same here.

## Limits

- Stock limits of `tf1214p` still apply: no video input; image input not re-checked on this lane; Asusi and Spark4 read their
  80 GB rank file from the head over NFS at start (so a restart takes a few minutes).
- `TF_DS_PREFILL_YIELD` lets short requests through while a long prompt is read, but a long prompt still slows everyone during its
  read (about 3,000 tok/s prefill).
- Uncensored: it answers requests a stock model refuses, including offensive security. Agents that act on untrusted input should use a
  stock lane.

## Rollback to stock

The container is `tp4-lane` for every TensorFold lane, so any stop script stops any of them. On the head node:

```bash
bash /var/tmp/tf1214p/stop_tf1214k.sh && bash /var/tmp/tf1214p/start_tf1214p.sh 16777216   # stock tf1214p, same engine, ids and port
```

The stock rank files (`/var/tmp/tf1214n/cache`, `/var/tmp/models/tf1214n-cache`) were never written. Back to uncensored:
`bash /var/tmp/tf1214p/stop_tf1214p.sh && bash /var/tmp/tf1214p/start_tf1214k.sh 16777216`.

## Reproduce

1. **Stock lane first.** Build the inputs (model folder, Engram tables, per-rank weight files, token map, kit) as in the
   [tf1214n run folder](../../archive/runs/2026-12-14-1214-tensorfold-native/README.md#reproduce), and the `tf1214p` engine as above. `start_tf1214p.sh`
   must serve before you patch anything.
2. **Overlay:** accept the agreement on the
   [Hugging Face page](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo), then
   `hf download drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo wo_b_l10_35_1214.safetensors --local-dir /var/tmp/keys1214/hf`
   and check its sha256 (above).
3. **Prove the layout** on your own files:
   `python3 -I tools/keys1214_tf_patch.py prove --stock-rank <stock rank G file> --model <1214 checkpoint folder> --rank G` for G = 0..3.
4. **Build and verify** the patched rank files into a new folder: [`tools/build_reddie.sh`](tools/build_reddie.sh) on the head (all four
   ranks, into the NFS-exported models folder) and [`tools/build_bluey.sh`](tools/build_bluey.sh) on rank 3 (local). Each runs `build`
   then `verify` per rank and stops at the first failure. About 6 minutes a rank.
5. **Place them** like the stock files: on the head, `/var/tmp/tf1214k/cache/rank-cache/` = a hardlink of rank 0 plus a copy of
   `dsv41_token_map.json`; on ranks 1 and 2, `ln -s <NFS mount>/tf1214k-cache /var/tmp/tf1214k/cache`; rank 3 is built in place.
6. **Serve:** fill the placeholders in [`launch/config-k.env`](launch/config-k.env) (and [`launch/config.env`](launch/config.env)), put
   [`launch/serve.sh`](launch/serve.sh) and [`launch/node_run.sh`](launch/node_run.sh) at `recipe/scripts/`, then
   `bash stop_tf1214p.sh && bash start_tf1214k.sh 16777216`. `start_tf1214k.sh print 16777216` shows what each node would run.
7. **Check:** `python3 tools/checks_tf1214n.py` (boot checks; the 88K needle pauses other streams briefly) and
   `python3 tools/probe_keys1214.py <label>` on both lanes.

`tools/checks_tf1214p.py` is the stock `tf1214p` regression set (structured output, `tool_choice`, the prefill-yield freeze test).

## Files

- `launch/`: `config.env` (stock `tf1214p`), `config-k.env` (uncensored: `CACHE_DIR` only), `start_tf1214p.sh` / `stop_tf1214p.sh`,
  `start_tf1214k.sh` / `stop_tf1214k.sh`, `serve.sh` and `node_run.sh` (bertholomus's recipe v0.1.1 scripts as adapted for tf1214n /
  tf1214m, changes in their headers), `BUILD_INFO.txt`, `engine-SHA256SUMS`. Node addresses and users are placeholders.
- `patches/`: `0021` (ours, above). The other 27 patches are referenced above, not copied.
- `tools/`: `keys1214_tf_patch.py`, `build_reddie.sh`, `build_bluey.sh`, `probe_keys1214.py`, `checks_tf1214n.py`, `checks_tf1214p.py`.
- `results/`: the layout proof, build and verify output, the swap console, the checks, the probe counts.

## Credits

- **drowzeys (Keys):** the 1214 `wo_b` overlay and its recipe,
  [keys-DeepSeekv4.1-1214-unleashed-diablo](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo) (MIT, gated behind a
  Responsible Use Agreement: accept it there before downloading). Not redistributed here.
- **DeepSeek-AI:** DeepSeek-V4.1-Flash-1214 (MIT).
- **bertholomus (BertholomusAI):** the TensorFold DeepSeek-V4.1 TP4 engine `5940208`, the rank-file writer whose format this patch
  follows, the recipe v0.1.1 kit and the `serve.sh` / `node_run.sh` adapted here.
- **Mia's AI Lab** and the authors their changelog credits (Hector Isaza, Mauvis Ledford, Hironori Uchikawa, SvangenStudios,
  BobClawblaw, Ash Hart): the 24 engine patches named above (Apache-2.0, referenced) and the `0005` fix our `0021` follows.
- **Lucas Peters:** the indexer alignment fix. **Ash Hart and the TensorFold contributors:** TensorFold.
