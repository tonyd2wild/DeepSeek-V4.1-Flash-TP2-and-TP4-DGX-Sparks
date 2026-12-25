# DeepSeek-V4.1-Flash-1214 on ds41-fast v0.19.0 TP4, uncensored (`p4b2`): the fleet default

**The engine is [ds41-fast](https://github.com/knapcio/ds41-fast) by [knapcio](https://github.com/knapcio)
([@majewskizby](https://x.com/majewskizby) on X), MIT.** It is a from-scratch C++/CUDA engine with a Rust server. This lane upgrades our
default 4x NVIDIA DGX Spark (GB10, `sm_121a`) cluster from v0.11.0 (`07845c2`) to **v0.19.0 (`8dfa6e0`)** built with **CUDA 13.5.79**,
keeping **100% native FP8/MXFP4 model weights** + the gated Keys 1214 `wo_b` overlay (`layers.10-35`).

**Status: serving our fleet endpoint `:8000` since 2026-12-25.** Version: ds41-fast v0.19.0 (`8dfa6e0`) + 4 source patches + launcher
per-rank Engram pass-through hooks. The earlier [v0.11.0 lane](../2026-12-21-1214-ds41-fast-keys-uncensored/README.md) remains intact as
our first rollback.

> **Responsible use.** The overlay is drowzeys' (Keys)
> [`keys-DeepSeekv4.1-1214-unleashed-diablo`](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo) (MIT), gated behind
> a Responsible Use Agreement. It removes safety refusals and is **not** redistributed here.

## Headline Results (2026-12-25, 4x DGX Spark GB10, 100% native FP8/MXFP4)

Same `prompts-v1.json` (8 real-prompt categories, temperature 0, thinking off), same hardware, same `pack-neon1-keys` weights:

| Metric | Previous Default (`v0.11.0` `B0`) | Stock `v0.19.0` (`P1`) | **Winner (`v0.19.0-p4b2`)** | Gain vs `B0` |
|---|---:|---:|---:|---:|
| **C1 agg / per-stream** | `102.23` / `114.31` | `105.68` / `117.81` | **`108.30` / `121.26`** | **+5.9% / +6.1%** |
| **C1 mean TTFT** | `0.140 s` | `0.128 s` | **`0.128 s`** | **-8.6%** |
| **C2 agg** | `155.72` | `168.82` | **`170.87`** | **+9.7%** |
| **C3 agg** | `202.77` | `215.29` | **`217.59`** | **+7.3%** |
| **C4 agg** | `251.31` | `268.04` | **`271.62`** | **+8.1%** |
| **C5 agg** | `273.25` | `295.24` | **`295.41`** | **+8.1%** |
| **C6 agg** | `321.97` | `336.13` | **`338.43`** | **+5.1%** |
| **93,335-tok Cold Prefill** | `11,720.5 tok/s` (`7.963 s`) | `13,906.8 tok/s` (`6.711 s`) | **`15,659.6 tok/s` (`5.960 s`)** | **+33.6%** |
| **103,443-tok Needle** | `12.17 s` | `10.88 s` | **`7.97 s`** | **-34.5% time** |
| **21K Longchat first-read (N1 / N2 / N4 / N6)** | `1.97 / 3.08 / 6.12 / 9.05 s` | `1.95 / 2.85 / 4.51 / 5.64 s` | **`1.72 / 2.44 / 4.02 / 5.41 s`** | **-12.7% to -40.2%** |
| **21K Longchat follow-up TTFT (N1 / N2 / N4 / N6)** | `0.10 / 0.15 / 0.27 / 0.42 s` | `0.10 / 0.15 / 0.29 / 0.45 s` | **`0.10 / 0.15 / 0.29 / 0.44 s`** | **0-ULP exact** |
| **21K Longchat follow-up tok/s (N1 / N2 / N4 / N6)** | `117 / 165 / 219 / 269` | `124 / 178 / 234 / 286` | **`119 / 176 / 234 / 286`** | **+1.7% to +6.7%** |
| **Engram 98K `a2a_ms` mean / L14 max** | — | — | **`94.1 ms` / `118.7 ms`** | down from `373.3 ms` L14 max |

### Per-stream tok/s by category (`v0.19.0-p4b2`, from [`results/bench-v0190_4b2_c1c6.md`](results/bench-v0190_4b2_c1c6.md))

| category | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---:|---:|---:|---:|---:|---:|
| coding | 158.83 | 135.21 | 112.17 | 97.58 | 97.10 | 93.21 |
| json | 115.54 | 98.04 | 94.65 | 86.59 | 74.50 | 70.94 |
| narrative | 71.01 | 63.93 | 51.71 | 45.07 | 40.93 | 39.31 |
| prose | 78.81 | 65.94 | 59.97 | 55.78 | 48.75 | 45.03 |
| math | 148.41 | 104.31 | 94.52 | 99.77 | 80.70 | 74.03 |
| reasoning | 116.37 | 91.74 | 76.97 | 67.13 | 52.82 | 58.45 |
| summary | 86.59 | 69.69 | 57.72 | 67.44 | 46.17 | 43.02 |
| format | 194.52 | 153.85 | 126.03 | 112.67 | 100.67 | 98.38 |
| ceiling_count | 212.81 | 162.20 | 152.49 | 151.00 | 130.44 | 122.03 |

Verification gates passed: `8/8` Keys uncensored (`0` refused), `103,443`-token needle (`MAGENTA-7741`), Vision (`Red`), `top_p`/`top_k` compatibility, JSON schema, tool-call round-trip, and `5/5` multi-turn cached recall (`0.080–0.104 s`).

## What Changed vs `v0.11.0`

1. **Upgraded to `knapcio/ds41-fast` v0.19.0 (`8dfa6e0`) + CUDA 13.5.79:**
   - Replaced our old `neon2_prefix_relaxed.patch` with upstream 0-ULP `DS41_PREFIX_MICRO_CONT=1` + `DS41_L20_CKPT=1` (identical `0.080–0.104 s` cached follow-up recall).
   - Kept 1M per-request context (`DS41_MAX_MODEL_LEN=1048576`), Vision ON, JSON schema ON, and `front_door.py` serving the 4 model IDs with thinking OFF by default.
2. **Memory/KV-for-speed + split-host dual `nconnect=16` NFS for Rank 1:**
   - Lowered `DS41_KV_TOKENS` from `33,554,432` to `16,777,216` (16M pool, still 16 × 1M concurrent requests) so **Rank 1** (the only node without local Engram SSD space) gets an asymmetric **`20 GiB` Engram RAM cache** (`DS41_ENGRAM_CACHE_MIB_RANK1=20480`) while Ranks 0/2/3 stay at `8 GiB` (keeping Rank 0's Linux page cache warm for `nfsd`!).
   - Split Rank 1's 50 GiB Engram shards across two independent NVMe hosts using opposite NFS versions so the Linux client opens separate `nconnect=16` TCP socket pools instead of trunking onto 1 socket:
     - `engram_L1_rank1.bin` (`25 GiB`) -> Head node (`vers=4.2,proto=tcp,nconnect=16,nosharecache`)
     - `engram_L14_rank1.bin` (`25 GiB`) -> Rank 3 (`vers=3,proto=tcp,nconnect=16,nosharecache`)
   - Both servers run `nfsd=32`.
3. **Keys-1214 corpus suffix index (`DS41_CORPUS_SUFFIX=1`):**
   - Captured 40 out-of-sample `T=1.0` traces (`15,225` tokens) and built a `126.5 KiB` `.csuf` table via upstream `tools/build_corpus_suffix_p28b.py` (5-fold CV `92–95%` exact precision at `L=4..7`, `dTPS=+0.025`). Binary `.csuf` is not committed; rebuild locally against your own workload traces.
4. **Built-in TP4 decode & prefill flags (all kept after isolated testing):**
   - `DS41_DRIVER_BURST_CAP_US=5000`, `DS41_C1_OPT_TREE=0`, `DS41_ROCE_TD_VERBS=1`, `DS41_ENGRAM_DRAFT_PF_INFLIGHT=4`, `DS41_ENGRAM_DRAFT_PF_DEPTH=8`, `DS41_FORCE_PREFILL_FAST=31`, `DS41_ENGRAM_P32K_DOUBLE_BUF=1`, `DS41_C1_TREE_COST_V2_MS=19.2,21.7,24.7,27.2,29.9,32.6,35.6,36.6,39.5`, `DS41_C1_DUAL_CONF_CUTOFF=0`, `DS41_C1_TREE_MIN_K=1`, `DS41_C1_RDMA_STRIPE=1`, `DS41_DSPARK_HEAD_G16=1`, `DS41_MULTISLOT_SYNC_OPT=1`, `DS41_GRAPH_NODE_PRIO=1`, `DS41_C1_PLD_MAX_K=8`, `DS41_DECODE_M32_FAST=15`.

## Patches (on `knapcio/ds41-fast` `8dfa6e0`)

| patch | what it does |
|---|---|
| [`v0190_roce_timeout_engram_log.patch`](patches/v0190_roce_timeout_engram_log.patch) | Port of `0001`: configurable RoCE/Ring wait timeouts (`DS41_ROCE_WAIT_TIMEOUT_MS`, `DS41_RING_WAIT_TIMEOUT_MS`) + `[ds41_engram_io]` logging. |
| [`v0190_compat_top_pk.patch`](patches/v0190_compat_top_pk.patch) | Port of `0002`: `DS41_COMPAT_IGNORE_TOP_PK=1` accepts and ignores `top_p < 1` / `top_k > 0` above temperature 0. |
| [`v0190_engram_read_rings_tp4.patch`](patches/v0190_engram_read_rings_tp4.patch) | Opt-in TP4 `ReadRings` upgrade: raises `kMaxReadRings` `6 -> 16`, expands `engram_pool_l1_`/`l14_` `8 -> 16`, adds `BY_PAGE` with contiguous 256 KiB block striping (`DS41_ENGRAM_READ_RINGS_STRIPE_SHIFT=6`), opt-in L14 `read_rings` (`l14_idle_readers_=0`), opt-in lookahead `read_rings`, and `DS41_ENGRAM_RING_DEPTH`. |
| [`v0190_sm121a_opt_4b2.patch`](patches/v0190_sm121a_opt_4b2.patch) | 0-ULP `sm_121a` register-spill elimination: `rt_mhc_post_update_phase1_96t_p15i_kernel` (`4B/4B -> 0/0` via `__shared__ float sm_hc[24]`, `__launch_bounds__(96, 8)` preserved), `z2b_rides_idx_wqb_plus_iw_kernel<8, 256>` (`12B/12B -> 0/0`, `OCC=5`, `96` regs), and `rt_prefill_wob_canon4_128x128_persist_2cta_kernel` recomputing lane indices inside `issue_step` (still `16B/24B`, accumulator-bound at `128` regs). |
| [`cluster_start_per_rank_hooks.patch`](patches/cluster_start_per_rank_hooks.patch) | Pass-through hooks in `scripts/cluster_start.sh` for `DS41_ENGRAM_*_RANK<r>` per-rank overrides. |

## Full Experiment Summary (Kept vs Dropped)

See [`results/experiment_ledger.md`](results/experiment_ledger.md) for the complete experiment table. Notable drops:
- **NFSv4.2-over-RDMA (`2A_rdma`)**: `io_uring` `O_DIRECT` stalled `5,119–19,842 ms` per chunk — dropped.
- **20 GiB Engram cache on all 4 ranks (`2A1`)**: starved head node's Linux page cache for `nfsd`, slowing cold reads — replaced with Rank-1-only `20 GiB`.
- **`DS41_LMHEAD_G16=0` (`2B2`)**: regressed C1–C5 (`107.22 -> 104.83`) — dropped.
- **`DS41_W2_DIRECT_MR_CDFP16=1` (`4A1`)**: regressed 93K prefill (`15,838 -> 12,729 tok/s`) — dropped.
- **`DS41_Z2B_SELECTIVE=0` + `DS41_SPEC_K=6` (`4A4`)**: regressed C1–C6 (`-3.2 to -4.0 tok/s` at C3–C6) — dropped.
- **B2 draft adapter (`train_p33b_b2_adapter.py`)**: 5-fold OOF `E[acc]@K=5 = -0.0083` (flat) — skipped.

## Reproduce

1. Clone `knapcio/ds41-fast` and check out `8dfa6e0`:
   ```bash
   git clone https://github.com/knapcio/ds41-fast "$LANE_DIR/ds41-fast"
   cd "$LANE_DIR/ds41-fast" && git checkout 8dfa6e0
   ```
2. Apply the four source patches + the launcher hook patch:
   ```bash
   git apply <THIS_FOLDER>/patches/v0190_roce_timeout_engram_log.patch
   git apply <THIS_FOLDER>/patches/v0190_compat_top_pk.patch
   git apply <THIS_FOLDER>/patches/v0190_engram_read_rings_tp4.patch
   git apply <THIS_FOLDER>/patches/v0190_sm121a_opt_4b2.patch
   patch -p0 scripts/cluster_start.sh < <THIS_FOLDER>/patches/cluster_start_per_rank_hooks.patch
   ```
3. Build `libds41_fast.so` with CUDA 13.5.79 (`sm_121a`) and `ds41-serve` (Rust) as in upstream `docs/running.md`; deploy identical binaries + `cudalib/` to `$LANE_DIR/run/` on all four nodes.
4. Reuse the existing `pack-neon1-keys` native FP8/MXFP4 + Keys 1214 `wo_b` pack (no repack needed from v0.11.0).
5. Optional: capture traces and build `$LANE_DIR/artifacts/keys1214_corpus.csuf` using upstream `tools/build_corpus_suffix_p28b.py`, or omit `DS41_CORPUS_SUFFIX=1`.
6. Fill in placeholders in `launch/cluster.conf`, copy `launch/*` to `$LANE_DIR`, then run `LANE_DIR=<dir> bash start.sh`.
