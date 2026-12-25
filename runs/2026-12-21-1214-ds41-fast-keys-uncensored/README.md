# DeepSeek-V4.1-Flash-1214 on ds41-fast TP4, uncensored (native weights + Keys 1214 `wo_b`): the fleet default

**The engine is [ds41-fast](https://github.com/knapcio/ds41-fast) by [knapcio](https://github.com/knapcio)
([@majewskizby](https://x.com/majewskizby) on X), MIT.** It is a from-scratch C++/CUDA engine with a Rust server. The speed on this page
is that work. We added three small patches, a weights overlay by Keys, and a front door. If this lane helps you, star the upstream repo.

**Status: serving our fleet endpoint `:8000` since 2026-12-21 (evening, US Eastern).** Version: ds41-fast v0.11.0, commit
[`07845c2`](https://github.com/knapcio/ds41-fast/commit/07845c21b72ecb7307adb925a04725a54c126d04), CUDA 13.5 build, on driver 580.142.
Upstream has moved on (v0.19.0 on 2026-12-25). We have not run anything newer than v0.11.0, and patches 0001 and 0003 do not apply to
v0.19.0 as they are.

> **Responsible use.** The overlay is drowzeys' (Keys)
> [`keys-DeepSeekv4.1-1214-unleashed-diablo`](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo) (MIT), gated behind
> a Responsible Use Agreement. It removes safety refusals. It is not included here: accept the agreement and download it yourself.
> For the stock model, skip step 3 and pack the original checkpoint.

## Results (2026-12-21, our four Sparks)

Prompt set v1, 8 real-prompt categories, temperature 0, thinking off. The previous default is the
[EXL3 lane](../2026-12-15-1214-exl3-keys-uncensored/README.md) (`exl1214k`).

| users | aggregate tok/s | previous default | per-stream tok/s | mean time to first token |
|---|---|---|---|---|
| 1 | **102.2** | 94.7 | 114.3 | 0.14 s |
| 2 | **155.7** | 131.7 | 88.2 | 0.18 s |
| 3 | **202.8** | 157.1 | 77.5 | 0.22 s |
| 4 | **251.3** | 174.0 | 72.9 | 0.22 s |
| 5 | **273.3** | 185.8 | 64.0 | 0.25 s |
| 6 | **322.0** | 194.0 | 62.8 | 0.27 s |

At 8 and 16 users we only measured the unpatched v0.11.0 on stock weights: 365.9 and 547.4 tok/s.

| | this lane | previous default |
|---|---|---|
| cold prompt, 93,335 tokens | **7.96 s** (11,721 tok/s) | 33.88 s (2,755 tok/s) |
| 21K-token chats, first read, 1 / 6 at once | **1.97 / 9.05 s** | 7.8 / 56.4 s |
| 21K-token chats, follow-up wait, 1 / 6 at once | **0.10 / 0.42 s** | 0.71 / 2.22 s |

Also passed: a 103,443-token needle test, 8 of 8 uncensored probes, tool calls, JSON output, one image question.
**Not run yet:** the 69-scenario tool eval, and a planned long soak. Bench files are in [`results/`](results/).

## Our patches (on v0.11.0)

| patch | what it does |
|---|---|
| [0001](patches/0001-roce-wait-timeouts-and-engram-io-log.patch) | Makes the fixed 5-second network waits settable (`DS41_ROCE_WAIT_TIMEOUT_MS`, `DS41_RING_WAIT_TIMEOUT_MS`; we use 60000) and logs Engram read times. |
| [0002](patches/0002-accept-and-ignore-top-p-top-k.patch) | `DS41_COMPAT_IGNORE_TOP_PK=1`: requests with `top_p < 1` or `top_k > 0` at temperature above 0 are answered with those two settings **ignored**. Upstream returns HTTP 400. |
| [0003](patches/0003-relaxed-prefix-gate.patch) | `DS41_PREFIX_GATE_RELAXED=1`: follow-up turns reuse more of the cached chat. At 21K tokens a turn re-read 22 tokens instead of 9,166, with identical output in our 5-turn test. |

**Why 0001 exists.** In our setup two workers read the Engram tables over NFS from the head node. Long prompts stopped the engine twice
with `Engram sparse A2A failed/incomplete on L1`: the fast nodes gave up after 5 seconds while a slow NFS read was still going. This comes
from our storage layout. Upstream's guide gives every worker its own copy of its files, and with that you may not need this patch. We also
raised NFS from 8 to 32 threads and moved one worker's Engram files to its own SSD.

## Reproduce

1. **Follow upstream first.** Hardware, packages, SSH and build steps are in ds41-fast's `docs/running.md`:
   ```bash
   git clone https://github.com/knapcio/ds41-fast "$LANE_DIR/ds41-fast" && cd "$LANE_DIR/ds41-fast" && git checkout 07845c2
   ```
2. **Apply the patches, then build** the CUDA 13.5 library and `ds41-serve` as in that guide:
   ```bash
   git apply <THIS_FOLDER>/patches/000*.patch
   ```
   Put `ds41-serve`, `libds41_fast.so` and the CUDA 13.5 libraries (`cudalib/`) in `$LANE_DIR/run`, the same files on all four nodes.
3. **Uncensored overlay:** hard links next to the stock checkpoint, which is never changed:
   ```bash
   python3 tools/make_overlay.py <STOCK_1214_DIR> <DOWNLOAD_DIR>/wo_b_l10_35_1214.safetensors <OVERLAY_DIR>
   ```
4. **Pack** with upstream's packer, once, then give each node its rank file and the Engram, INT8 head and tokenizer files from the guide,
   in `$LANE_DIR/pack`:
   ```bash
   python3 pack/pack_model_1214.py --model-dir <OVERLAY_DIR> --all-ranks --out-dir <PACK_DIR>
   ```
   If you also have a stock pack, `tools/compare_pack_tables.py <stock rankN.ds41> <new rankN.ds41>` should show exactly 52 changed
   tensors per rank (`layers.10-35.attn.wo_b`, weight and scale).
5. **Fill in** `launch/cluster.conf`, copy it with `front_door.py`, `start.sh` and `stop.sh` to `$LANE_DIR`, then
   `LANE_DIR=<dir> bash start.sh`.

`front_door.py` (ours, standard library only) listens on port 8000 because ds41-serve only accepts local connections. It lists our model
ids and keeps thinking off unless asked for. **It has no login**, so keep port 8000 on a trusted network.

## Known limits

- `top_p` and `top_k` are ignored above temperature 0 (patch 0002).
- At most 32,768 output tokens per answer on v0.11.0. Context is up to 1,048,576 tokens per request, 64 slots, KV setting 33,554,432.
- Not a boot service. After a reboot, run `start.sh` again.
- The uncensored weights answer what a stock model refuses. Use stock weights for agents that act on untrusted content.
