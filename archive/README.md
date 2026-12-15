# Archive

Earlier lanes, run records and tooling, kept for reference and moved here with their history on 2026-12-15. None of these is the
current way to serve the model: start from the [front page](../README.md). Links inside these folders were updated to the new paths.

**The old front page:** [`README-before-cleanup.md`](README-before-cleanup.md), the repo's README as it was before the clean-up (every lane's
section, benchmark tables and boot logs).

## Run records (`runs/`)

| folder | what it was | why retired |
|---|---|---|
| [`runs/2026-12-14-1214-tensorfold-native`](runs/2026-12-14-1214-tensorfold-native/README.md) | `tf1214n`: 1214 native weights on TensorFold `5940208` + 7 patches; fleet default 2026-12-14 | replaced by `tf1214p` (prefill yield, structured output, the 65K `MissingTritonVariant` fix). Its input tools (`gen_ranks.sh`, `engram_chain.sh`, `stage_workers.sh`) still build the inputs the current lanes read |
| [`runs/2026-10-26-1017-tensorfold-v035-4bpw`](runs/2026-10-26-1017-tensorfold-v035-4bpw/README.md) | bertholomus's recipe v0.3.5 + EXL3 4.0 bpw pack of 1017; fleet lane 2026-10-26 to 2026-12-14 | 1017 weights; superseded by 1214 |
| [`runs/2026-10-26-1017-tensorfold-max-pool`](runs/2026-10-26-1017-tensorfold-max-pool/README.md) | the 3.5 bpw TP4 lane at a 16,777,216-position KV pool | 1017; the pool size carried over to the current lanes |
| [`runs/2026-10-18-1017-tensorfold-uncensored`](runs/2026-10-18-1017-tensorfold-uncensored/README.md) | 1017 TP4 + the Keys 1017 overlay (EXL3 rank-cache patch) | 1017; the 1214 overlay lane replaced it |
| [`runs/2026-10-18-1017-tensorfold-tp2`](runs/2026-10-18-1017-tensorfold-tp2/README.md) | TensorFold TP2 on two Sparks, LibertAI EXL3 2.9 bpw | 1017, two-node only; the fleet runs TP4 |
| [`runs/2026-10-17-1017-tensorfold`](runs/2026-10-17-1017-tensorfold/README.md) | first TensorFold TP4 lane, LibertAI EXL3 3.5 bpw | 1017; superseded by v0.3.5, then 1214 |
| [`runs/2026-10-17-1017`](runs/2026-10-17-1017/README.md) | vLLM TP4, native 1017 weights (boots a-h, the `1017g` settings the vLLM 1214 fallback still uses) | 1017; vLLM is slower than TensorFold at one user |
| [`runs/2026-10-17-1017-exl3`](runs/2026-10-17-1017-exl3/README.md) | vLLM with every matrix in EXL3 | slowest lane; experiment |
| [`runs/2026-09-19-speedrun2`](runs/2026-09-19-speedrun2/) | second vLLM speed run (September V4.1-Flash) | pre-1017 model |
| [`runs/2026-09-17-nvfp4`](runs/2026-09-17-nvfp4/STATE.md) | NVIDIA NVFP4 checkpoint study | pre-1017; not adopted |
| [`runs/2026-09-14-speedrun`](runs/2026-09-14-speedrun/) | first vLLM speed run | pre-1017 model |
| [`runs/2026-09-14-sglang-lane`](runs/2026-09-14-sglang-lane/README.md) | experimental SGLang lane | experiment; vLLM and then TensorFold won |

`tf1214m` (`tf1214n` + 20 Mia's AI Lab patches, live for a few hours on 2026-12-14) has no run folder: it is `tf1214p` without patch `0021`,
documented in the [current run folder](../runs/2026-12-15-1214-tensorfold-keys-uncensored/README.md#engine-tf1214p).

## vLLM-era tooling

| folder | what | why retired |
|---|---|---|
| [`patch/`](patch/) | the vLLM lanes' patch set (files bind-mounted over vLLM `dsv41-feat`, md5s, one folder per fix) | vLLM lanes retired; the vLLM 1214 fallback still mounts this set |
| [`build/`](build/) | vLLM image chain (overlay1-5, FlashInfer 0.7.0rc1, prebuilt kernels) | the same |
| [`launch/`](launch/) | vLLM launchers (`dsv41-tp4.sh`, `boot_dsv41.sh`, one `bootN-go.sh` per boot) | the same |
| [`tools/`](tools/) | vLLM launch wrapper, pre-launch gates, boot polls, post-serve checks, GPU and NCCL probes | the same |
| [`results/`](results/) | head logs, proofs and bench output of vLLM boots 3-10 and the EXL3 TP3 / TP4 boots | historical results |
| [`docs/`](docs/) | the vLLM recipe write-up and one post-mortem per failure; `EXL3-TP3.md` | historical |
| [`exl3/`](exl3/) | the EXL3 TP3 / TP4 vLLM lanes' scripts, prep tools and memory evidence | September-release experiments |
