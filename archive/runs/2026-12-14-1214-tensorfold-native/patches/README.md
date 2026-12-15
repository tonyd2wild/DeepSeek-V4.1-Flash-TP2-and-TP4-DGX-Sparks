# Engine patches on bertholomus/TensorFold `deepseek-v41-zig-tp4` @ 5940208 (seven, in this order)

This folder holds only the three patches this repository already carries. They are byte-identical to the 3.5 bpw lane's
`0001`, `0002` and `0004` ([`../../2026-10-17-1017-tensorfold/patches/`](../../2026-10-17-1017-tensorfold/patches/)), with the author lines kept.
The four patches by Mia's AI Lab are **not copied here**: fetch them from their repository
[MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold)
(Apache-2.0; its LICENSE and NOTICE apply to them) at commit
[`8ffa67d`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/tree/8ffa67d53ef15bab997399135f85e8b0910f30be/zig/patches).
The copies we built from match that commit's files byte for byte.

| order | patch | what it changes | origin |
|---|---|---|---|
| 1 | Mia `zig/patches/0001-dsv41-native-fp8-mxfp4-and-ring-tp4.patch` | DeepSeek's FP8 / MXFP4 checkpoint on the native engine (new CUDA kernels, loader, call sites); the ring's node order and links (`TF_DS_2D_ORDER`), and the RDMA GID switch `TF_DS_RDMA_GID` | Mia's AI Lab, by reference |
| 2 | `0001-fix-cuda-a-launch-with-no-captured-Triton-variant-ru.patch` | a launch with no captured Triton variant runs the closest more general one | bertholomus, commit `47a8910` |
| 3 | `0002-fix-dsv41-the-prompt-indexer-passes-each-row-block-s.patch` | the prompt indexer passes each row block's `vis` 16-byte aligned | Lucas Peters, commit `b8ae0c7` |
| 4 | `0004-server-opt-in-random-seed-and-top-k.patch` | opt-in `TF_SEED_RANDOM` and `TF_TOP_K_MAX` server settings | ours |
| 5 | Mia `zig/patches/0017-g01-drafter-width-slabs.patch` | decode launches in 64-row slabs (13 or more drafting streams used to fail) | Mia's AI Lab, by reference |
| 6 | Mia `zig/patches/0013-wp2-projection-tile-fold.patch` | WP2: the K-split projection GEMMs' tiling | Mia's AI Lab, on Hector Isaza's measured tuning, by reference |
| 7 | Mia `zig/patches/0002-server-tool-arguments-and-video-input.patch`, **only its `zig/src/server/hf_text.zig` part** | tool-call arguments sent as JSON strings are parsed to objects before the chat template renders them; the video-input part is left out | Mia's AI Lab, by reference |

Our old `0003` (`TF_RDMA_GID`) is not applied: Mia's `0001` carries the same switch as `TF_DS_RDMA_GID`. Mia's `0004`
(`aot-general-variant-fallback`) and `0007` (`index-row-blocks-aligned`) cover the same two problems as our `0001` and
`0002`; we kept the versions our earlier lanes ran.

Our three patches were checked against the tree with Mia's `0001` applied: the changed lines and the context lines are the
same as on plain `5940208` (only `0002`'s line offsets move), so none of Mia's code is in them.

## Apply

```bash
git clone https://github.com/bertholomus/TensorFold.git engine && cd engine
git checkout 59402086381a42c74d53053443224eec2790b4c5
MIA=https://raw.githubusercontent.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/8ffa67d53ef15bab997399135f85e8b0910f30be/zig/patches
HERE=/path/to/this/patches/folder
curl -fsSL $MIA/0001-dsv41-native-fp8-mxfp4-and-ring-tp4.patch | git apply && git add -A && git commit -qm "Mia 0001"
git am $HERE/0001-*.patch $HERE/0002-*.patch $HERE/0004-*.patch
curl -fsSL $MIA/0017-g01-drafter-width-slabs.patch | git apply && git add -A && git commit -qm "Mia 0017"
curl -fsSL $MIA/0013-wp2-projection-tile-fold.patch | git apply && git add -A && git commit -qm "Mia 0013"
curl -fsSL $MIA/0002-server-tool-arguments-and-video-input.patch | git apply --include=zig/src/server/hf_text.zig \
  && git add -A && git commit -qm "Mia 0002, hf_text.zig part only"
git rev-parse HEAD^{tree}   # ac570e3250f515eb5fd1b8ec9bcb2f94ecfcb579, the tree we built
```

We ran these steps on a fresh clone on 2026-12-14; the resulting tree hash matched the build tree's.
