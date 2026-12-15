#!/bin/bash
# build_cache_k.sh (head node): /var/tmp/models/exl1214k-cache = byte copies of the stock EXL3 rank files
# (same names: the index is unchanged) with the 78 attn.wo_b L10-35 rows of each replaced by the Keys 1214 EXL3 blobs
# (cut from exl3_wo_b_l10_35_1214.safetensors into blobs/rG/ with Keys' patch_rank_cache_wob.py --dump-dir), then a FULL
# byte check against stock (verify_full.py). The stock cache is only read. Expects in $W/prep/: verify_full.py (this
# folder) and apply_rank_blobs.py (from Keys' 1017 overlay repository, not included here). Copies use direct IO (no page
# cache); run it inside a memory-capped scope, e.g. systemd-run --user --scope -p MemoryMax=4G bash build_cache_k.sh
set -euo pipefail
W=/var/tmp/exl1214k; C=/var/tmp/models/exl1214-cache; A=/var/tmp/models/exl1214k-cache
mkdir -p $A/rank-cache
for g in 0 1 2 3; do
  src=$(ls $C/rank-cache/rank${g}of4-*.bin); [ "$(echo "$src" | wc -l)" = 1 ]
  sha=$(cat $W/blobs/r$g/INDEX_SHA)
  case "$(basename "$src")" in *"$sha"*) ;; *) echo "rank $g: $src is not the file the blobs were cut for ($sha)"; exit 1;; esac
  dst=$A/rank-cache/$(basename "$src")
  if [ -e "$dst" ]; then echo "rank $g: $dst already there, skipping"; continue; fi
  size=$(stat -c %s "$src"); avail=$(df -B1 --output=avail $A | tail -1)
  [ "$avail" -gt $((size + (50 << 30))) ] || { echo "rank $g: $((avail >> 30)) GiB free, need $(((size >> 30) + 50)) GiB"; exit 1; }
  echo "rank $g: copy $(basename "$src") $(date -u +%T), $((avail >> 30)) GiB free"
  dd if="$src" of="$dst.part" bs=64M iflag=direct oflag=direct status=none
  [ "$size" = "$(stat -c %s "$dst.part")" ] || { echo "rank $g: size mismatch"; exit 1; }
  echo "rank $g: patch $(date -u +%T)"
  python3 $W/prep/apply_rank_blobs.py --bin "$dst.part" --manifest $W/blobs/r$g/manifest.json
  echo "rank $g: full verify $(date -u +%T)"
  python3 $W/prep/verify_full.py "$dst.part" "$src" $W/blobs/r$g/manifest.json | tee $W/logs/verify_r$g.json
  mv "$dst.part" "$dst"
  echo "rank $g: done $(date -u +%T)"
done
cp -p $C/dsv41_token_map.json $A/
echo "ALL_DONE $(date -u +%T)"; ls -la $A $A/rank-cache; df -h $A | tail -1
