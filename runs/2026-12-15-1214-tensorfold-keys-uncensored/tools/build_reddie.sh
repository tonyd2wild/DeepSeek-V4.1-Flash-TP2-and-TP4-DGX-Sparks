#!/bin/bash
# build_reddie.sh (the head node, rank 0; Reddie in our fleet): the Keys 1214 patched rank files, all four, into /var/tmp/models/tf1214k-cache
# (the NFS-exported models folder, as the stock /var/tmp/models/tf1214n-cache), each verified against stock + sidecar.
# The stock folder is only read. Each step runs nice/ionice in a 4 GiB memory scope (page cache capped; the lane serves).
set -u
[ -z "${EXPECT_HOST:-}" ] || [ "$(hostname)" = "$EXPECT_HOST" ] || { echo "REFUSED: not $EXPECT_HOST"; exit 1; }   # set EXPECT_HOST to guard against the wrong node
S=/var/tmp/models/tf1214n-cache; O=/var/tmp/models/tf1214k-cache; T=/var/tmp/keys1214
SC=$T/hf/wo_b_l10_35_1214.safetensors
RUN="systemd-run --user --scope -q -p MemoryMax=4G nice -n 10 ionice -c2 -n7 python3 -I $T/tools/keys1214_tf_patch.py"
mkdir -p $O/rank-cache
echo "start $(date -u +%T)"
for g in ${RANKS:-0 1 2 3}; do
  f=$(ls $S/rank-cache/rank${g}of4-*.bin)
  free=$(df -BG --output=avail /var/tmp | tail -1 | tr -dc 0-9)
  [ "$free" -ge 200 ] || { echo "STOP: only ${free}G free on Reddie"; exit 1; }
  echo "rank $g: build $(date -u +%T), ${free}G free"
  $RUN build --stock-rank $f --sidecar $SC --out-dir $O/rank-cache --rank $g || { echo "STOP: rank $g build failed"; exit 1; }
  echo "rank $g: verify $(date -u +%T)"
  $RUN verify --stock-rank $f --patched $O/rank-cache/$(basename $f) --sidecar $SC --rank $g || { echo "STOP: rank $g verify failed"; exit 1; }
done
[ -s $O/dsv41_token_map.json ] || cp $S/dsv41_token_map.json $O/dsv41_token_map.json
cmp $S/dsv41_token_map.json $O/dsv41_token_map.json && echo "token map same as stock"
ls -la $O $O/rank-cache
df -BG --output=avail /var/tmp | tail -1
echo "ALL_DONE $(date -u +%T)"
