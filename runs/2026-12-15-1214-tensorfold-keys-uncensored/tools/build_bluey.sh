#!/bin/bash
# build_bluey.sh (the rank 3 node; Bluey in our fleet): rank 3's Keys 1214 patched file, local, from Bluey's local stock copy
# (/var/tmp/tf1214n/cache/rank-cache, only read) into /var/tmp/tf1214k/cache/rank-cache, verified + sha256'd.
set -u
[ -z "${EXPECT_HOST:-}" ] || [ "$(hostname)" = "$EXPECT_HOST" ] || { echo "REFUSED: not $EXPECT_HOST"; exit 1; }   # set EXPECT_HOST to guard against the wrong node
S=/var/tmp/tf1214n/cache; O=/var/tmp/tf1214k/cache; T=/var/tmp/keys1214
SC=$T/hf/wo_b_l10_35_1214.safetensors
RUN="systemd-run --user --scope -q -p MemoryMax=4G nice -n 10 ionice -c2 -n7 python3 -I $T/tools/keys1214_tf_patch.py"
mkdir -p $O/rank-cache
echo "start $(date -u +%T)"
f=$(ls $S/rank-cache/rank3of4-*.bin)
free=$(df -BG --output=avail /var/tmp | tail -1 | tr -dc 0-9)
[ "$free" -ge 200 ] || { echo "STOP: only ${free}G free on Bluey"; exit 1; }
echo "rank 3: build $(date -u +%T), ${free}G free"
$RUN build --stock-rank $f --sidecar $SC --out-dir $O/rank-cache --rank 3 || { echo "STOP: rank 3 build failed"; exit 1; }
echo "rank 3: verify $(date -u +%T)"
$RUN verify --stock-rank $f --patched $O/rank-cache/$(basename $f) --sidecar $SC --rank 3 --sha || { echo "STOP: rank 3 verify failed"; exit 1; }
[ -s $O/dsv41_token_map.json ] || cp $S/dsv41_token_map.json $O/dsv41_token_map.json
cmp $S/dsv41_token_map.json $O/dsv41_token_map.json && echo "token map same as stock"
ls -la $O $O/rank-cache
df -BG --output=avail /var/tmp | tail -1
echo "ALL_DONE $(date -u +%T)"
