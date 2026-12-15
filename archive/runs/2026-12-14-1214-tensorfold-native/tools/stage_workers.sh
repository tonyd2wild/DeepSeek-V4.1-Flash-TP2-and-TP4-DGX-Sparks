#!/bin/bash
# stage_workers.sh (Reddie, tonyspark2): after engram_chain.sh, the rest of the 1214 native TF lane's inputs, one node at
# a time, rate-limited. Waits for engram_chain.sh ALL_DONE, then engine-bin + kit to each worker (rsync <= 400 MB/s), the
# model folder link (NFS), and the cache folder; waits for gen_ranks.sh ALL_DONE, then Reddie's cache (hardlink of rank
# 0's file + token map), Bluey's local copy of rank 3's file (copy_floor.py, 400 MB/s, 40 GiB floor), and Asusi + Spark4
# cache -> /mnt/reddie-models/tf1214n-cache (their weight files read over NFS at load). Nothing is started or deleted.
T=/var/tmp/tf1214n; C=/var/tmp/models/tf1214n-cache; NC=/mnt/reddie-models/tf1214n-cache
SSHO="-i $HOME/.ssh/id_ed25519_shared -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15"
J() { ssh -n $SSHO "$@"; }
until grep -q ALL_DONE $T/logs/engram_chain.log; do sleep 20; done
echo "engram chain done $(date -u +%T)"
for w in tonyspark1@192.168.192.1 tonyspark3@192.168.192.3 tonyspark4@192.168.192.4; do
  J $w "mkdir -p $T/logs && { [ -e $T/model ] || ln -s /mnt/reddie-models/DeepSeek-V4.1-Flash-1214 $T/model; } && timeout 20 test -s $T/model/config.json && echo model-link-ok"
  for d in engine-bin kit; do rsync -a --bwlimit=400000 -e "ssh $SSHO" $T/$d/ $w:$T/$d/ && echo "$w: $d ok"; done
  J $w "cd $T/engine-bin && sha256sum -c --quiet SHA256SUMS && echo engine-sha-ok; du -sh $T/kit | cut -f1"
done
until grep -q ALL_DONE $T/logs/gen_ranks.log; do sleep 20; done
echo "rank files done $(date -u +%T)"
mkdir -p $T/cache/rank-cache
r0=$(ls $C/rank-cache/rank0of4-*.bin); [ -e $T/cache/rank-cache/$(basename $r0) ] || ln $r0 $T/cache/rank-cache/
[ -s $T/cache/dsv41_token_map.json ] || cp $C/dsv41_token_map.json $T/cache/
ls -la $T/cache $T/cache/rank-cache
w=tonyspark1@192.168.192.1; r3=$(basename $(ls $C/rank-cache/rank3of4-*.bin))
J $w "mkdir -p $T/cache/rank-cache && cp -n $NC/dsv41_token_map.json $T/cache/ && systemd-run --user --scope -q -p MemoryMax=3G nice -n 10 python3 $T/copy_floor.py $NC/rank-cache/$r3 $T/cache/rank-cache --mbps=400 --floor-gib=40"
echo "bluey rank3 rc=$? $(date -u +%T)"
for w in tonyspark3@192.168.192.3 tonyspark4@192.168.192.4; do
  J $w "[ -e $T/cache ] || ln -s $NC $T/cache; ls -la $T/cache/rank-cache/ | grep -c rank"
done
for w in tonyspark1@192.168.192.1 tonyspark3@192.168.192.3 tonyspark4@192.168.192.4; do
  echo "$w: $(J $w "ls -la $T; df -BG --output=avail /var/tmp | tail -1" | tr '\n' ' ')"
done
echo "ALL_DONE $(date -u +%T)"
