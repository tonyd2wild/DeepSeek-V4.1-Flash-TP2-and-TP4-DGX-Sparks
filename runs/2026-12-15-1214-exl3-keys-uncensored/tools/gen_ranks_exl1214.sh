#!/bin/bash
# gen_ranks_exl1214.sh (head node): the four EXL3 weight files of DeepSeek-V4.1-Flash-1214 EXL3 4.0bpw for the
# exl1214 lane (tf1214p's engine), one rank at a time, in a container capped at MEM (default 2g) memory, 4 CPUs,
# 400 MB/s disk each way, nice'd (the live :8000 lane keeps serving; CPU only). Same tool and flags as tf1214n's
# gen_ranks.sh (tf-dsv41-rank-cache MODEL rank-cache g 4 --parity), the tool from tf1214p's engine-bin (the served build).
# Watchdog: while the container runs, it is paused whenever the head's MemAvailable < 1200 MB and resumed above 2500 MB.
# Out: /var/tmp/models/exl1214-cache/rank-cache (NFS-exported: the three workers read theirs over NFS at load) + token map.
M=/var/tmp/models/exl1214-model; O=/var/tmp/models/exl1214-cache; E=/var/tmp/tf1214p/engine-bin
IMG=nvcr.io/nvidia/pytorch:26.07-py3; MEM=${MEM:-2g}; C=exl1214-rankcache
mkdir -p $O/rank-cache
[ -s $O/dsv41_token_map.json ] || cp /var/tmp/tf1214n/cache/dsv41_token_map.json $O/dsv41_token_map.json  # tokenizer.json byte-identical (1017 = 1214 = pack)
avail() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
echo "start $(date -u +%T) mem cap $MEM"
for g in 0 1 2 3; do
  if ls $O/rank-cache/rank${g}of4-*.bin >/dev/null 2>&1; then echo "rank $g: already there"; continue; fi
  echo "rank $g: $(date -u +%T), $(df -BG --output=avail /var/tmp | tail -1) free, $(avail) MB avail"
  nice -n 10 docker run -d --name $C --network none --memory $MEM --memory-swap $MEM --cpus 4 \
    --device-read-bps /dev/nvme0n1:400mb --device-write-bps /dev/nvme0n1:400mb --user $(id -u):$(id -g) \
    -v $M:/model:ro -v $O:/out -v $E:/engine:ro --entrypoint /engine/tf-dsv41-rank-cache $IMG /model /out/rank-cache $g 4 --parity >/dev/null
  paused=0
  while [ "$(docker inspect -f '{{.State.Running}}' $C 2>/dev/null)" = true ]; do
    a=$(avail)
    if [ $paused = 0 ] && [ $a -lt 1200 ]; then docker pause $C >/dev/null && paused=1 && echo "  $(date -u +%T) paused (avail $a MB)"; fi
    if [ $paused = 1 ] && [ $a -gt 2500 ]; then docker unpause $C >/dev/null && paused=0 && echo "  $(date -u +%T) resumed (avail $a MB)"; fi
    sleep 3
  done
  rc=$(docker inspect -f '{{.State.ExitCode}}' $C); oom=$(docker inspect -f '{{.State.OOMKilled}}' $C)
  docker logs --tail 5 $C 2>&1 | sed 's/^/  log: /'; docker rm $C >/dev/null
  echo "rank $g rc=$rc oom=$oom $(date -u +%T) $(ls -la $O/rank-cache | grep rank${g}of4)"
  [ "$rc" = 0 ] || { echo "STOP: rank $g failed"; exit 1; }
done
ls -la $O/rank-cache; sha256sum $O/dsv41_token_map.json
echo "ALL_DONE $(date -u +%T)"
