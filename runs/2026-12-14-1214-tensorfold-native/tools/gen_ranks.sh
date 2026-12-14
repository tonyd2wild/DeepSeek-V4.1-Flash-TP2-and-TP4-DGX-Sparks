#!/bin/bash
# gen_ranks.sh (Reddie, tonyspark2): the four native weight files of DeepSeek-V4.1-Flash-1214 for the TF native lane, one
# rank at a time, in a container capped at 4 GiB memory, 4 CPUs and 500 MB/s disk each way (vLLM :8000 keeps serving).
# Out: /var/tmp/models/tf1214n-cache/rank-cache (NFS-exported, so Asusi/Spark4 read theirs at load) + the token map.
M=/var/tmp/models/DeepSeek-V4.1-Flash-1214; O=/var/tmp/models/tf1214n-cache; E=/var/tmp/tf1214n/engine-bin
IMG=nvcr.io/nvidia/pytorch:26.07-py3
mkdir -p $O/rank-cache
[ -s $O/dsv41_token_map.json ] || cp /var/tmp/tf4/cache/dsv41_token_map.json $O/dsv41_token_map.json  # tokenizer.json + config.json byte-identical to 1017
echo "start $(date -u +%T)"
for g in 0 1 2 3; do
  if ls $O/rank-cache/rank${g}of4-*.bin >/dev/null 2>&1; then echo "rank $g: already there"; continue; fi
  echo "rank $g: $(date -u +%T), $(df -BG --output=avail /var/tmp | tail -1) free, $(free -g | awk '/^Mem:/{print $7}') GiB avail"
  docker run --rm --name tf1214n-rankcache --network none --memory 4g --memory-swap 4g --cpus 4 \
    --device-read-bps /dev/nvme0n1:500mb --device-write-bps /dev/nvme0n1:500mb --user $(id -u):$(id -g) \
    -v $M:/model:ro -v $O:/out -v $E:/engine:ro --entrypoint /engine/tf-dsv41-rank-cache $IMG /model /out/rank-cache $g 4 --parity
  rc=$?; echo "rank $g rc=$rc $(date -u +%T) $(ls -la $O/rank-cache | grep rank${g}of4)"
  [ $rc = 0 ] || { echo "STOP: rank $g failed"; exit 1; }
done
ls -la $O/rank-cache; sha256sum $O/dsv41_token_map.json
echo "ALL_DONE $(date -u +%T)"
