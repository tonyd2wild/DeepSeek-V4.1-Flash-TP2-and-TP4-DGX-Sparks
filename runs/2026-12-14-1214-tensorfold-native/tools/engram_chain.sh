#!/bin/bash
# engram_chain.sh (Reddie, as tonyspark2): the 1214 Engram tables (shards 47+48 + index) for the TF native lane.
# Reddie: hardlinks (no bytes). Workers one at a time: copy_floor.py reads Reddie's copy over the fabric NFS mount,
# <= 400 MB/s, page cache dropped, refuses to leave under 40 GiB free; memory capped by a 3 GiB scope.
M=/var/tmp/models/DeepSeek-V4.1-Flash-1214; T=/var/tmp/tf1214n
J="ssh -i $HOME/.ssh/id_ed25519_shared -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15"
F="model-00047-of-00048.safetensors model-00048-of-00048.safetensors model.safetensors.index.json"
echo "start $(date -u +%T)"
mkdir -p $T/engram
for b in $F; do [ -e $T/engram/$b ] || ln $M/$b $T/engram/$b; done
ls -la $T/engram
for w in tonyspark1@192.168.192.1 tonyspark3@192.168.192.3 tonyspark4@192.168.192.4; do
  $J $w "mkdir -p $T/engram $T/logs" && scp -q -i $HOME/.ssh/id_ed25519_shared -o IdentitiesOnly=yes -o BatchMode=yes $T/copy_floor.py $w:$T/copy_floor.py || { echo "$w: setup failed"; continue; }
  for b in $F; do
    $J -n $w "timeout 10 test -f /mnt/reddie-models/DeepSeek-V4.1-Flash-1214/$b || { echo NFS_MISSING; exit 9; }; systemd-run --user --scope -q -p MemoryMax=3G nice -n 10 ionice -c3 python3 $T/copy_floor.py /mnt/reddie-models/DeepSeek-V4.1-Flash-1214/$b $T/engram --mbps=400 --floor-gib=40"
    rc=$?; echo "$w $b rc=$rc $(date -u +%T)"; [ $rc = 0 ] || break
  done
  echo "$w: $($J -n $w "stat -c '%s %n' $T/engram/* ; df -BG --output=avail /var/tmp | tail -1" | tr '\n' ' ')"
done
echo "ALL_DONE $(date -u +%T)"
