#!/bin/bash
# Head node (rank 0). Engine on 127.0.0.1:8199, front_door.py on 0.0.0.0:8000 (no login: trusted network only).
# Optional split-host dual nconnect=16 NFS setup is included for clusters where one worker reads its
# Engram shards over NFS from rank 0 (L1) and rank 3 (L14). Clusters with local Engram on all 4 nodes can omit it.
set -euo pipefail
T=${LANE_DIR:?set LANE_DIR}
C=$T/cluster.conf
cd "$T"

# Ensure nfsd=32 on NFS servers (boot default is 8, which bottlenecks Engram prefill reads).
sudo -n rpc.nfsd 32
if [ -n "${RANK3_SSH:-}" ]; then
  ssh -n -o BatchMode=yes "$RANK3_SSH" "sudo -n rpc.nfsd 32" || true
fi

# Optional: idempotently mount dual nconnect=16 NFS on rank 1 (opposite NFS versions prevent client trunking).
if [ -n "${RANK1_SSH:-}" ] && [ -n "${RANK0_IP:-}" ] && [ -n "${RANK3_IP:-}" ]; then
  ssh -n -o BatchMode=yes "$RANK1_SSH" "
    set -euo pipefail
    sudo -n mkdir -p /mnt/head-v4-nc16 /mnt/rank3-v3-nc16
    mountpoint -q /mnt/head-v4-nc16  || sudo -n mount -t nfs4 -o ro,vers=4.2,proto=tcp,nconnect=16,nosharecache,rsize=1048576,wsize=1048576,hard ${RANK0_IP}:/var/tmp/models /mnt/head-v4-nc16
    mountpoint -q /mnt/rank3-v3-nc16 || sudo -n mount -t nfs  -o ro,vers=3,proto=tcp,nconnect=16,nosharecache,rsize=1048576,wsize=1048576,hard ${RANK3_IP}:/var/tmp/models /mnt/rank3-v3-nc16
    ln -sfn /mnt/head-v4-nc16/<PACK_SUBDIR>/engram_L1_rank1.bin '$T/pack/engram_L1_rank1.bin'
    ln -sfn /mnt/rank3-v3-nc16/<R1_L14_SUBDIR>/engram_L14_rank1.bin '$T/pack/engram_L14_rank1.bin'
  "
fi

timeout 900 bash "$T/ds41-fast/scripts/cluster_start.sh" --config "$C" 2>&1 | tail -10
curl -sf -m 15 127.0.0.1:8199/health_generate || { echo "ENGINE NOT UP"; exit 1; }
pkill -f front_door_loop || true
pkill -f "front_door.py 8000" || true
sleep 1
setsid nohup bash -c ": front_door_loop; while true; do python3 $T/front_door.py 8000 8199; sleep 1; done" >> "$T/front_door.log" 2>&1 < /dev/null &
sleep 2
curl -sf -m 5 127.0.0.1:8000/health && echo " LIVE on :8000"
