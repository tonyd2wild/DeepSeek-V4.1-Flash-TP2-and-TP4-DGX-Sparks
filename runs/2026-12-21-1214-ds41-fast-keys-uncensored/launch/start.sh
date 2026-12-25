#!/bin/bash
# Head node (rank 0). Engine on 127.0.0.1:8199, front_door.py on 0.0.0.0:8000 (no login: trusted network only).
set -u
T=${LANE_DIR:?set LANE_DIR}; C=$T/cluster.conf; cd "$T" || exit 1
# Only if workers read weights over NFS from this node. The default of 8 threads was too slow for the Engram reads.
sudo -n rpc.nfsd 32
timeout 900 bash "$T/ds41-fast/scripts/cluster_4x_start.sh" --config "$C" 2>&1 | tail -7
curl -sf -m 15 127.0.0.1:8199/health_generate || { echo "ENGINE NOT UP"; exit 1; }
pkill -f front_door_loop; pkill -f "front_door.py 8000"; sleep 1
setsid nohup bash -c ": front_door_loop; while true; do python3 $T/front_door.py 8000 8199; sleep 1; done" >> "$T/front_door.log" 2>&1 < /dev/null &
sleep 2; curl -sf -m 5 127.0.0.1:8000/health && echo " LIVE on :8000"
