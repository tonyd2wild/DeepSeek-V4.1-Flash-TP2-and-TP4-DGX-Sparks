#!/bin/bash
T=${LANE_DIR:?set LANE_DIR}
cd "$T" || exit 1
pkill -f front_door_loop || true
pkill -f "front_door.py 8000" || true
timeout 180 bash "$T/ds41-fast/scripts/cluster_stop.sh" --config "$T/cluster.conf" 2>&1 | tail -8
