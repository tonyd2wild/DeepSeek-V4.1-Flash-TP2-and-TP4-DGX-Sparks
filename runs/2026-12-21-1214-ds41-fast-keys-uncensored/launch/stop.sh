#!/bin/bash
# Wait for memory to be free on all four nodes before starting another lane.
T=${LANE_DIR:?set LANE_DIR}
pkill -f front_door_loop; pkill -f "front_door.py 8000"
timeout 180 bash "$T/ds41-fast/scripts/cluster_4x_stop.sh" --config "$T/cluster.conf" 2>&1 | tail -6
