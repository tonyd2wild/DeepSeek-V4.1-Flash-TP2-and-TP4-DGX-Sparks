#!/bin/bash
# stop_tf1214k.sh = stop_tf1214p.sh on config-k-run.env (removes tp4-lane on the four nodes, whichever lane it is).
# stop_tf1214p.sh (on the head node, rank 0): remove container tp4-lane on all four nodes. That is the tf1214p lane, and
# equally tf1214n or the 1017 TF lane if one of those is what runs (all use the name tp4-lane). Starts nothing.
T=/var/tmp/tf1214p
[ -s $T/config-k-run.env ] || sed -e "s/__POOL__/16777216/g" $T/config-k.env > $T/config-k-run.env
DSV41_CONFIG=$T/config-k-run.env bash $T/recipe/scripts/serve.sh stop
source $T/config-k-run.env; read -ra N <<< "$NODES"
for h in "${N[@]}"; do echo "$h: $(ssh -n -o BatchMode=yes -o ConnectTimeout=10 $h "docker ps --format '{{.Names}}' | grep -x tp4-lane || echo tp4-lane gone")"; done
