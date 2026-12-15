#!/bin/bash
# stop_tf1214n.sh (on Reddie as tonyspark2): remove container tp4-lane on all four nodes (the 1214 native TF lane; also
# stops the 1017 TF lane if that is what runs, same container name). Starts nothing.
T=/var/tmp/tf1214n
[ -s $T/config-run.env ] || sed -e "s/__POOL__/16777216/g" $T/config.env > $T/config-run.env
DSV41_CONFIG=$T/config-run.env bash $T/recipe/scripts/serve.sh stop
source $T/config-run.env; read -ra N <<< "$NODES"
for h in "${N[@]}"; do echo "$h: $(ssh -n -o BatchMode=yes -o ConnectTimeout=10 $h "docker ps --format '{{.Names}}' | grep -x tp4-lane || echo tp4-lane gone")"; done
