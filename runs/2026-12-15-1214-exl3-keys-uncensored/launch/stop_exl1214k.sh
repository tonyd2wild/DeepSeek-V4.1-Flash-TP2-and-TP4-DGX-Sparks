#!/bin/bash
# stop_exl1214k.sh (on the head node, rank 0): remove container tp4-lane on all four nodes (whichever lane it is: exl1214k, exl1214,
# tf1214k/p/n all use the name tp4-lane). Starts nothing. Back to tf1214k: bash /var/tmp/tf1214p/start_tf1214k.sh
T=/var/tmp/exl1214k
[ -s $T/config-run.env ] || sed -e "s/__POOL__/16777216/g" $T/config.env > $T/config-run.env
DSV41_CONFIG=$T/config-run.env bash $T/recipe/scripts/serve.sh stop
source $T/config-run.env; read -ra N <<< "$NODES"
for h in "${N[@]}"; do echo "$h: $(ssh -n -o BatchMode=yes -o ConnectTimeout=10 $h "docker ps --format '{{.Names}}' | grep -x tp4-lane || echo tp4-lane gone")"; done
