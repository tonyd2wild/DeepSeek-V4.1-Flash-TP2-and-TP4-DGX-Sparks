#!/bin/bash
# engram_chain_1214.sh (Asusi): node-local Engram rows for DeepSeek-V4.1-Flash-1214, one worker at a time, 400 MB/s.
# = engram_chain_1017.sh with S/D pointed at 1214. Ranges unchanged: the 1214 tables have the same row counts
# (layers.1 384006168, layers.14 384016682, fp8 256 B + e8m0 8 B per row; shards 47/48) and the same TP4 layout.
# About 47.2 GiB written per worker (sparse files, apparent size 203 GB). Needs shards 47+48 and the index complete on Reddie.
J="ssh -i $HOME/.ssh/id_ed25519_shared -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15"
S=/mnt/reddie-models/DeepSeek-V4.1-Flash-1214
D=/var/tmp/engram-local/DeepSeek-V4.1-Flash-1214
echo "start $(date -u +%T)"
$J tonyspark4@192.168.192.4 "python3 ~/engram_local.py $S $D 1:96000564:192001740 14:96003054:192007016 --mbps=400"; echo "spark4 exit=$? $(date -u +%T)"
python3 ~/engram_local.py $S $D 1:192001740:288003654 14:192007016:288011564 --mbps=400; echo "asusi exit=$? $(date -u +%T)"
$J tonyspark1@192.168.192.1 "python3 ~/engram_local.py $S $D 1:288003654:384006168 14:288011564:384016682 --mbps=400"; echo "bluey exit=$? $(date -u +%T)"
echo "ENGRAM CHAIN DONE $(date -u +%T)"
