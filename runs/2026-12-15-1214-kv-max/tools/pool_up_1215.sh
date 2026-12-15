#!/bin/bash
# pool_up_1215.sh POOL (head node, rank 0): the KV-max test for exl1214k at one pool. stop the lane -> start at POOL -> MemAvailable
# on every node -> post checks (post_checks_exl1214k.sh) with a MemAvailable sampler on all four nodes + a 16-parallel chat burst.
# The burst waits on its own curl PIDs only (a bare `wait` would also wait on the sampler, which stops after it).
T=/var/tmp/exl1214k; P=${1:-29360128}; L=$T/logs/pool_up_$P.log; cd $T
source $T/config-run.env; read -ra N <<< "$NODES"
sample() { while [ -f $T/logs/.sampling ]; do l="$(date -u +%T)"; for h in "${N[@]}"; do a=$(ssh -n -o BatchMode=yes -o ConnectTimeout=5 $h "free -m | awk \"/^Mem:/{print \\\$7}\""); l="$l ${h%%@*}=$a"; done; echo "$l" >> $T/logs/mem_samples_$P.txt; sleep 2; done; }
{ echo "== $(date -u +%FT%TZ) stop"; bash $T/stop_exl1214k.sh
  echo "== $(date -u +%FT%TZ) start pool=$P"; bash $T/start_exl1214k.sh $P; rc=$?; echo "start rc=$rc"
  [ $rc -eq 0 ] || { echo "START FAILED"; exit 1; }
  for h in "${N[@]}"; do echo "idle $h: $(ssh -n -o BatchMode=yes $h "free -m | awk \"/^Mem:/{print \\\"avail_MiB \\\" \\\$7}\"")"; done
  grep -h -i -E "pool|window|left after|GiB" $LOG_DIR/tp4-lane.log 2>/dev/null | tail -8
  : > $T/logs/mem_samples_$P.txt; touch $T/logs/.sampling; sample & SP=$!
  echo "== $(date -u +%FT%TZ) post checks"; bash $T/post_checks_exl1214k.sh
  echo "== $(date -u +%FT%TZ) 16-parallel burst"
  for i in $(seq 1 16); do curl -s -m 300 -H "Content-Type: application/json" http://127.0.0.1:8000/v1/chat/completions -d "{\"model\":\"deepseek-v4.1-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a 400-word story about a robot number $i learning to cook.\"}],\"max_tokens\":600,\"temperature\":0.7,\"chat_template_kwargs\":{\"enable_thinking\":false}}" -o $T/logs/burst_$i.json & BP="$BP $!"; done; wait $BP
  ok=0; for i in $(seq 1 16); do python3 -c "import json;d=json.load(open(\"$T/logs/burst_$i.json\"));assert d[\"choices\"][0][\"message\"][\"content\"]" 2>/dev/null && ok=$((ok+1)); done; echo "burst ok=$ok/16"
  rm -f $T/logs/.sampling; wait $SP
  echo "== min avail MiB during checks+burst:"; python3 - $T/logs/mem_samples_$P.txt <<PY
import sys; mins={}
for line in open(sys.argv[1]):
    for kv in line.split()[1:]:
        k,v=kv.split("="); 
        if v.isdigit(): mins[k]=min(mins.get(k,10**9),int(v))
print({k:round(v/1024,2) for k,v in mins.items()}, "samples", sum(1 for _ in open(sys.argv[1])))
PY
  echo "== $(date -u +%FT%TZ) DONE"
} > $L 2>&1
