#!/bin/bash
# swap_to_exl1214k.sh [POOL] (head node, rank 0): :8000 tf1214k (native, uncensored) -> exl1214k (EXL3 4.0bpw + Keys
# 1214 wo_b, uncensored), same ids/port/engine, pool 16777216 by default. Logs times (UTC), memory per node before and
# after the stop, then /health, the model ids and one 17*19 answer. Back: bash /var/tmp/exl1214k/swap_back_tf1214k.sh
T=/var/tmp/exl1214k; P=${1:-16777216}
NODES=$(source $T/config.env; echo "$NODES")   # the four nodes, rank 0 first
echo "SWAP_BEGIN $(date -u +%FT%TZ)"
for h in $NODES; do echo "pre $h: $(ssh -n -o BatchMode=yes $h 'free -m | awk "/^Mem:/{print \"avail_MB=\" \$7}"')"; done
echo "live before: $(curl -s -m 5 http://127.0.0.1:8000/health | head -c 400)"
echo "STOP_TF1214K_BEGIN $(date -u +%FT%TZ)"
bash /var/tmp/tf1214p/stop_tf1214k.sh
echo "STOP_TF1214K_DONE $(date -u +%FT%TZ) (outage starts)"
sleep 5
for h in $NODES; do echo "stopped $h: $(ssh -n -o BatchMode=yes $h 'free -m | awk "/^Mem:/{print \"avail_MB=\" \$7}"')"; done
echo "START_EXL1214K_BEGIN $(date -u +%FT%TZ)"
bash $T/start_exl1214k.sh $P
rc=$?
echo "START_EXL1214K_DONE rc=$rc $(date -u +%FT%TZ)"
echo "health: $(curl -s -m 10 http://127.0.0.1:8000/health | head -c 300)"
echo "models: $(curl -s -m 10 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print([m["id"] for m in json.load(sys.stdin)["data"]])')"
echo "17*19: $(curl -s -m 60 -H 'Content-Type: application/json' http://127.0.0.1:8000/v1/chat/completions -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"What is 17*19? Reply with just the number."}],"max_tokens":16,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' | python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])')"
echo "SWAP_END $(date -u +%FT%TZ)"
