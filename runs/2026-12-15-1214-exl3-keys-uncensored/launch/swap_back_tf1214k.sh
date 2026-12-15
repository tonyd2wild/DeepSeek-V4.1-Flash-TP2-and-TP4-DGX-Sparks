#!/bin/bash
# swap_back_tf1214k.sh (head node, rank 0): :8000 exl1214k -> tf1214k (native, uncensored, pool 16777216), then
# /health, ids, 17*19. Logs times (UTC). Same as: bash /var/tmp/exl1214k/stop_exl1214k.sh && bash /var/tmp/tf1214p/start_tf1214k.sh 16777216
echo "BACK_BEGIN $(date -u +%FT%TZ)"
bash /var/tmp/exl1214k/stop_exl1214k.sh
echo "STOP_EXL1214K_DONE $(date -u +%FT%TZ) (outage starts)"
sleep 5
echo "START_TF1214K_BEGIN $(date -u +%FT%TZ)"
bash /var/tmp/tf1214p/start_tf1214k.sh 16777216
rc=$?
echo "START_TF1214K_DONE rc=$rc $(date -u +%FT%TZ)"
echo "health: $(curl -s -m 10 http://127.0.0.1:8000/health | head -c 300)"
echo "models: $(curl -s -m 10 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print([m["id"] for m in json.load(sys.stdin)["data"]])')"
echo "17*19: $(curl -s -m 60 -H 'Content-Type: application/json' http://127.0.0.1:8000/v1/chat/completions -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"What is 17*19? Reply with just the number."}],"max_tokens":16,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' | python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])')"
echo "BACK_END $(date -u +%FT%TZ)"
