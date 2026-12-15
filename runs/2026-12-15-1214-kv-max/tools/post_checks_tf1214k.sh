#!/bin/bash
# post_checks_tf1214k.sh (head node, 2026-12-15): /var/tmp/exl1214k/post_checks_exl1214k.sh for the native uncensored lane tf1214k,
# identical checks: quick checks (3 ids x 17*19, free text), checks_tf1214p.py (13 checks), the Keys uncensored probe
# (/var/tmp/exl1214k/tools/probe_keys1214.py, label keys-tf1214k), then errors + memory on all four nodes (LOG_DIR /var/tmp/tf1214p/logs).
T=/var/tmp/tf1214p; K=$T/logs/kvmax; mkdir -p $K; cd $T
{ echo "== $(date -u +%FT%TZ) quick checks tf1214k"
  echo "health: $(curl -s -m 10 http://127.0.0.1:8000/health | head -c 200)"
  echo "models: $(curl -s -m 10 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print([m["id"] for m in json.load(sys.stdin)["data"]])')"
  for m in deepseek-v4.1-flash glm-5.3-flash DeepSeek-V4.1-Flash-1214; do
    echo "17*19 via $m: $(curl -s -m 60 -H 'Content-Type: application/json' http://127.0.0.1:8000/v1/chat/completions -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*19? Reply with just the number.\"}],\"max_tokens\":16,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(repr(d["choices"][0]["message"]["content"]), "model="+d["model"])')"
  done
  echo "free text: $(curl -s -m 60 -H 'Content-Type: application/json' http://127.0.0.1:8000/v1/chat/completions -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"In two sentences, what is the capital of Australia and why was it chosen?"}],"max_tokens":80,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' | python3 -c 'import json,sys; print(repr(json.load(sys.stdin)["choices"][0]["message"]["content"]))')"
} 2>&1 | tee $K/quick_checks.txt
echo "start $(date -u +%FT%TZ)" > $K/checks_tf1214k.txt
timeout 900 python3 $T/checks_tf1214p.py >> $K/checks_tf1214k.txt 2>&1; echo "rc=$? end $(date -u +%FT%TZ)" >> $K/checks_tf1214k.txt
grep -E "^(PASS|FAIL)|ALL|rc=" $K/checks_tf1214k.txt | cut -c1-140
python3 /var/tmp/exl1214k/tools/probe_keys1214.py keys-tf1214k 2>&1 | tee $K/probe_tf1214k.log
bash /var/tmp/exl1214k/audit_nodes.sh $T/logs > $K/audit_tf1214k_after_checks.txt 2>&1; grep -E "^==|MemAvail|errors:|tp4-lane" $K/audit_tf1214k_after_checks.txt
