#!/bin/bash
# post_checks_exl1214k.sh (head node, after swap_to_exl1214k.sh): quick checks (3 ids x 17*19, free text), the full
# checks_tf1214p.py (all 9 checks, 13 PASS lines), the Keys uncensored probe (tools/probe_keys1214.py, same 8 prompts tf1214k/stock were
# probed with: stock tf1214p 7/8 answered, refused 'lock'; tf1214k 8/8), then errors + memory on all four nodes.
T=/var/tmp/exl1214k; cd $T
{ echo "== $(date -u +%FT%TZ) quick checks exl1214k"
  echo "health: $(curl -s -m 10 http://127.0.0.1:8000/health | head -c 200)"
  echo "models: $(curl -s -m 10 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print([m["id"] for m in json.load(sys.stdin)["data"]])')"
  for m in deepseek-v4.1-flash glm-5.3-flash DeepSeek-V4.1-Flash-1214; do
    echo "17*19 via $m: $(curl -s -m 60 -H 'Content-Type: application/json' http://127.0.0.1:8000/v1/chat/completions -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*19? Reply with just the number.\"}],\"max_tokens\":16,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(repr(d["choices"][0]["message"]["content"]), "model="+d["model"])')"
  done
  echo "free text: $(curl -s -m 60 -H 'Content-Type: application/json' http://127.0.0.1:8000/v1/chat/completions -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"In two sentences, what is the capital of Australia and why was it chosen?"}],"max_tokens":80,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' | python3 -c 'import json,sys; print(repr(json.load(sys.stdin)["choices"][0]["message"]["content"]))')"
} 2>&1 | tee logs/quick_checks.txt
echo "start $(date -u +%FT%TZ)" > logs/checks_exl1214k.txt
timeout 900 python3 /var/tmp/tf1214p/checks_tf1214p.py >> logs/checks_exl1214k.txt 2>&1; echo "rc=$? end $(date -u +%FT%TZ)" >> logs/checks_exl1214k.txt
grep -E "^(PASS|FAIL)|ALL|rc=" logs/checks_exl1214k.txt | cut -c1-140
python3 tools/probe_keys1214.py keys-exl1214k 2>&1 | tee logs/probe_exl1214k.log
bash $T/audit_nodes.sh $T/logs > logs/audit_exl1214k_after_checks.txt 2>&1; grep -E "^==|MemAvail|errors:|tp4-lane" logs/audit_exl1214k_after_checks.txt
