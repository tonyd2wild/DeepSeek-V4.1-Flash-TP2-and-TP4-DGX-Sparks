#!/usr/bin/env python3
"""kv_resume_check.py [LINES] (head node, 2026-12-15): sends one unique long prompt (numbered lines with random 6-digit codes, a
question about one line) to :8000 twice, thinking off, 8 tokens, temperature 0, and prints prompt tokens, cached tokens
(usage.prompt_tokens_details.cached_tokens), wall time and the answer for each send. The second send resumes from the state
the first one left in the KV pool if it is still there."""
import json, random, sys, time, urllib.request, uuid
n = int(sys.argv[1]) if len(sys.argv) > 1 else 2400
rnd = random.Random(); sid = uuid.uuid4().hex
codes = [rnd.randint(100000, 999999) for _ in range(n)]
ask = n * 2 // 3
body = "Session %s.\n" % sid + "".join("Line %04d: the code for this line is %d.\n" % (i, c) for i, c in enumerate(codes))
body += "\nWhat is the code on line %04d? Reply with just the code." % ask
req = {"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": body}], "max_tokens": 8, "temperature": 0,
       "chat_template_kwargs": {"enable_thinking": False}}
for k in (1, 2):
    t0 = time.time()
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", json.dumps(req).encode(),
                               {"Content-Type": "application/json"}), timeout=600)
    d = json.loads(r.read()); dt = time.time() - t0
    u = d.get("usage", {}); c = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    a = d["choices"][0]["message"]["content"].strip()
    print("send %d: prompt_tokens %s cached_tokens %s wall %.2f s answer %r want %d %s" % (k, u.get("prompt_tokens"), c, dt, a, codes[ask],
          "OK" if str(codes[ask]) in a else "MISS"), flush=True)
