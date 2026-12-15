#!/usr/bin/env python3
# traffic_sampler.py OUT LOG: every second, :8000 /health live numbers + how many POSTs from addresses other than
# 127.0.0.1 the rank-0 log holds so far (outside traffic). Stops when OUT.stop exists.
import json, os, sys, time, urllib.request
out, log = sys.argv[1], sys.argv[2]
f = open(out, "a")
f.write("utc\tconnections\twaiting\tdecode_tok_s\tprefill_tok_s\toutside_posts_total\n"); f.flush()
pos, outside = 0, 0
while not os.path.exists(out + ".stop"):
    try:
        h = json.load(urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3))["live"]
    except Exception as e:
        h = {"connections": "ERR", "waiting": "", "decode_tokens_per_second": "", "prefill_tokens_per_second": ""}
    try:
        with open(log, "rb") as lf:
            lf.seek(pos); chunk = lf.read(); pos += len(chunk)
        for line in chunk.decode("utf-8", "ignore").splitlines():
            if '"POST ' in line and "] 127.0.0.1 " not in line:
                outside += 1
    except Exception:
        pass
    f.write(f"{time.strftime('%H:%M:%S', time.gmtime())}\t{h['connections']}\t{h['waiting']}\t{h['decode_tokens_per_second']}\t{h['prefill_tokens_per_second']}\t{outside}\n"); f.flush()
    time.sleep(1)
