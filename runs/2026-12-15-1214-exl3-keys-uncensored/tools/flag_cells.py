#!/usr/bin/env python3
"""flag_cells.py BENCH_TS TRAFFIC_TSV: per bench cell, whether outside traffic was on :8000 while it ran
(more open connections than the cell's own streams, or a new outside POST), from the 1 s sampler."""
import re, sys
ts = [l.rstrip("\n") for l in open(sys.argv[1])]
tr = [l.rstrip("\n").split("\t") for l in open(sys.argv[2])][1:]
tr = [r for r in tr if len(r) == 6]
prev = None
for l in ts:
    m = re.match(r"(\d\d:\d\d:\d\d) +(C(\d) (\S+) .*|prefill +(\d+):.*|\[.*\] warmup)", l)
    if not m:
        continue
    t = m.group(1)
    if prev and (m.group(3) or m.group(5)):
        c = int(m.group(3)) if m.group(3) else 1
        win = [r for r in tr if prev <= r[0] <= t]
        conns = [int(r[1]) for r in win if r[1].isdigit()]
        posts = [int(r[5]) for r in win]
        extra = max(conns) - c if conns else None
        newp = (max(posts) - min(posts)) if posts else None
        name = f"C{m.group(3)} {m.group(4)}" if m.group(3) else f"prefill {m.group(5)}"
        flag = "OUTSIDE" if (extra and extra > 0) or (newp and newp > 0) else "clean"
        print(f"{name:22s} {prev}-{t}  max_extra_conns={extra} new_outside_posts={newp}  {flag}")
    prev = t
