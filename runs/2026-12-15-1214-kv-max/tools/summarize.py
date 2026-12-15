#!/usr/bin/env python3
"""summarize.py: one JSON row per archived KV-max step in /var/tmp/kvmax1215/<lane>-<pool>-<UTC>/ (pool_up log + mem samples).
Nodes are reported as node0 (head, rank 0) .. node3 in the config's NODES order (the user part of each user@address)."""
import glob, json, os, re, sys
ORDER = [h.split("@")[0] for h in re.search(r'^NODES="([^"]+)"', open("/var/tmp/exl1214k/config-run.env").read(), re.M).group(1).split()]
rows = []
for d in sorted(glob.glob("/var/tmp/kvmax1215/*-*-2026*")):
    lane, pool = os.path.basename(d).split("-")[:2]
    logs = glob.glob(d + "/pool_up_*.log")
    if not logs: continue
    t = open(logs[0]).read()
    r = {"lane": lane, "pool": int(pool), "dir": os.path.basename(d)}
    m = re.search(r"== (\S+) stop", t); r["stop"] = m and m.group(1)
    dates24 = re.findall(r"^\w{3} \w{3} +\d+ (\d\d):(\d\d):(\d\d) ([AP]M) UTC", t, re.M)
    def h24(x): hh, mm, ss, ap = x; hh = int(hh) % 12 + (12 if ap == "PM" else 0); return "%02d:%s:%s" % (hh, mm, ss)
    r["up"] = h24(dates24[-1]) if dates24 else None
    m = re.search(r"^start rc=(\d+)", t, re.M); r["start_rc"] = m and int(m.group(1))
    r["idle_MiB"] = {}
    for n, v in re.findall(r"^idle (\w+)@\S+: avail_MiB (\d+)", t, re.M): r["idle_MiB"]["node%d" % ORDER.index(n)] = int(v)
    m = re.search(r"model ([0-9.]+) GiB; 16 streams", t); r["rank0_model_GiB"] = m and float(m.group(1))
    r["checks_all_pass"] = "ALL PASS" in t
    r["check_lines"] = len(re.findall(r"^PASS ", t, re.M)); r["check_fail"] = len(re.findall(r"^FAIL ", t, re.M))
    m = re.search(r"answered (\d+) / refused (\d+) of 8", t); r["probe"] = m and "%s/8" % m.group(1)
    r["errors"] = [int(x) for x in re.findall(r"errors: (\d+)", t)]
    m = re.search(r"burst ok=(\d+)/16", t); r["burst"] = m and "%s/16" % m.group(1)
    r["quick_323"] = t.count("'323'")
    ms = glob.glob(d + "/mem_samples_*.txt"); mins = {}; n = 0
    cut = None
    for line in (open(ms[0]) if ms else []):
        p = line.split()
        if not p or (cut and p[0] > cut): continue
        n += 1
        for kv in p[1:]:
            k, v = kv.split("=")
            if v.isdigit(): key = "node%d" % ORDER.index(k); mins[key] = min(mins.get(key, 10**9), int(v))
    r["min_MiB"] = mins; r["samples"] = n
    r["done"] = "DONE" in t; r["failed_start"] = "START FAILED" in t
    allmin = min(mins.values()) if mins else None
    r["pass"] = bool(r["start_rc"] == 0 and r["checks_all_pass"] and r["check_fail"] == 0 and r["probe"] == "8/8" and r["burst"] == "16/16"
                     and len(r["errors"]) == 4 and sum(r["errors"]) == 0 and r["quick_323"] >= 3 and allmin is not None and allmin >= 6.0 * 1024)
    rows.append(r)
for r in rows: print(json.dumps(r))
