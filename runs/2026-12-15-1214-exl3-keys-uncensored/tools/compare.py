#!/usr/bin/env python3
"""compare.py A.json B.json [OUT.md]: side-by-side of two v41bench_tf.py runs (A = tf1214k, B = exl1214)."""
import json, statistics as st, sys

A = json.load(open(sys.argv[1]))
B = json.load(open(sys.argv[2]))
la, lb = A["label"], B["label"]
CATS = ["coding", "json", "narrative", "prose", "math", "reasoning", "summary", "format"]


def cell(r, c, cat, key):
    for b in r["batches"]:
        if b["c"] == c and b["category"] == cat:
            return b[key]
    return None


def pct(a, b):
    return f"{(b / a - 1) * 100:+.1f}%" if a and b else ""


out = [f"# {la} vs {lb}", "", f"{la}: {A['notes']} ({A['started']})", f"{lb}: {B['notes']} ({B['started']})", ""]
out += ["## C1 per-stream tok/s by category", "", f"| category | {la} | {lb} | change |", "|---|---|---|---|"]
for cat in CATS + ["ceiling_count"]:
    a, b = cell(A, 1, cat, "per_stream_tok_s"), cell(B, 1, cat, "per_stream_tok_s")
    out.append(f"| {cat} | {a} | {b} | {pct(a, b)} |")
ha = {h["level"]: h for h in A["headline"]}
hb = {h["level"]: h for h in B["headline"]}
out += ["", "## By concurrency (8 categories, ceiling excluded)", "",
        f"| C | {la} agg | {lb} agg | agg change | {la} per-stream | {lb} per-stream | {la} TTFT s | {lb} TTFT s |",
        "|---|---|---|---|---|---|---|---|"]
for lv in sorted(set(ha) | set(hb), key=lambda x: int(x[1:])):
    a, b = ha.get(lv, {}), hb.get(lv, {})
    out.append(f"| {lv} | {a.get('agg_tok_s')} | {b.get('agg_tok_s')} | {pct(a.get('agg_tok_s'), b.get('agg_tok_s'))} | "
               f"{a.get('per_stream_tok_s')} | {b.get('per_stream_tok_s')} | {a.get('ttft_mean_s')} | {b.get('ttft_mean_s')} |")
pa = {p["target"]: p for p in A["prefill"]}
pb = {p["target"]: p for p in B["prefill"]}
out += ["", "## Cold prefill", "", f"| target | prompt tokens | {la} TTFT s | {lb} TTFT s | {la} tok/s | {lb} tok/s | change |",
        "|---|---|---|---|---|---|---|"]
for t in sorted(set(pa) | set(pb)):
    a, b = pa.get(t, {}), pb.get(t, {})
    out.append(f"| {t} | {a.get('prompt_tokens')} / {b.get('prompt_tokens')} | {a.get('ttft_s')} | {b.get('ttft_s')} | "
               f"{a.get('prefill_tok_s')} | {b.get('prefill_tok_s')} | {pct(a.get('prefill_tok_s'), b.get('prefill_tok_s'))} |")
out += ["", "## Per-stream tok/s by category and concurrency", ""]
for lab, r in ((la, A), (lb, B)):
    lv = sorted({b["c"] for b in r["batches"]})
    out += [f"### {lab}", "", "| category | " + " | ".join(f"C{c}" for c in lv) + " |", "|---|" + "---|" * len(lv)]
    for cat in CATS + ["ceiling_count"]:
        out.append(f"| {cat} | " + " | ".join(str(cell(r, c, cat, "per_stream_tok_s")) for c in lv) + " |")
    out.append("")
text = "\n".join(out) + "\n"
print(text)
if len(sys.argv) > 3:
    open(sys.argv[3], "w").write(text)
