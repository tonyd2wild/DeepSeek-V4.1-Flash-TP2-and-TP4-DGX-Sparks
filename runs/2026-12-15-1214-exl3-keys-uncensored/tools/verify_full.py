#!/usr/bin/env python3
"""verify_full.py PATCHED STOCK MANIFEST: full byte check of a patched rank file against the stock one.
Every byte outside the manifest's rows must equal stock; every manifest row must equal its blob; reports how many rows
differ from stock. Reads both files in full with fadvise(DONTNEED), so the page cache does not grow. Exit 0 = PASS."""
import json, os, sys, time
dst, src, man = sys.argv[1:4]
rows = sorted(json.load(open(man)), key=lambda r: r["off"])
bdir = os.path.dirname(man)
size = os.path.getsize(src)
res = {"file": os.path.basename(dst), "size_equal": os.path.getsize(dst) == size, "rows": len(rows),
       "rows_equal_blob": 0, "rows_differ_from_stock": 0, "unpatched_bytes_compared": 0, "unpatched_spans_differ": 0}
fs, fd = os.open(src, os.O_RDONLY), os.open(dst, os.O_RDONLY)
CH = 64 << 20
bs, bd = bytearray(CH), bytearray(CH)

def rd(f, buf, n, off):
    mv, got = memoryview(buf)[:n], 0
    while got < n:
        r = os.preadv(f, [mv[got:]], off + got)
        assert r > 0, ("short read", off + got)
        got += r
    os.posix_fadvise(f, off, n, os.POSIX_FADV_DONTNEED)
    return mv

spans, pos = [], 0
for r in rows:
    assert r["off"] >= pos, "overlapping rows"
    spans.append(("same", pos, r["off"] - pos)); spans.append(("row", r["off"], r)); pos = r["off"] + r["nbytes"]
spans.append(("same", pos, size - pos))
t0 = time.time()
for kind, off, x in spans:
    if kind == "row":
        blob = open(os.path.join(bdir, x["file"]), "rb").read()
        assert len(blob) == x["nbytes"]
        n = x["nbytes"]; p = 0; eq_blob = True; diff_stock = False
        while p < n:
            k = min(CH, n - p)
            a, b = rd(fd, bd, k, off + p), rd(fs, bs, k, off + p)
            eq_blob &= a == memoryview(blob)[p:p + k]
            diff_stock |= a != b
            p += k
        res["rows_equal_blob"] += eq_blob; res["rows_differ_from_stock"] += diff_stock
        continue
    p, end = off, off + x
    while p < end:
        k = min(CH, end - p)
        if rd(fd, bd, k, p) != rd(fs, bs, k, p):
            res["unpatched_spans_differ"] += 1
            print("UNPATCHED BYTES DIFFER near", p, flush=True)
        res["unpatched_bytes_compared"] += k
        p += k
os.close(fs); os.close(fd)
res["patched_bytes"] = sum(r["nbytes"] for r in rows)
res["covered_all_bytes"] = res["unpatched_bytes_compared"] + res["patched_bytes"] == size
res["seconds"] = round(time.time() - t0, 1)
res["PASS"] = (res["size_equal"] and res["covered_all_bytes"] and res["rows_equal_blob"] == len(rows)
               and res["unpatched_spans_differ"] == 0)
print(json.dumps(res), flush=True)
sys.exit(0 if res["PASS"] else 1)
