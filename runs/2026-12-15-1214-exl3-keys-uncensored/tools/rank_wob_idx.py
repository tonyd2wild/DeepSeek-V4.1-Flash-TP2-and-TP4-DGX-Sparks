#!/usr/bin/env python3
# rank_wob_idx.py RANKFILE OUT.json: the attn.wo_b rows of layers 10-35 (tr/suh/svh slices) from a TensorFold rank file's
# own index (footer: JSON rows [key, dtype, shape, offset, bytes], u64 index offset, magic TFDSRK01). Read-only.
import hashlib, json, os, struct, sys
p, out = sys.argv[1], sys.argv[2]
fd = os.open(p, os.O_RDONLY); size = os.fstat(fd).st_size
tail = os.pread(fd, 16, size - 16); assert tail[8:] == b"TFDSRK01", "no magic"
at = struct.unpack("<Q", tail[:8])[0]; body = os.pread(fd, size - 16 - at, at); os.close(fd)
rows = json.loads(body); sha20 = hashlib.sha256(body).hexdigest()[:20]
assert sha20 in os.path.basename(p), (sha20, p)
sel = []
for name, dt, shape, off, nb in rows:
    base, *rest = name.split("|"); q = base.split(".")
    if len(q) == 4 and q[0] == "layers" and q[2] == "attn" and q[3] == "wo_b" and 10 <= int(q[1]) <= 35:
        sel.append({"layer": int(q[1]), "rest": "|".join(rest), "off": off, "nbytes": nb, "name": name, "dtype": dt, "shape": shape})
assert len(sel) == 78 and sum(r["nbytes"] for r in sel) == 204818432, (len(sel), sum(r["nbytes"] for r in sel))
json.dump(sel, open(out, "w"))
print(os.path.basename(p), "index", sha20, "rows", len(rows), "wo_b L10-35 rows", len(sel), "bytes", sum(r["nbytes"] for r in sel))
