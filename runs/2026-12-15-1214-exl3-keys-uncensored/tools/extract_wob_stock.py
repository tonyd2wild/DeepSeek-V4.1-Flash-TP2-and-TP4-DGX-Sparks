#!/usr/bin/env python3
# extract_wob_stock.py OUT: byte copies of the ORIGINAL 1214 attn.wo_b (weight F8_E4M3 + scale F8_E8M0) of layers 10-35,
# the tensors the Keys 1214 sidecar replaces, into one safetensors file, the stock reference of measure_wob.py. Read-only.
import json, os, struct, sys
SRC = "/var/tmp/models/DeepSeek-V4.1-Flash-1214"; OUT = sys.argv[1]
idx = json.load(open(SRC + "/model.safetensors.index.json"))["weight_map"]
names = [f"layers.{l}.attn.wo_b.{p}" for l in range(10, 36) for p in ("weight", "scale")]
def hdr(p):
    f = open(p, "rb"); n = struct.unpack("<Q", f.read(8))[0]; return json.loads(f.read(n)), 8 + n
ts = []
for nm in names:
    p = SRC + "/" + idx[nm]; h, base = hdr(p); t = h[nm]; a, b = t["data_offsets"]
    fd = os.open(p, os.O_RDONLY); data = os.pread(fd, b - a, base + a)
    os.posix_fadvise(fd, base + a, b - a, os.POSIX_FADV_DONTNEED); os.close(fd); assert len(data) == b - a
    ts.append((nm, t["dtype"], t["shape"], data))
H, off = {}, 0
for nm, dt, sh, d in ts:
    H[nm] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(d)]}; off += len(d)
hb = json.dumps(H, separators=(",", ":")).encode(); hb += b" " * (-len(hb) % 8)
with open(OUT, "wb") as f:
    f.write(struct.pack("<Q", len(hb))); f.write(hb)
    for t in ts: f.write(t[3])
print("wrote", OUT, len(ts), "tensors", off, "bytes")
