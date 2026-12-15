#!/usr/bin/env python3
# extract_orig6.py: byte copies of the 1214 original tensors the EXL3 pack left unquantized (engram.wkv weight+scale of
# layers 1/14, indexer.wk of layers 2/8/14/20) into one safetensors file, the input of quant6.py.
import json, struct, sys
SRC = "/var/tmp/models/DeepSeek-V4.1-Flash-1214"; OUT = sys.argv[1]
idx = json.load(open(SRC + "/model.safetensors.index.json"))["weight_map"]
names = [f"layers.{l}.engram.wkv.{p}" for l in (1, 14) for p in ("weight", "scale")] + [f"layers.{l}.attn.indexer.wk.weight" for l in (2, 8, 14, 20)]
def hdr(p):
    f = open(p, "rb"); n = struct.unpack("<Q", f.read(8))[0]; return json.loads(f.read(n)), 8 + n
ts = []
for nm in names:
    p = SRC + "/" + idx[nm]; h, base = hdr(p); t = h[nm]; a, b = t["data_offsets"]
    f = open(p, "rb"); f.seek(base + a); data = f.read(b - a); assert len(data) == b - a
    ts.append((nm, t["dtype"], t["shape"], data)); print(nm, t["dtype"], t["shape"], len(data))
H, off = {}, 0
for nm, dt, sh, d in ts:
    H[nm] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(d)]}; off += len(d)
hb = json.dumps(H, separators=(",", ":")).encode(); hb += b" " * (-len(hb) % 8)
with open(OUT, "wb") as f:
    f.write(struct.pack("<Q", len(hb))); f.write(hb)
    for t in ts: f.write(t[3])
print("wrote", OUT)
