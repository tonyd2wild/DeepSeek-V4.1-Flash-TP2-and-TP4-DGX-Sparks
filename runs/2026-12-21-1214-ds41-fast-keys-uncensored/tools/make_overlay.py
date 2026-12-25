#!/usr/bin/env python3
"""Plain-python port of Keys' apply_wo_b_index.py (no torch): hardlink stock 1214 shards into DST,
hardlink the Keys sidecar, remap L10-35 attn.wo_b(.weight/.scale) in weight_map. Never writes SRC."""
import json, os, shutil, struct, sys
from pathlib import Path
SRC, SIDE, DST = map(Path, sys.argv[1:4])   # stock checkpoint, Keys sidecar, new overlay folder
NAME = "wo_b_l10_35_1214.safetensors"
def hdr(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))
assert SRC.resolve() != DST.resolve()
if DST.exists():
    sys.exit(f"{DST} already exists, refusing")
idx = json.loads((SRC / "model.safetensors.index.json").read_text())
wm = idx["weight_map"]
sh = hdr(SIDE)
wanted = [f"layers.{l}.attn.wo_b{s}" for l in range(10, 36) for s in (".weight", ".scale")]
cache = {}
for n in wanted:
    if n not in sh: sys.exit(f"sidecar missing {n}")
    if n not in wm: sys.exit(f"stock index missing {n}")
    sf = wm[n]
    if sf not in cache: cache[sf] = hdr(SRC / sf)
    a, b = cache[sf][n], sh[n]
    if a["dtype"] != b["dtype"] or a["shape"] != b["shape"]:
        sys.exit(f"mismatch {n}: stock {a['dtype']} {a['shape']} vs sidecar {b['dtype']} {b['shape']}")
print("sanity ok: 52 tensors match dtype+shape, e.g.", wanted[0], sh[wanted[0]]["dtype"], sh[wanted[0]]["shape"])
DST.mkdir(parents=True)
for p in SRC.iterdir():
    d = DST / p.name
    if p.name == "model.safetensors.index.json": continue
    if p.is_dir(): shutil.copytree(p, d)
    elif p.name.startswith("model-") and p.name.endswith(".safetensors"): os.link(p, d)
    else: shutil.copy2(p, d)
os.link(SIDE, DST / NAME)
for n in wanted: wm[n] = NAME
(DST / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2) + "\n")
(DST / "ABLIT_META.json").write_text(json.dumps({"method": "index-remap-keys-l10-35-wo_b-1214 (plain-python port)",
    "source_stock": str(SRC), "sidecar": str(SIDE), "n_remapped": len(wanted), "layers": "10-35",
    "note": "weight_map points L10-35 attn.wo_b at the sidecar. All shards + sidecar hardlinked."}, indent=2) + "\n")
print("DONE", DST, "remapped", len(wanted))
