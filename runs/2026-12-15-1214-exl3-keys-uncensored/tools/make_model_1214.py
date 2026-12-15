#!/usr/bin/env python3
"""make_model_1214.py: ready the DeepSeek-V4.1-Flash-1214 EXL3 4.0bpw pack (ExLlamaV3 1.6.3, PR 449 head) for the
TensorFold engine of tf1214p (bertholomus 5940208 + patches), the way the recipe v0.3.5's tools/serving_1017.py
(bertholomus) readied his 1017 4.0bpw pack. Standard library only, no GPU. The pack folder is not changed: the served folder OUT
holds hardlinks of the pack's files (same filesystem) plus three files of its own:

- serving-1214.safetensors (sorts after model-*.safetensors; the engine maps every *.safetensors in name order and a
  later file's tensor wins):
  * mtp.2.markov_head.embed.weight (BF16) / .head.weight (F16): byte copies of markov_w1 / markov_w2 (as serving_1017)
  * layers.1/14 engram.q_weight / k_weight widened BF16 -> F32 (exact, as serving_1017)
  * layers.1/14 engram.wkv and layers.2/8/14/20 attn.indexer.wk as EXL3 parts (trellis/suh/svh/mul1): the pack stores
    these six as F16 (PR 449 does not quantize them), the engine's EXL3 plan reads them as EXL3. Encoded by
    quant6.py from the original 1214 tensors at bertholomus 1017's bits (engram.wkv K=6, indexer.wk K=8).
  * the 266 vision / aligner / image_* tensors of the ORIGINAL 1214 checkpoint, byte copies (BF16): the engine's
    vision tower reads the checkpoint's own bf16 tower (bertholomus's pack kept those bytes; this pack quantized
    parts of it and changed patch_embed to F16).
- model.safetensors.index.json: the pack's, with every vision/aligner/image_* entry and every serving tensor pointing
  at serving-1214.safetensors (the vision loader opens only the files the index names for those keys).
- chat_template.jinja: the live lane's template (/var/tmp/tf1214n/model/chat_template.jinja, recipe v0.3.5's).
"""
import json, os, re, shutil, struct, sys, hashlib, array

PACK = "/var/tmp/models/DeepSeek-V4.1-Flash-1214-EXL3-4.0bpw"
ORIG = "/var/tmp/models/DeepSeek-V4.1-Flash-1214"
EXL6 = "/var/tmp/exl1214/prep/exl3_6.safetensors"
TPL = "/var/tmp/tf1214n/model/chat_template.jinja"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/var/tmp/models/exl1214-model"
SERV = "serving-1214.safetensors"
SIZE = {"BF16": 2, "F16": 2, "F32": 4, "I16": 2, "I32": 4, "U8": 1, "I64": 8}


def header(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return 8 + n, h


def read(p, base, v):
    a, b = v["data_offsets"]
    with open(p, "rb") as f:
        f.seek(base + a)
        d = f.read(b - a)
    assert len(d) == b - a, p
    return d


def widen_bf16(data):
    h = array.array("H"); h.frombytes(data)
    return array.array("I", (x << 16 for x in h)).tobytes()


tensors = []  # (name, dtype, shape, bytes)
pidx = json.load(open(PACK + "/model.safetensors.index.json"))
pwm = pidx["weight_map"]
heads = {}


def ptensor(name):
    p = os.path.join(PACK, pwm[name])
    if p not in heads:
        heads[p] = header(p)
    base, h = heads[p]
    return h[name], read(p, base, h[name])


# 1) markov head + engram q/k (as serving_1017.py)
for name in sorted(pwm):
    m = re.match(r"^(mtp\.\d+)\.markov_head\.markov_w([12])\.weight$", name)
    if m:
        v, d = ptensor(name)
        need = "BF16" if m.group(2) == "1" else "F16"
        assert v["dtype"] == need, (name, v["dtype"])
        tensors.append((f"{m.group(1)}.markov_head.{'embed' if m.group(2) == '1' else 'head'}.weight", v["dtype"], v["shape"], d))
    elif re.match(r"^layers\.\d+\.engram\.[qk]_weight$", name):
        v, d = ptensor(name)
        assert v["dtype"] == "BF16", (name, v["dtype"])
        tensors.append((name, "F32", v["shape"], widen_bf16(d)))
assert len(tensors) == 6, [t[0] for t in tensors]

# 2) the six EXL3-encoded modules
base, h = header(EXL6)
for name in sorted(h):
    tensors.append((name, h[name]["dtype"], h[name]["shape"], read(EXL6, base, h[name])))
assert sum(1 for t in tensors if t[0].endswith(".trellis")) == 6

# 3) the original checkpoint's vision tower, byte copies
oidx = json.load(open(ORIG + "/model.safetensors.index.json"))["weight_map"]
vis = sorted(k for k in oidx if k.startswith(("vision.", "aligner.", "image_")))
assert len(vis) == 266, len(vis)
oheads = {}
for name in vis:
    p = os.path.join(ORIG, oidx[name])
    if p not in oheads:
        oheads[p] = header(p)
    b, hh = oheads[p]
    v = hh[name]
    tensors.append((name, v["dtype"], v["shape"], read(p, b, v)))

# check every tensor's byte size, then lay out: 8-byte multiples first (largest first), the rest after
for n, dt, sh, d in tensors:
    e = SIZE[dt]
    cnt = 1
    for x in sh:
        cnt *= x
    assert cnt * e == len(d), (n, dt, sh, len(d))
names = [t[0] for t in tensors]
assert len(names) == len(set(names))
tensors.sort(key=lambda t: (len(t[3]) % 8 != 0, -len(t[3]), t[0]))
hdr, off = {}, 0
for n, dt, sh, d in tensors:
    assert off % SIZE[dt] == 0, (n, off)
    hdr[n] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(d)]}
    off += len(d)
hdr["__metadata__"] = {"format": "pt", "made_by": "exl1214 make_model_1214.py"}
hb = json.dumps(hdr, separators=(",", ":")).encode()
hb += b" " * (-len(hb) % 8)

os.makedirs(OUT, exist_ok=True)
sp = os.path.join(OUT, SERV)
sha = hashlib.sha256()
with open(sp + ".partial", "wb") as f:
    for part in [struct.pack("<Q", len(hb)), hb] + [t[3] for t in tensors]:
        f.write(part); sha.update(part)
os.replace(sp + ".partial", sp)

# hardlinks of the pack's files (all but the index and the template)
skip = {"model.safetensors.index.json", "chat_template.jinja"}
nlink = 0
for fn in sorted(os.listdir(PACK)):
    if fn in skip or fn.startswith("."):
        continue
    dst = os.path.join(OUT, fn)
    if not os.path.exists(dst):
        os.link(os.path.join(PACK, fn), dst)
    nlink += 1

# index
wm = {k: v for k, v in pwm.items() if not k.startswith(("vision.", "aligner.", "image_"))}
for n in names:
    wm[n] = SERV
idx = {"metadata": dict(pidx.get("metadata", {})), "weight_map": dict(sorted(wm.items()))}
idx["metadata"]["exl1214_note"] = "pack index + serving-1214.safetensors (make_model_1214.py)"
with open(os.path.join(OUT, "model.safetensors.index.json"), "w") as f:
    json.dump(idx, f, indent=2)
shutil.copyfile(TPL, os.path.join(OUT, "chat_template.jinja"))
print(f"{SERV}: {len(tensors)} tensors, {off} data bytes, sha256 {sha.hexdigest()}")
print(f"hardlinks: {nlink}, index entries: {len(wm)}, template: {hashlib.sha256(open(TPL, 'rb').read()).hexdigest()}")
