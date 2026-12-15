#!/usr/bin/env python3
"""keys1214_tf_patch.py: put the Keys 1214 attn.wo_b overlay (layers 10-35) into a COPY of a TensorFold DeepSeek-V4.1
native rank-cache file (TF_DS_RANK_CACHE, magic TFDSRK01), for the 4-node 2D split. Python 3 standard library only.

The rank file (TensorFold zig/src/families/dsv41/rank_cache.zig) is: every tensor's bytes back to back, a JSON index
([key, dtype, shape, offset, bytes] rows), the index's offset (u64 LE) and the magic "TFDSRK01". Its name is
rank{G}of4-<first 20 hex of sha256(index JSON)>.bin. Native FP8 linears are stored as two entries
  "<prefix>|(c0, c1)|(r0, r1)|w8"  uint8 [c1-c0, r1-r0]          = weight[c0:c1, r0:r1] row-major (no tiling)
  "<prefix>|(c0, c1)|(r0, r1)|s8"  uint8 [(c1-c0)/32, (r1-r0)/32] = UE8M0 scale[c0/32:c1/32, r0/32:r1/32]
(checkpoint.zig readFrom). On 4 nodes, node G is TP2 rank G % 2 in column pair G // 2: wo_b [5120, 8192] keeps output
columns (0, 2560) on pair 0 or (2560, 5120) on pair 1, and input rows (0, 4096) on TP2 rank 0 or (4096, 8192) on rank 1.

Only the bytes of the 52 wo_b entries of layers 10-35 change; the index (and so the file name) stays the same, so the
engine loads the copy exactly as it loads the stock file. The stock file is only ever opened read-only.

  prove  --stock-rank F --model DIR --rank G     stock HF wo_b (all layers, MTP too) sliced here == the stock rank file
  build  --stock-rank F --sidecar S --out-dir D --rank G   write D/<same name> (dot-partial, fsync, rename) + manifest
  verify --stock-rank F --patched P --sidecar S --rank G   patched == sidecar slices on the 52 entries, == stock elsewhere
"""
import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time

MAGIC = b"TFDSRK01"
LAYERS = range(10, 36)
HIDDEN, KIN = 5120, 8192          # wo_b [N = hidden, K = o_groups * o_lora]
BLK = 32                          # FP8 scale block
CHUNK = 256 << 20
KEY_RE = re.compile(r"^(?P<prefix>(?:layers|mtp)\.(?P<layer>\d+)\.attn\.wo_b)\|\((?P<c0>\d+), (?P<c1>\d+)\)\|\((?P<r0>\d+), (?P<r1>\d+)\)\|(?P<part>w8|s8)$")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def drop(fd, off, n):
    try:
        os.posix_fadvise(fd, off, n, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


def pread_all(fd, n, off, buf=None):
    """n bytes at off into a bytearray (buf, reused when it is n long), no extra copies."""
    if buf is None or len(buf) != n:
        buf = bytearray(n)
    mv, got = memoryview(buf), 0
    while got < n:
        r = os.preadv(fd, [mv[got:]], off + got)
        if r <= 0:
            raise SystemExit(f"short read at {off + got}")
        got += r
    return buf


# ---- the rank file --------------------------------------------------------------------------------------------------
def rank_index(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        tail = pread_all(fd, 16, size - 16)
        if tail[8:] != MAGIC:
            raise SystemExit(f"{path}: no {MAGIC!r} footer")
        at = struct.unpack("<Q", tail[:8])[0]
        if at > size - 16 or size - 16 - at > (1 << 30):
            raise SystemExit(f"{path}: bad index offset {at}")
        body = pread_all(fd, size - 16 - at, at)
    finally:
        os.close(fd)
    rows = json.loads(body)
    pos = 0
    for k, dt, shape, off, nb in rows:
        if off != pos:
            raise SystemExit(f"{path}: {k} at {off}, expected {pos}")
        pos = off + nb
    if pos != at:
        raise SystemExit(f"{path}: entries end at {pos}, index at {at}")
    name_hash = hashlib.sha256(body).hexdigest()[:20]
    return {"size": size, "data_end": at, "rows": rows, "index_sha20": name_hash}


def expected_ranges(g):
    pair, tp = g // 2, g % 2
    cols = (0, 2560) if pair == 0 else (2560, 5120)
    rows = (tp * 4096, (tp + 1) * 4096)
    return cols, rows


def wo_b_entries(ix, g, layers_only=True):
    """{(layer, part): (key, offset, bytes, c0, c1, r0, r1)} of the wo_b entries (layers 10-35 when layers_only)."""
    cols, rows = expected_ranges(g)
    out = {}
    for k, dt, shape, off, nb in ix["rows"]:
        m = KEY_RE.match(k)
        if not m:
            continue
        is_mtp = m.group("prefix").startswith("mtp.")
        layer = int(m.group("layer"))
        if layers_only and (is_mtp or layer not in LAYERS):
            continue
        c0, c1, r0, r1 = (int(m.group(x)) for x in ("c0", "c1", "r0", "r1"))
        part = m.group("part")
        if (c0, c1) != cols or (r0, r1) != rows:
            raise SystemExit(f"{k}: ranges {(c0, c1)} {(r0, r1)}, rank {g} expects {cols} {rows}")
        want_shape = [c1 - c0, r1 - r0] if part == "w8" else [(c1 - c0) // BLK, (r1 - r0) // BLK]
        if dt != "uint8" or shape != want_shape or nb != want_shape[0] * want_shape[1]:
            raise SystemExit(f"{k}: {dt} {shape} {nb} bytes, expected uint8 {want_shape}")
        out[(m.group("prefix"), part)] = (k, off, nb, c0, c1, r0, r1)
    return out


# ---- safetensors (header + raw bytes, no torch) ---------------------------------------------------------------------
class ST:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if n > (1 << 28):
                raise SystemExit(f"{path}: header {n} bytes")
            h = json.loads(f.read(n))
        h.pop("__metadata__", None)
        self.h, self.base = h, 8 + n

    def get(self, name, dtype, shape):
        t = self.h.get(name)
        if t is None:
            raise SystemExit(f"{self.path}: no {name}")
        if t["dtype"] != dtype or t["shape"] != list(shape):
            raise SystemExit(f"{name}: {t['dtype']} {t['shape']}, expected {dtype} {list(shape)}")
        a, b = t["data_offsets"]
        fd = os.open(self.path, os.O_RDONLY)
        try:
            data = pread_all(fd, b - a, self.base + a)
            drop(fd, self.base + a, b - a)
        finally:
            os.close(fd)
        return data


class Model:
    def __init__(self, d):
        self.d = d
        self.map = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.files = {}

    def get(self, name, dtype, shape):
        fn = self.map[name]
        if fn not in self.files:
            self.files[fn] = ST(os.path.join(self.d, fn))
        return self.files[fn].get(name, dtype, shape)


def slice2d(buf, ncols, c0, c1, r0, r1):
    """rows c0..c1 (dim 0) and columns r0..r1 (dim 1) of a row-major uint8 [*, ncols] matrix (checkpoint.zig readFrom)."""
    mv = memoryview(buf)
    return b"".join(mv[i * ncols + r0: i * ncols + r1] for i in range(c0, c1))


def part_bytes(src, part, c0, c1, r0, r1):
    """src(name, dtype, shape) -> the entry's bytes, sliced as the engine's writer slices them."""
    def f(prefix):
        if part == "w8":
            return slice2d(src(prefix + ".weight", "F8_E4M3", (HIDDEN, KIN)), KIN, c0, c1, r0, r1)
        return slice2d(src(prefix + ".scale", "F8_E8M0", (HIDDEN // BLK, KIN // BLK)), KIN // BLK,
                       c0 // BLK, c1 // BLK, r0 // BLK, r1 // BLK)
    return f


# ---- commands -------------------------------------------------------------------------------------------------------
def cmd_prove(a):
    ix = rank_index(a.stock_rank)
    ents = wo_b_entries(ix, a.rank, layers_only=False)
    model = Model(a.model)
    fd = os.open(a.stock_rank, os.O_RDONLY)
    ok = bad = 0
    try:
        for (prefix, part), (k, off, nb, c0, c1, r0, r1) in sorted(ents.items()):
            want = part_bytes(model.get, part, c0, c1, r0, r1)(prefix)
            have = pread_all(fd, nb, off)
            drop(fd, off, nb)
            if want == have:
                ok += 1
            else:
                bad += 1
                log("MISMATCH", k)
    finally:
        os.close(fd)
    res = {"rank": a.rank, "file": os.path.basename(a.stock_rank), "index_sha20_matches_name":
           os.path.basename(a.stock_rank) == f"rank{a.rank}of4-{ix['index_sha20']}.bin",
           "wo_b_entries_checked": ok + bad, "equal_to_stock_hf": ok, "mismatch": bad}
    print(json.dumps(res), flush=True)
    return 0 if bad == 0 and res["index_sha20_matches_name"] else 1


def sidecar_patches(a, ents):
    sc = ST(a.sidecar)
    if len(sc.h) != 52:
        raise SystemExit(f"sidecar has {len(sc.h)} tensors, expected 52")
    patches = []
    for (prefix, part), (k, off, nb, c0, c1, r0, r1) in sorted(ents.items(), key=lambda x: x[1][1]):
        data = part_bytes(sc.get, part, c0, c1, r0, r1)(prefix)
        if len(data) != nb:
            raise SystemExit(f"{k}: sidecar slice {len(data)} bytes, entry {nb}")
        patches.append((off, data, k))
    if len(patches) != 52:
        raise SystemExit(f"{len(patches)} wo_b entries for layers 10-35 in the rank file, expected 52")
    return patches


def cmd_build(a):
    ix = rank_index(a.stock_rank)
    name = os.path.basename(a.stock_rank)
    if name != f"rank{a.rank}of4-{ix['index_sha20']}.bin":
        raise SystemExit(f"{name}: not rank {a.rank}'s file or its name is not its index hash")
    out_dir = os.path.realpath(a.out_dir)
    if out_dir == os.path.realpath(os.path.dirname(a.stock_rank)):
        raise SystemExit("refusing: --out-dir is the stock folder")
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        if f.startswith(f"rank{a.rank}of4-") and f.endswith(".bin"):
            raise SystemExit(f"{out_dir} already holds {f}")
    final = os.path.join(out_dir, name)
    partial = os.path.join(out_dir, f".rank{a.rank}of4.keys1214.partial")
    ents = wo_b_entries(ix, a.rank)
    patches = sidecar_patches(a, ents)
    log(f"rank {a.rank}: {name}, {ix['size']} bytes, 52 entries to patch ({sum(len(p[1]) for p in patches)} bytes)")
    fin = os.open(a.stock_rank, os.O_RDONLY)
    fout = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    h = hashlib.sha256()
    pos, size, pi, synced, t0 = 0, ix["size"], 0, 0, time.time()
    try:
        while pos < size:
            n = min(CHUNK, size - pos)
            buf = pread_all(fin, n, pos)
            drop(fin, pos, n)
            end = pos + n
            for off, data, k in patches:   # splice every patch that overlaps [pos, end)
                if off < end and off + len(data) > pos:
                    s, e = max(off, pos), min(off + len(data), end)
                    buf[s - pos:e - pos] = data[s - off:e - off]
            h.update(buf)
            mv = memoryview(buf)
            w = 0
            while w < n:
                w += os.write(fout, mv[w:])
            pos = end
            if pos - synced >= (2 << 30) or pos == size:
                os.fdatasync(fout)
                drop(fout, synced, pos - synced)
                synced = pos
                el = time.time() - t0
                log(f"rank {a.rank}: {pos >> 30} / {size >> 30} GiB, {pos / el / 1e6:.0f} MB/s")
        os.fsync(fout)
    except BaseException:
        os.close(fout)
        os.unlink(partial)
        raise
    finally:
        os.close(fin)
    os.close(fout)
    os.rename(partial, final)
    dfd = os.open(out_dir, os.O_RDONLY)
    os.fsync(dfd)
    os.close(dfd)
    man = {"file": name, "rank": a.rank, "bytes": size, "sha256": h.hexdigest(), "stock": a.stock_rank,
           "sidecar": os.path.basename(a.sidecar), "patched_entries": [[k, off, len(d)] for off, d, k in patches],
           "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(out_dir, f".rank{a.rank}of4.keys1214.manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    print(json.dumps({k: v for k, v in man.items() if k != "patched_entries"}), flush=True)
    return 0


def cmd_verify(a):
    ix = rank_index(a.stock_rank)
    px = rank_index(a.patched)
    if os.path.basename(a.patched) != os.path.basename(a.stock_rank):
        raise SystemExit("patched file name differs from stock")
    if ix["size"] != px["size"] or ix["rows"] != px["rows"] or ix["index_sha20"] != px["index_sha20"]:
        raise SystemExit("index / size differ from stock")
    ents = wo_b_entries(ix, a.rank)
    patches = sidecar_patches(a, ents)
    fs, fp = os.open(a.stock_rank, os.O_RDONLY), os.open(a.patched, os.O_RDONLY)
    h = hashlib.sha256() if a.sha else None
    res = {"rank": a.rank, "file": os.path.basename(a.patched), "size_equal": True, "index_equal": True,
           "patched_entries_equal_sidecar": 0, "patched_entries_mismatch": 0, "patched_bytes": 0,
           "bytes_differing_from_stock_in_patched_entries": 0, "scale_entries_changed_vs_stock": 0,
           "unchanged_bytes_compared": 0, "unchanged_bytes_mismatch": 0}
    spans, pos = [], 0
    for off, data, k in patches:
        spans.append(("same", pos, off - pos))
        spans.append(("patch", off, (data, k)))
        pos = off + len(data)
    spans.append(("same", pos, ix["size"] - pos))
    t0, next_log, bs, bq = time.time(), 16 << 30, None, None
    try:
        for kind, off, x in spans:
            if kind == "patch":
                data, k = x
                have = pread_all(fp, len(data), off)
                stock = pread_all(fs, len(data), off)
                if h:
                    h.update(have)
                res["patched_bytes"] += len(data)
                if have == data:
                    res["patched_entries_equal_sidecar"] += 1
                else:
                    res["patched_entries_mismatch"] += 1
                    log("MISMATCH vs sidecar", k)
                if k.endswith("|s8"):   # exact count; weights: every 64th byte sampled, scaled up
                    ndiff = sum(1 for x_, y_ in zip(data, stock) if x_ != y_)
                    res["scale_entries_changed_vs_stock"] += 1 if ndiff else 0
                else:
                    ndiff = 64 * sum(1 for x_, y_ in zip(data[::64], stock[::64]) if x_ != y_)
                res["bytes_differing_from_stock_in_patched_entries"] += ndiff
                continue
            p, end = off, off + x
            while p < end:
                n = min(CHUNK, end - p)
                bs, bq = pread_all(fs, n, p, bs), pread_all(fp, n, p, bq)
                drop(fs, p, n)
                drop(fp, p, n)
                if h:
                    h.update(bq)
                res["unchanged_bytes_compared"] += n
                if bs != bq:
                    nb = sum(1 for x_, y_ in zip(bs, bq) if x_ != y_)
                    res["unchanged_bytes_mismatch"] += nb
                    log(f"UNCHANGED SPAN DIFFERS at {p}: {nb} bytes")
                p += n
                if p >= next_log:
                    log(f"rank {a.rank}: verified {p >> 30} GiB, {p / (time.time() - t0) / 1e6:.0f} MB/s")
                    next_log += 16 << 30
    finally:
        os.close(fs)
        os.close(fp)
    res["bytes_differing_from_stock_in_patched_entries"] = "approx " + str(res["bytes_differing_from_stock_in_patched_entries"])
    if h:
        res["sha256"] = h.hexdigest()
    res["seconds"] = round(time.time() - t0, 1)
    res["PASS"] = (res["patched_entries_equal_sidecar"] == 52 and res["patched_entries_mismatch"] == 0
                   and res["unchanged_bytes_mismatch"] == 0
                   and res["unchanged_bytes_compared"] + res["patched_bytes"] == ix["size"])
    print(json.dumps(res), flush=True)
    return 0 if res["PASS"] else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prove")
    p.add_argument("--stock-rank", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--rank", type=int, required=True, choices=range(4))
    p = sp.add_parser("build")
    p.add_argument("--stock-rank", required=True)
    p.add_argument("--sidecar", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--rank", type=int, required=True, choices=range(4))
    p = sp.add_parser("verify")
    p.add_argument("--stock-rank", required=True)
    p.add_argument("--patched", required=True)
    p.add_argument("--sidecar", required=True)
    p.add_argument("--rank", type=int, required=True, choices=range(4))
    p.add_argument("--sha", action="store_true", help="also sha256 the patched file while reading it")
    a = ap.parse_args()
    return {"prove": cmd_prove, "build": cmd_build, "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
