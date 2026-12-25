#!/usr/bin/env python3
"""Compare tensor tables of two ds41-pack-v1 rank files by entry name & SHA-256 digest."""
import struct, sys

HEADER_FMT = "<8sIIIIQQQQ32s24s"
ENTRY_FMT = "<128sIIII4QQQQ32s"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
ENTRY_SIZE = struct.calcsize(ENTRY_FMT)
assert HEADER_SIZE == 112 and ENTRY_SIZE == 232

def read_table(path):
    with open(path, "rb") as f:
        hdr = struct.unpack(HEADER_FMT, f.read(HEADER_SIZE))
        magic, ver, flags, rank, world, n_tensors, table_off, payload_off, total_bytes, tbl_sha, _ = hdr
        assert magic == b"DS41PACK", f"bad magic in {path}: {magic!r}"
        f.seek(table_off)
        out = {}
        for _ in range(n_tensors):
            raw_name, sec, dtype, ndim, shard_pol, d0, d1, d2, d3, data_off, nbytes, orig_bytes, sha = struct.unpack(
                ENTRY_FMT, f.read(ENTRY_SIZE)
            )
            name = raw_name.split(b"\x00", 1)[0].decode("utf-8")
            out[name] = (sec, dtype, ndim, (d0, d1, d2, d3), nbytes, orig_bytes, sha.hex())
    return hdr, out

def main():
    if len(sys.argv) != 3:
        sys.exit("usage: compare_pack_tables.py STOCK_RANK.ds41 NEW_RANK.ds41")
    h1, t1 = read_table(sys.argv[1])
    h2, t2 = read_table(sys.argv[2])
    expected = {f"layers.{l}.attn.wo_b{s}" for l in range(10, 36) for s in (".weight", ".scale")}
    only1 = set(t1) - set(t2)
    only2 = set(t2) - set(t1)
    diff = set()
    for k in set(t1) & set(t2):
        # compare everything except none; entry metadata+sha256
        if t1[k] != t2[k]:
            diff.add(k)
    extra = diff - expected
    missing = expected - diff
    print(f"stock tensors={len(t1)} new tensors={len(t2)} only_stock={len(only1)} only_new={len(only2)} diff={len(diff)}")
    print(f"expected_52_changed={len(expected - missing)}/52 missing={sorted(missing)[:5]} unexpected={sorted(extra)[:10]}")
    if only1 or only2 or extra or missing:
        sys.exit(1)
    print("PASS: EXACTLY the 52 layers.{10..35}.attn.wo_b.{weight,scale} tensors changed.")

if __name__ == "__main__":
    main()
