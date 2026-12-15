#!/usr/bin/env python3
"""copy_floor.py SRC_FILE DST_DIR [--mbps=400] [--floor-gib=40]
Copies one file to DST_DIR/<name> (via <name>.part, renamed at the end), rate-limited, page cache dropped behind
(posix_fadvise DONTNEED on both sides), refusing to start or continue if DST's filesystem would end under the floor.
A finished copy (same size) is skipped. Never deletes anything but its own .part on a refused start."""
import os, sys, time
args = [a for a in sys.argv[1:] if not a.startswith("--")]
opt = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
mbps = float(opt.get("mbps", "400")); floor = float(opt.get("floor-gib", "40")) * 2**30
src, dst_dir = args[0], args[1]
name = os.path.basename(src); dst = os.path.join(dst_dir, name); part = dst + ".part"
size = os.stat(src).st_size
if os.path.exists(dst) and os.stat(dst).st_size == size:
    print(f"{name}: already there ({size} B)", flush=True); sys.exit(0)
os.makedirs(dst_dir, exist_ok=True)
have = os.stat(part).st_size if os.path.exists(part) else 0
def free():
    s = os.statvfs(dst_dir); return s.f_bavail * s.f_frsize
if free() - (size - have) < floor:
    print(f"{name}: REFUSED, {free()/2**30:.1f} GiB free, needs {(size-have)/2**30:.1f} + {floor/2**30:.0f} floor", flush=True); sys.exit(3)
print(f"{name}: copying {size/2**30:.1f} GiB at <= {mbps:.0f} MB/s, free before {free()/2**30:.1f} GiB", flush=True)
sfd = os.open(src, os.O_RDONLY); dfd = os.open(part, os.O_WRONLY | os.O_CREAT, 0o644)
os.ftruncate(dfd, have) if have else None
buf = 64 << 20; off = have; t0 = time.time(); done = 0; last = 0
while off < size:
    n = min(buf, size - off)
    data = os.pread(sfd, n, off)
    if not data: raise SystemExit(f"{name}: short read at {off}")
    os.pwrite(dfd, data, off)
    os.posix_fadvise(sfd, off, len(data), os.POSIX_FADV_DONTNEED)
    off += len(data); done += len(data)
    if done - last >= (1 << 30):
        os.fdatasync(dfd); os.posix_fadvise(dfd, 0, 0, os.POSIX_FADV_DONTNEED); last = done
        if free() - (size - off) < floor:
            print(f"{name}: STOPPED at {off} B, free {free()/2**30:.1f} GiB would end under the floor", flush=True); sys.exit(4)
        print(f"{name}: {off/2**30:.0f}/{size/2**30:.0f} GiB {done/1e6/(time.time()-t0):.0f} MB/s", flush=True)
    lag = done / (mbps * 1e6) - (time.time() - t0)
    if lag > 0: time.sleep(lag)
os.fdatasync(dfd); os.posix_fadvise(dfd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(dfd); os.close(sfd)
if os.stat(part).st_size != size: raise SystemExit(f"{name}: size mismatch")
os.rename(part, dst)
print(f"{name}: done in {time.time()-t0:.0f} s, free after {free()/2**30:.1f} GiB", flush=True)
