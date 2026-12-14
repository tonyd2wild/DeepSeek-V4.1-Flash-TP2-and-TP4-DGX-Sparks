#!/bin/bash
# build.sh (inside nvcr.io/nvidia/pytorch:26.07-py3, CPU only, as the host user): engine 5940208 + Mia 0001/0017 + our fixes, GB10 aarch64 sm_121.
set -e
export PATH=/zig:$PATH ZIG_GLOBAL_CACHE_DIR=/work/zigcache HOME=/work/home
mkdir -p $HOME $ZIG_GLOBAL_CACHE_DIR
cd /work/engine
zig version; nvcc --version | tail -2; date -u; git log --oneline | head -6
zig build install native -j6 -Dtarget=aarch64-linux-gnu.2.28 -Doptimize=ReleaseFast -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 2>&1 | tail -80
echo "BUILD rc=${PIPESTATUS[0]}"
date -u
ls -la zig-out/bin zig-out/native/bin 2>&1 | head -40
