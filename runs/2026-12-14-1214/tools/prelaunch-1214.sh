#!/bin/bash
# prelaunch-1214.sh (root on Reddie) = prelaunch-1017.sh for the DeepSeek-V4.1-Flash-1214 lane (model, per-rank script and
#   Engram path switched to 1214) plus four extra FAIL checks, nothing else changed:
#   * the TensorFold lane (container tp4-lane) still running on any node (it holds :8000 and the GPU memory);
#   * the 1214 dir not fully mirrored (all 48 shards, no .part left): shard 48 lands early in the 1214 mirror order;
#   * the burn-test image vllm-dsv41:overlay5 missing on a node (the 1017 gate reported that as a latched GPU);
#   * Asusi missing ~/boot_dsv41_1214.sh (the go script's fan-out).
# prelaunch-1017.sh (root on Reddie) = prelaunch-quick.sh for the DeepSeek-V4.1-Flash-1017 lane.
#   BOOT=<N> (go script /root/final/boot$N-go.sh -> Asusi /tmp), PATCH_SET (default dsv41-boot10), IMG (default overlay5).
# Fails (launch.sh then does NOT launch) when: a GLM rank (glm53kd/glm53k/glm53rs) is still running on any node,
#   a worker is unreachable / lacks the 1214 NFS model, a worker lacks the node-local 1214 Engram copy
#   (ALLOW_NFS_ENGRAM=1 to launch anyway), dsv41-tp4-1214.sh or the patch set's engram.py differs from Reddie's,
#   the image is missing on a node, or a GPU burns under 50 TFLOPS.
J="sudo -u tonyspark2 ssh -i /home/tonyspark2/.ssh/id_ed25519_shared -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15"
N=${BOOT:?BOOT=<boot label>}
GO=/root/final/boot$N-go.sh
# patch set + image default to the LAST PATCH_NAME= / IMAGE= the go script sets (go scripts stack overrides)
PS=${PATCH_SET:-$(grep -oE "PATCH_NAME=[^ ]+" $GO 2>/dev/null | tail -1 | cut -d= -f2)}; PS=${PS:-dsv41-boot10}
IMG=${IMG:-$(grep -oE "IMAGE=[^ ]+" $GO 2>/dev/null | tail -1 | cut -d= -f2)}; IMG=${IMG:-vllm-dsv41:overlay5}
M=DeepSeek-V4.1-Flash-1214
WORKERS="SPARK4:tonyspark4@192.168.192.4 ASUSI:tonyspark3@192.168.192.3 BLUEY:tonyspark1@192.168.192.1"
A=tonyspark3@192.168.192.3
fail=0
EXP_TP4=$(md5sum < /home/tonyspark2/dsv41-tp4-1214.sh | cut -c1-8)
EXP_ENG=$(md5sum < /home/tonyspark2/patches/$PS/engram.py | cut -c1-8)
echo "=== prelaunch-1214 $(date -u +%T): boot $N, patch set $PS, image $IMG, expect dsv41-tp4-1214.sh $EXP_TP4, $PS/engram.py $EXP_ENG"
g=$(docker ps --format '{{.Names}}' | grep -E '^glm53' | tr '\n' ' ')
[ -z "$g" ] || { echo "  FAIL REDDIE: GLM still running: $g"; fail=1; }
docker image inspect $IMG >/dev/null 2>&1 || { echo "  FAIL REDDIE: image $IMG missing"; fail=1; }
test -f /var/tmp/models/$M/model-00048-of-00048.safetensors || { echo "  FAIL REDDIE: model $M incomplete"; fail=1; }
ns=$(ls /var/tmp/models/$M/model-000[0-4][0-9]-of-00048.safetensors 2>/dev/null | wc -l); np=$(ls -a /var/tmp/models/$M | grep -c '\.part$')
[ "$ns" = 48 ] && [ "$np" = 0 ] || { echo "  FAIL REDDIE: model $M incomplete ($ns/48 shards, $np .part files)"; fail=1; }
docker ps --format '{{.Names}}' | grep -qx tp4-lane && { echo "  FAIL REDDIE: TensorFold tp4-lane still running (stop it first)"; fail=1; }
docker image inspect vllm-dsv41:overlay5 >/dev/null 2>&1 || { echo "  FAIL REDDIE: burn image vllm-dsv41:overlay5 missing"; fail=1; }
for p in $WORKERS; do
  n=${p%%:*}; h=${p#*:}
  out=$($J -n $h "
    timeout 10 test -f /mnt/reddie-models/$M/config.json || { sudo -n umount -l /mnt/reddie-models 2>/dev/null; sudo -n mount -t nfs -o ro,vers=3 192.168.192.2:/var/tmp/models /mnt/reddie-models && echo remounted; }
    timeout 10 test -f /mnt/reddie-models/$M/model-00048-of-00048.safetensors && echo mount=ok || echo mount=FAIL
    grep -q '\"source\": \"/mnt/reddie-models/$M\"' /var/tmp/engram-local/$M/engram-local.json 2>/dev/null && echo engram_local=ok || echo engram_local=MISSING
    echo tp4=\$(md5sum < ~/dsv41-tp4-1214.sh | cut -c1-8) eng=\$(md5sum < ~/patches/$PS/engram.py 2>/dev/null | cut -c1-8)
    docker image inspect $IMG >/dev/null 2>&1 && echo image=ok || echo image=MISSING
    docker image inspect vllm-dsv41:overlay5 >/dev/null 2>&1 && echo burnimg=ok || echo burnimg=MISSING
    docker ps --format '{{.Names}}' | grep -qx tp4-lane && echo tf=RUNNING || echo tf=none
    test -f ~/boot_dsv41_1214.sh && echo fanout=ok || echo fanout=none
    echo glm=\$(docker ps --format '{{.Names}}' | grep -E '^glm53' | tr '\n' ,)
    echo up_since=\$(uptime -s | tr ' ' T)" 2>&1 | tr '\n' ' ')
  echo "$n: ${out:-UNREACHABLE}"
  case "$out" in *mount=ok*) ;; *) echo "  FAIL $n: unreachable or model mount missing"; fail=1;; esac
  case "$out" in *engram_local=ok*) ;; *)
    if [ "${ALLOW_NFS_ENGRAM:-0}" = 1 ]; then echo "  WARN $n: no node-local 1214 Engram copy, this rank reads NFS";
    else echo "  FAIL $n: no node-local 1214 Engram copy (Asusi ~/engram_chain_1214.sh, or ALLOW_NFS_ENGRAM=1)"; fail=1; fi;; esac
  echo "$out" | grep -q "tp4=$EXP_TP4 eng=$EXP_ENG" || { echo "  FAIL $n: staged files differ from Reddie"; fail=1; }
  case "$out" in *image=ok*) ;; *) echo "  FAIL $n: image $IMG missing"; fail=1;; esac
  case "$out" in *burnimg=ok*) ;; *) echo "  FAIL $n: burn image vllm-dsv41:overlay5 missing"; fail=1;; esac
  case "$out" in *tf=none*) ;; *) echo "  FAIL $n: TensorFold tp4-lane still running (or unreachable)"; fail=1;; esac
  [ "$n" = ASUSI ] && case "$out" in *fanout=ok*) ;; *) echo "  FAIL ASUSI: ~/boot_dsv41_1214.sh missing"; fail=1;; esac
  case "$out" in *"glm= "*|*"glm=") ;; *glm=glm53*) echo "  FAIL $n: GLM still running"; fail=1;; esac
done
if [ -f /root/final/boot$N-go.sh ]; then
  $J $A "cat > /tmp/boot$N-go.sh" < /root/final/boot$N-go.sh
  echo "asusi /tmp/boot$N-go.sh $($J -n $A "md5sum < /tmp/boot$N-go.sh | cut -c1-8") (from /root/final)"
else
  echo "  FAIL: /root/final/boot$N-go.sh missing"; fail=1
fi
gib() { awk '/^MemAvailable:/{print int($2/1048576)}'; }
for i in $(seq 1 24); do
  ok=1; [ "$(gib < /proc/meminfo)" -ge 90 ] || ok=0
  for p in $WORKERS; do w=$($J -n ${p#*:} 'cat /proc/meminfo' | gib); [ "${w:-0}" -ge 90 ] || ok=0; done
  [ $ok = 1 ] && break; sleep 5
done
cat > /tmp/burn-quick.sh <<'B'
( docker run --rm --gpus all --network none --entrypoint python3 vllm-dsv41:overlay5 -c "
import torch, time
a = torch.randn(4096, 4096, dtype=torch.float16, device='cuda'); b = torch.randn(4096, 4096, dtype=torch.float16, device='cuda')
for _ in range(10): c = a @ b
torch.cuda.synchronize(); t0 = time.time(); n = 0
while time.time() - t0 < 10:
    c = a @ b; n += 1
torch.cuda.synchronize(); print(f'TFLOPS {2*4096**3*n/(time.time()-t0)/1e12:.1f}')
" 2>&1 | grep TFLOPS ) &
sleep 8; s=$(nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv,noheader | tr '\n' ' '); wait
echo "under load: $s"
B
echo "--- 10 s fp16 burn (healthy about 75-90 TFLOPS, 2.2-2.4 GHz, 80 W+; latched about 700-950 MHz)"
( echo "REDDIE $(bash /tmp/burn-quick.sh 2>&1 | tr '\n' ' ')" > /tmp/burn-REDDIE.txt ) &
for p in $WORKERS; do ( echo "${p%%:*} $($J ${p#*:} 'bash -s' < /tmp/burn-quick.sh 2>&1 | tr '\n' ' ')" > /tmp/burn-${p%%:*}.txt ) & done
wait
for n in REDDIE SPARK4 ASUSI BLUEY; do
  l=$(cat /tmp/burn-$n.txt); echo "$l"
  t=$(echo "$l" | grep -oE 'TFLOPS [0-9.]+' | awk '{print int($2)}')
  [ "${t:-0}" -ge 50 ] || { echo "  FAIL $n: GPU burn ${t:-none} TFLOPS (latched or no GPU): power-cycle with the adapter unplugged 30-60 s"; fail=1; }
done
echo "=== prelaunch-1214 done $(date -u +%T): $([ $fail = 0 ] && echo PASS || echo FAIL)"
exit $fail
