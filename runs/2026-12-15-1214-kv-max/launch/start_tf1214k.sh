#!/bin/bash
# start_tf1214k.sh = start_tf1214p.sh reading config-k.env (only CACHE_DIR differs: the Keys 1214 uncensored rank files in /var/tmp/tf1214k/cache).
# Same engine, flags, port 8000, pool, model ids. Stock rollback: bash /var/tmp/tf1214p/stop_tf1214k.sh && bash /var/tmp/tf1214p/start_tf1214p.sh 16777216
# start_tf1214p.sh [POOL]        (on the head node, rank 0) start :8000 = DeepSeek-V4.1-Flash-1214 NATIVE on TensorFold, tf1214p
#                                build (tf1214n's engine + 20 hand-picked MiaAI-Lab patches: prefill yield, prefill TP4,
#                                idle CPU, structured output, DSML fixes, multi-stream decode; see HANDOFF.md, CREDITS.md)
# start_tf1214p.sh print [POOL]  print what each node would run, start nothing
# STAGED 2026-12-14, NOT RUN. POOL = the shared KV positions (default 16,777,216 = 16 streams x 1M, as tf1214n).
# REFUSES while any lane runs: a tp4-lane container (tf1214n, or the 1017 TF lane), vLLM (vllm_dsv41) or GLM (glm53) on any
# node, or anything listening on :8000 on the head node. Stop the running lane first (tf1214n: bash /var/tmp/tf1214n/stop_tf1214n.sh).
# Then: every node >= MIN_AVAIL GiB available, preflight on all four (read only; also checks the same engine build on every
# node), rail-2 addresses (/var/tmp/tf1017/rail2_all.sh add, as tf1214n's start), recipe/scripts/serve.sh start
# (ranks 3,2,1 then 0; waits for /v1/models + a 4-token chat; ~3-6 min, two workers read their weight file over NFS).
# The container is named tp4-lane, like tf1214n's: either lane's stop script stops either lane.
# Stop: bash /var/tmp/tf1214p/stop_tf1214p.sh.  Back to tf1214n: stop, then bash /var/tmp/tf1214n/start_tf1214n.sh 16777216.
T=/var/tmp/tf1214p
MODE=start; [ "${1:-}" = print ] && { MODE=print; shift; }
P=${1:-27262976}   # default = this lane's measured max pool (2026-12-15, runs/2026-12-15-1214-kv-max); was 16777216
[[ "$P" =~ ^[0-9]+$ ]] && [ "$P" -ge 1048576 ] && [ "$P" -le 33554432 ] || { echo "POOL $P: give 1048576 .. 33554432" >&2; exit 2; }   # cap was 25165824; raised 2026-12-15 for the KV-max test, as start_exl1214k.sh
RUN=$T/config-k-run.env
sed -e "s/__POOL__/$P/g" $T/config-k.env > $RUN
export DSV41_CONFIG=$RUN
if [ $MODE = print ]; then bash $T/recipe/scripts/serve.sh print; exit $?; fi
source $RUN; read -ra N <<< "$NODES"
J() { if [ "$1" = "${N[0]}" ]; then bash -c "$2"; else ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$1" "$2"; fi; }
for h in "${N[@]}"; do
  s=$(J $h "echo containers: \$(docker ps --format '{{.Names}}' | tr '\n' ' '); echo \"avail=\$(free -g | awk '/^Mem:/{print \$7}')\"") \
    || { echo "REFUSED: cannot reach $h" >&2; exit 1; }
  echo "$h: $(echo $s)"
  case "$s" in *tp4-lane*) echo "REFUSED: a TensorFold lane (tp4-lane) runs on $h. Stop it first: bash /var/tmp/tf1214n/stop_tf1214n.sh" >&2; exit 1 ;; esac
  case "$s" in *vllm_dsv41*|*glm53*) echo "REFUSED: vLLM/GLM still running on $h. Stop it first: sudo bash /root/stop_lane_1017x.sh" >&2; exit 1 ;; esac
  a=${s##*avail=}; [ "${a:-0}" -ge "${MIN_AVAIL:-100}" ] || { echo "REFUSED: only ${a} GiB available on $h; the lane takes ~100 (MIN_AVAIL=${MIN_AVAIL:-100})" >&2; exit 1; }
done
if ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then echo "REFUSED: something listens on :$PORT here: $(ss -ltnp "sport = :$PORT" 2>/dev/null | tail -n +2)" >&2; exit 1; fi
bash $T/recipe/scripts/serve.sh preflight || { echo "REFUSED: preflight failed, nothing started" >&2; exit 1; }
date -u
/var/tmp/tf1017/rail2_all.sh add
for h in "${N[@]}"; do J $h "L=$LOG_DIR/tp4-lane.log; [ -s \$L ] && cp \$L $LOG_DIR/tp4-lane.prev-\$(date -u +%Y%m%d-%H%M).log; true"; done
bash $T/recipe/scripts/serve.sh start
rc=$?
echo "START rc=$rc pool=$P model=1214-native-keys-uncensored lane=tf1214k engine=$(head -1 $T/engine-bin/BUILD_INFO.txt | cut -c1-60)"
for h in "${N[@]}"; do echo "$h: $(J $h "free -g | awk '/^Mem:/{print \"avail \" \$7 \" GiB\"}'")"; done
date -u
exit $rc
