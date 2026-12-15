#!/bin/bash
# start_exl1214k.sh [POOL]       (on the head node, rank 0) start :8000 = DeepSeek-V4.1-Flash-1214 EXL3 4.0bpw + Keys 1214
#                                wo_b re-quantized to EXL3 (UNCENSORED) on the tf1214p engine, TP4 over the four Sparks
#                                (config.env says what differs from tf1214k)
# start_exl1214k.sh print [POOL] print what each node would run, start nothing
# = start_tf1214k.sh on /var/tmp/exl1214k/config.env (same refusals: any tp4-lane / vLLM / GLM running, anything on
# :8000, a node under MIN_AVAIL GiB available; then preflight on all four, rail-2 addresses, serve.sh start).
# Stop: bash /var/tmp/exl1214k/stop_exl1214k.sh
# Back to tf1214k (native, uncensored): bash /var/tmp/exl1214k/stop_exl1214k.sh && bash /var/tmp/tf1214p/start_tf1214k.sh 16777216
T=/var/tmp/exl1214k
MODE=start; [ "${1:-}" = print ] && { MODE=print; shift; }
P=${1:-32505856}   # default = this lane's measured max pool (2026-12-15, runs/2026-12-15-1214-kv-max); was 16777216
[[ "$P" =~ ^[0-9]+$ ]] && [ "$P" -ge 1048576 ] && [ "$P" -le 33554432 ] || { echo "POOL $P: give 1048576 .. 33554432" >&2; exit 2; }
RUN=$T/config-run.env
sed -e "s/__POOL__/$P/g" $T/config.env > $RUN
export DSV41_CONFIG=$RUN
if [ $MODE = print ]; then bash $T/recipe/scripts/serve.sh print; exit $?; fi
source $RUN; read -ra N <<< "$NODES"
J() { if [ "$1" = "${N[0]}" ]; then bash -c "$2"; else ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$1" "$2"; fi; }
for h in "${N[@]}"; do
  s=$(J $h "echo containers: \$(docker ps --format '{{.Names}}' | tr '\n' ' '); echo \"avail=\$(free -g | awk '/^Mem:/{print \$7}')\"") \
    || { echo "REFUSED: cannot reach $h" >&2; exit 1; }
  echo "$h: $(echo $s)"
  case "$s" in *tp4-lane*) echo "REFUSED: a TensorFold lane (tp4-lane) runs on $h. Stop it first: bash /var/tmp/tf1214p/stop_tf1214k.sh" >&2; exit 1 ;; esac
  case "$s" in *vllm_dsv41*|*glm53*) echo "REFUSED: vLLM/GLM still running on $h" >&2; exit 1 ;; esac
  a=${s##*avail=}; [ "${a:-0}" -ge "${MIN_AVAIL:-95}" ] || { echo "REFUSED: only ${a} GiB available on $h (MIN_AVAIL=${MIN_AVAIL:-95})" >&2; exit 1; }
done
if ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then echo "REFUSED: something listens on :$PORT here: $(ss -ltnp "sport = :$PORT" 2>/dev/null | tail -n +2)" >&2; exit 1; fi
bash $T/recipe/scripts/serve.sh preflight || { echo "REFUSED: preflight failed, nothing started" >&2; exit 1; }
date -u
/var/tmp/tf1017/rail2_all.sh add
for h in "${N[@]}"; do J $h "L=$LOG_DIR/tp4-lane.log; [ -s \$L ] && cp \$L $LOG_DIR/tp4-lane.prev-\$(date -u +%Y%m%d-%H%M).log; true"; done
bash $T/recipe/scripts/serve.sh start
rc=$?
echo "START rc=$rc pool=$P model=1214-EXL3-4.0bpw-keys-uncensored lane=exl1214k engine=$(head -1 $ENGINE_DIR/BUILD_INFO.txt | cut -c1-60)"
for h in "${N[@]}"; do echo "$h: $(J $h "free -g | awk '/^Mem:/{print \"avail \" \$7 \" GiB\"}'")"; done
date -u
exit $rc
