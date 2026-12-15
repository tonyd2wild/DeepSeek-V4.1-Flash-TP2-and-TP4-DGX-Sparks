#!/bin/bash
# serve.sh (tf1214m: tf1214n's copy of recipe v0.1.1 scripts/serve.sh; tf1214m changes: config path, rank 0 also gets
# RANK0_ENV (TENSORFOLD_GRAMMAR_LIB), preflight checks the engine build is the same on all four nodes (0031/0034 add wire
# frames) and that libtfgrammar is there; start's readiness probe also wants every --alias in /v1/models). tf1214n's notes: changed from v0.1.1: no --rdma-kernels /
# TF_DS_RDMA_KERNELS (the engine's embedded rdma_gather image, as MiaAI-Lab's launch), the followers' --pool comes from
# FOLLOW_FLAGS only, /cache mounted read-only, and `preflight` (every node's inputs, read only). Ranks 3, 2, 1 start
# `tf-dsv41-lanes` following rank 0, then rank 0 starts `tensorfold-native serve`, each in container tp4-lane
# (the same name as the 1017 TF lane, so its serve.sh stop and prelaunch-1214's tp4-lane check see this lane too).
#   serve.sh preflight  every node's files (read only; exit 1 names what is missing)
#   serve.sh print      what start runs on each node, run nothing
#   serve.sh start      stop any tp4-lane, start the four ranks, wait for /v1/models, then a 4-token chat
#   serve.sh check      exit 0 when rank 0 lists the model and answers a 4-token chat
#   serve.sh stop       remove tp4-lane on the four nodes
set -u
here=$(cd "$(dirname "$0")" && pwd)
CFG=${DSV41_CONFIG:?DSV41_CONFIG=/var/tmp/tf1214m/config-run.env}
[ -r "$CFG" ] || { echo "no $CFG" >&2; exit 1; }
# shellcheck source=/dev/null
source "$CFG"
if grep -v '^[[:space:]]*#' "$CFG" | grep -q '__POOL__\|<[A-Z0-9_]*>'; then echo "$CFG still holds a placeholder" >&2; exit 1; fi
read -ra N <<< "$NODES"
[ ${#N[@]} = 4 ] || { echo "NODES must name four nodes, rank 0 first" >&2; exit 1; }
U=http://127.0.0.1:$PORT
PRINT=0
SITE="IMAGE=$IMAGE ENGINE_DIR=$ENGINE_DIR KIT_DIR=$KIT_DIR MODEL_DIR=$MODEL_DIR ENGRAM_DIR=$ENGRAM_DIR CACHE_DIR=$CACHE_DIR LOG_DIR=$LOG_DIR"
LINK="NCCL_IB_HCA=$RDMA_HCA TF_RDMA_DEVICES=$RDMA_HCA NCCL_SOCKET_IFNAME=$NET_IF"

on() { if [ "$1" = "${N[0]}" ]; then bash -c "$2" < /dev/null; else ssh -o BatchMode=yes -o ConnectTimeout=10 -n "$1" "$2"; fi; }
rank() {   # rank NODE ENVS CMD: CMD in tp4-lane on NODE with ENVS (VAR=value words without spaces) in its environment
  if [ $PRINT = 1 ]; then echo "$1: env $2 $SITE $LINK node_run.sh tp4-lane '$3'"; return 0; fi
  ssh -o BatchMode=yes "$1" "env $2 $SITE $LINK bash -s -- tp4-lane '$3'" < "$here/node_run.sh" >/dev/null
}
check() {
  local names="$SERVED_NAME $(echo " $SERVER_FLAGS" | grep -o -- ' --alias [^ ]*' | cut -d' ' -f3 | tr '\n' ' ')" n
  for n in $names; do on "${N[0]}" "curl -sf -m 10 $U/v1/models | grep -q -F '\"$n\"'" || { echo "/v1/models does not list $n"; return 1; }; done
  echo "/v1/models lists: $names"
  on "${N[0]}" "curl -sf -m 10 $U/v1/models | grep -q $SERVED_NAME && curl -sf -m 120 -H 'Content-Type: application/json' $U/v1/chat/completions -d '{\"model\":\"$SERVED_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"Say OK.\"}],\"max_tokens\":4,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}' | grep -q choices"
}
stop() {
  local h
  for h in "${N[@]}"; do on "$h" "docker rm -f tp4-lane >/dev/null 2>&1; true"; done
}
preflight() {   # read only: each node's model folder, Engram tables, weight file + token map, kit, engine
  local g rc=0 out e e0=
  for g in 0 1 2 3; do
    out=$(on "${N[$g]}" "
      s47=\$(stat -L -c %s $ENGRAM_DIR/model-00047-of-00048.safetensors 2>/dev/null); s48=\$(stat -L -c %s $ENGRAM_DIR/model-00048-of-00048.safetensors 2>/dev/null)
      [ \"\$s47 \$s48\" = '101535150936 101537926640' ] && [ -s $ENGRAM_DIR/model.safetensors.index.json ] || echo 'MISSING engram (47/48 sizes: '\$s47' '\$s48')'
      timeout 20 test -s $MODEL_DIR/config.json && timeout 20 test -s $MODEL_DIR/tokenizer.json && timeout 20 test -s $MODEL_DIR/model.safetensors.index.json || echo 'MISSING model dir'
      n=\$(timeout 30 ls $CACHE_DIR/rank-cache/rank${g}of4-*.bin 2>/dev/null | wc -l); [ \"\$n\" = 1 ] || echo 'MISSING rank-cache rank${g} file (found '\$n')'
      timeout 30 ls $CACHE_DIR/rank-cache/.rank${g}of4.partial >/dev/null 2>&1 && echo 'PARTIAL rank${g} file still being written'
      timeout 20 test -s $CACHE_DIR/dsv41_token_map.json || echo 'MISSING token map'
      test -s $KIT_DIR/aot/aot.json && test -d $KIT_DIR/cubins && test -s $KIT_DIR/vision/gate_bias_vl.safetensors || echo 'MISSING kit'
      for b in tf-dsv41-lanes tensorfold-native; do test -x $ENGINE_DIR/\$b || echo \"MISSING engine \$b\"; done
      test -s $ENGINE_DIR/libtfgrammar.so || echo 'MISSING engine libtfgrammar.so'
      (cd $ENGINE_DIR 2>/dev/null && sha256sum -c --quiet SHA256SUMS >/dev/null 2>&1) || echo 'MISMATCH engine SHA256SUMS'
      echo engine=\$(sha256sum $ENGINE_DIR/SHA256SUMS 2>/dev/null | cut -c1-12)
      test -d $LOG_DIR -a -w $LOG_DIR || echo 'MISSING log dir $LOG_DIR'
      docker image inspect $IMAGE >/dev/null 2>&1 || echo 'MISSING image $IMAGE'
      echo free_disk=\$(df -BG --output=avail /var/tmp | tail -1 | tr -d ' ') mem_avail=\$(free -g | awk '/^Mem:/{print \$7}')G")
    echo "rank $g (${N[$g]}): $(echo "$out" | tr '\n' ' ')"
    case "$out" in *MISSING*|*PARTIAL*|*MISMATCH*) rc=1 ;; esac
    e=$(echo "$out" | sed -n 's/^ *engine=//p'); [ -z "$e0" ] && e0=$e; [ -n "$e" ] && [ "$e" = "$e0" ] || { echo "rank $g: engine build '$e' differs from rank 0's '$e0'"; rc=1; }
  done
  [ $rc = 0 ] && echo "preflight: PASS" || echo "preflight: FAIL"
  return $rc
}
start() {
  local g fam envs up=0
  [ $PRINT = 1 ] || stop
  fam="--engram /engram --token-map /cache/dsv41_token_map.json --rdma $RDMA_HCA --graphs 1 --side 1 --prefetch 1 --aio 1 $FOLLOW_FLAGS"
  for g in 3 2 1; do
    rank "${N[$g]}" "$ENGINE_ENV" "/engine/tf-dsv41-lanes /model /cache/rank-cache $g 4 $MASTER_IP $TP_PORT /kit $fam" \
      || { echo "start rank $g failed" >&2; return 1; }
  done
  envs="TF_TP_WORLD=4 TF_TP_MASTER=$MASTER_IP TF_TP_PORT=$TP_PORT TF_DS_RANK_CACHE=/cache/rank-cache TF_DS_KIT=/kit"
  envs="$envs TENSORFOLD_CUDA_KERNELS=/kit/aot TF_DS_ENGRAM=/engram TF_DS_TOKEN_MAP=/cache/dsv41_token_map.json"
  envs="$envs TF_DS_GRAPHS=1 TF_DS_HC_SIDE=1 TF_DS_L2_PREFETCH=1 TF_DS_ENGRAM_AIO=1 $ENGINE_ENV ${RANK0_ENV:-}"
  rank "${N[0]}" "$envs" "/engine/tensorfold-native serve /model --host $HOST --port $PORT --name $SERVED_NAME --context $CONTEXT --parallel $PARALLEL $SERVER_FLAGS --backend cuda" \
    || { echo "start rank 0 failed" >&2; return 1; }
  [ $PRINT = 1 ] && return 0
  for _ in $(seq 1 240); do
    sleep 5
    if on "${N[0]}" "curl -sf -m 5 $U/v1/models | grep -q $SERVED_NAME"; then up=1; break; fi
    on "${N[0]}" "docker ps --format '{{.Names}}' | grep -qx tp4-lane" || break
  done
  [ $up = 1 ] || { echo "rank 0 did not come up: see $LOG_DIR/tp4-lane.log on each node" >&2; return 1; }
  check && echo "up and answering on ${N[0]}:$PORT" || { echo "up, but the chat check failed" >&2; return 1; }
}
case ${1:?preflight|print|start|check|stop} in
  preflight) preflight ;;
  start) start ;;
  stop) stop ;;
  check) check ;;
  print) PRINT=1; start ;;
  *) echo "preflight|print|start|check|stop" >&2; exit 2 ;;
esac
