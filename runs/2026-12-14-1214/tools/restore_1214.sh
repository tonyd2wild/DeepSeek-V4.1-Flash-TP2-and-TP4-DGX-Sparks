#!/bin/bash
# restore_1214.sh [N] (root on Reddie) = restore_1017.sh for the DeepSeek-V4.1-Flash-1214 lane: default N=1214g
#   (/root/final/boot1214g-go.sh = the boot1017g serving recipe on the 1214 weights) and gate /root/prelaunch-1214.sh;
#   launch.sh, v41poll.sh and postcheck1017.sh are reused unchanged (they are model-agnostic).
#   The TensorFold lane must be stopped first (prelaunch-1214 refuses while tp4-lane runs on any node):
#   DSV41_CONFIG=/var/tmp/tf4/config.fleet-8000-v035-ablit-run.env /var/tmp/tf4/recipe/scripts/serve.sh stop
# restore_1017.sh [N] (root on Reddie): bring up the DeepSeek-V4.1-Flash-1017 lane with go script /root/final/boot$N-go.sh
#   (default N=1017a = boot 10 recipe on the 1017 weights). Same flow as restore_boot10.sh:
#   launch.sh N (stop vllm_dsv41 on all four, head first, logs saved) -> prelaunch-1214.sh gate (also refuses while GLM or TF runs)
#   -> worker-first fan-out from Asusi -> poll until "Application startup complete" -> postcheck1017.sh.
#   GLM must be stopped first: cd /srv/glm53-knapcio && ENV_FILE=.env.derisked ./start.sh stop
N=${1:-1214g}
L=/var/tmp/restore-$N-$(date -u +%Y%m%dT%H%M%SZ).log
exec > >(tee -a "$L") 2>&1
echo "=== restore $N $(date -u +%T) (log $L)"
T0=$(date -u +%s)
BOOT=$N PRELAUNCH=/root/prelaunch-1214.sh bash /root/launch.sh $N || { echo "launch.sh failed: not launched (see prelaunch output above)"; exit 1; }
for i in $(seq 1 80); do
  c=$(docker inspect vllm_dsv41 --format '{{.Created}}' 2>/dev/null)
  ct=$([ -n "$c" ] && date -u -d "$c" +%s || echo 0)
  [ "$ct" -gt "$T0" ] || { echo "no $N head container on Reddie: stopping"; exit 2; }
  l=$(bash /root/v41poll.sh 2>&1 | tr '\n' ' ')
  [ $((i % 2)) = 1 ] && echo "$(date -u +%T) $l"
  case "$l" in
    *"Application startup complete"*) echo "SERVING $(date -u +%T) ($(( $(date -u +%s) - T0 )) s after kick)"; break;;
    *HEAD-EXITED*|*WORKER-DOWN*) echo "BOOT FAILED $(date -u +%T): $l"; exit 2;;
  esac
  sleep 30
done
case "$l" in *"Application startup complete"*) ;; *) echo "TIMEOUT: not serving after 40 min"; exit 3;; esac
bash /root/postcheck1017.sh boot$N
echo "=== restore $N done $(date -u +%T)"
