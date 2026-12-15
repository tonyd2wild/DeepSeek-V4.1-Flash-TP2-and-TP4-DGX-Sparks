#!/bin/bash
# kvmax_step.sh LANE POOL RESTORE_POOL (head node, 2026-12-15): one KV-max test step.
# LANE a = exl1214k (EXL3), b = tf1214k (native). Waits up to 120 s for :8000 idle (tensorfold:num_requests_running 0), then runs
# the lane pool-up test (a: /var/tmp/exl1214k/pool_up_1215.sh, b: /var/tmp/tf1214p/pool_up_tf1214k_1215.sh, the same test),
# archives its logs to /var/tmp/kvmax1215/<lane>-<pool>-<UTC>/, and if the start failed restarts the same lane at RESTORE_POOL at once.
LANE=$1; P=$2; R=$3; A=/var/tmp/kvmax1215; S=$(date -u +%Y%m%dT%H%M%SZ)
case $LANE in
 a) T=/var/tmp/exl1214k; LD=$T/logs; PU=$T/pool_up_1215.sh; name=exl1214k; START=$T/start_exl1214k.sh; STOP=$T/stop_exl1214k.sh
    C="$LD/checks_exl1214k.txt $LD/quick_checks.txt $LD/probe_exl1214k.log $LD/audit_exl1214k_after_checks.txt";;
 b) T=/var/tmp/tf1214p; LD=$T/logs/kvmax; PU=$T/pool_up_tf1214k_1215.sh; name=tf1214k; START=$T/start_tf1214k.sh; STOP=$T/stop_tf1214k.sh
    C="$LD/checks_tf1214k.txt $LD/quick_checks.txt $LD/probe_tf1214k.log $LD/audit_tf1214k_after_checks.txt";;
 *) echo "LANE a|b" >&2; exit 2;;
esac
D=$A/$name-$P-$S; mkdir -p $D; L=$LD/pool_up_$P.log; M=$LD/mem_samples_$P.txt
echo "STEP $name pool=$P restore=$R begin $(date -u +%FT%TZ)" | tee $D/step.log
for i in $(seq 1 24); do
  mt=$(curl -s -m 5 localhost:8000/metrics); r=$(echo "$mt" | awk "/^tensorfold:num_requests_running /{print \$2}"); w=$(echo "$mt" | awk "/^tensorfold:num_requests_waiting /{print \$2}")
  echo "$(date -u +%T) running=${r:-none} waiting=${w:-none}" >> $D/step.log
  [ -z "$r" ] && break; [ "$r" = 0 ] && break; sleep 5
done
echo "IDLE_CHECK_END $(date -u +%FT%TZ) running=${r:-none} (go)" | tee -a $D/step.log
bash $PU $P
if grep -q "START FAILED" $L; then
  { echo "START FAILED at $P -> restore $name at $R begin $(date -u +%FT%TZ)"; bash $STOP; bash $START $R; echo "RESTORE rc=$? end $(date -u +%FT%TZ)"
    echo "health: $(curl -s -m 10 http://127.0.0.1:8000/health | head -c 200)"; } >> $D/step.log 2>&1
fi
cp $L $M $C $D/ 2>/dev/null
for f in $D/pool_up_*.log; do grep -E "^== |rc=|START|avail|idle |burst ok|min avail|^\{|left after|DONE|FAILED|errors:" $f > $D/summary.txt; done
echo "STEP_END $(date -u +%FT%TZ)" >> $D/step.log; echo "$D" > $A/last_step.txt
