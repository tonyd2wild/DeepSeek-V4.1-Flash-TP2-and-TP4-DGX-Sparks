#!/bin/bash
# audit_nodes.sh LOG_DIR (head node): per node MemAvailable, the lane's load line, and error counts in LOG_DIR/tp4-lane.log
# (nodes from the lane's config.env, rank 0 first)
LD=${1:-/var/tmp/exl1214k/logs}
for h in $(source /var/tmp/exl1214k/config.env; echo "$NODES"); do
  ssh -n -o BatchMode=yes $h "L=$LD/tp4-lane.log; echo \"== \$(hostname) $h \$(date -u +%T)\"; free -m | awk '/^Mem:/{print \"  MemAvailable_MB=\" \$7}'; free -m | awk '/^Swap:/{print \"  swap_used_MB=\" \$3}';
    grep -m2 -E 'loaded_s|model [0-9.]+ GiB|serving deepseek' \$L | cut -c1-260 | sed 's/^/  /';
    echo \"  errors: \$(grep -ciE 'error|panic|fatal|MissingTritonVariant|stream error|nan|segfault|abort' \$L) (lines matching error|panic|fatal|MissingTritonVariant|stream error|nan|segfault|abort)\";
    grep -iE 'error|panic|fatal|MissingTritonVariant|stream error|segfault|abort' \$L | grep -v 'GET /\|POST /' | sort | uniq -c | sort -rn | head -8 | cut -c1-240 | sed 's/^/    /';
    echo \"  warnings (distinct): \$(grep -c '^warning' \$L)\"; docker ps --format '  {{.Names}} {{.Status}}' | grep tp4-lane"
done
