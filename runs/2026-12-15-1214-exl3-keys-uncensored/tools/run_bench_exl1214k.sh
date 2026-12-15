#!/bin/bash
# run_bench_exl1214k.sh LABEL OUTDIR [MAXWAIT]: waits for :8000 to be quiet (no outside POST for 60 s, max 15 min wait), then runs the
# same bench as tf1214k and exl1214 got (v41bench_tf.py defaults, prompt set v1) with the 1 s traffic sampler.
L=$1; O=$2; MAXW=${3:-900}; LOG=/var/tmp/exl1214k/logs/tp4-lane.log
mkdir -p $O; cd $O
t0=$(date +%s); last=$(grep -c '"POST ' $LOG); quiet_since=$(date +%s)
while :; do
  n=$(grep '"POST ' $LOG | grep -vc '\] 127\.0\.0\.1 ')
  c=$(curl -s -m 3 http://127.0.0.1:8000/health | python3 -c "import json,sys; print(json.load(sys.stdin)['live']['connections'])" 2>/dev/null)
  if [ "$n" != "$last" ] || [ "$c" != "0" ]; then quiet_since=$(date +%s); last=$n; fi
  now=$(date +%s)
  if [ $((now - quiet_since)) -ge 60 ]; then echo "quiet for 60 s at $(date -u +%T)" >> $O/bench_ts.txt; break; fi
  if [ $((now - t0)) -ge $MAXW ]; then echo "no 60 s quiet window in $MAXW s (outside client busy on :8000), running anyway $(date -u +%T)" >> $O/bench_ts.txt; break; fi
  sleep 3
done
nohup python3 /var/tmp/exl1214k/traffic_sampler.py $O/traffic.tsv $LOG > /dev/null 2>&1 &
echo "bench $L full start $(date -u +%FT%TZ)" >> $O/bench.txt
python3 -u /var/tmp/tf1017/v41bench_tf.py --base http://127.0.0.1:8000/v1 --model deepseek-v4.1-flash --label $L --out $O \
  --notes "TensorFold tf1214p engine (same build as tf1214k) on the DeepSeek-V4.1-Flash-1214 EXL3 4.0bpw pack (ExLlamaV3 1.6.3) + Keys 1214 wo_b L10-35 re-quantized to EXL3 K=6 (UNCENSORED), EXL3 round table, pool 16777216" 2>&1 \
  | while IFS= read -r line; do echo "$line" >> $O/bench.txt; echo "$(date -u +%T) $line" >> $O/bench_ts.txt; done
touch $O/traffic.tsv.stop
echo "BENCH_DONE $(date -u +%FT%TZ)" >> $O/bench_ts.txt
# cold-prefill proof: the four prefill prompts must show cached=0 in the rank-0 log
grep -E "prompt=(2950|11592|46810|93335) " $LOG | tail -4 | sed 's/^/prefill log: /' | cut -c1-140 >> $O/bench_ts.txt
python3 /var/tmp/exl1214k/flag_cells.py $O/bench_ts.txt $O/traffic.tsv > $O/cell_flags.txt
python3 /var/tmp/exl1214k/compare.py /var/tmp/keys1214/bench/bench-tf1214k.json $O/bench-$L.json $O/compare_tf1214k_vs_$L.md > /dev/null
