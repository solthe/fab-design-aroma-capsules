#!/bin/bash
# Relaunch, on rosetta21, the jobs stopped on rosetta22 at 17:00 on 2026-12-07 (see MIGRATION_HANDOFF.md).
# Same commands as the handoffs; logs go to the same names (the stopped logs are archived in
# runs/v2/stopped_1700_rosetta22/). rosetta21 has 128 cores (shared) and 8 GPUs, so: 4 threads per job,
# BO on the least-used GPUs, E16 through a queue of 8 at a time (E16 handoff: <= 8 at once).
set -u
cd /data/rbg/users/pblascof/compfab/fab/sim
# Host-agnostic since 2026-12-07 19:30 (jobs were stopped on rosetta21 at the user's request).
[ "$(hostname -s)" = "rosetta22" ] && [ "$(date +%H)" -ge 17 ] && { echo "no jobs on rosetta22 after 17:00"; exit 1; }
PY=/data/rbg/users/pblascof/envs/aroma/bin/python
T=${THREADS:-4}; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T   # override: THREADS=2
read -ra GPUS <<< "${GPUS:-1 5 7 0 4}"; i=0   # override: GPUS="0 1 2" bash resume_rosetta21.sh

bo() {  # method target seed K
  local out=runs/v2/bo2/$1_K$4_$2_s$3
  [ -f $out.jsonl ] && { echo "skip $out (done)"; return; }
  CUDA_VISIBLE_DEVICES=${GPUS[$((i % ${#GPUS[@]}))]} setsid nohup $PY bench.py --methods $1 --targets $2 --seeds $3 \
    --budget 500 --K $4 --out $out.jsonl > $out.log 2>&1 < /dev/null &
  i=$((i + 1))
}
for s in 0 1 3; do bo bo alternating $s 6; done
for s in 0 2;   do bo bo sequential $s 4; done
for s in 0 2 3; do bo bo lavender_first $s 4; done
for s in 0 2 3; do bo bo burst_then_sustain $s 4; done
for s in 0 2 4; do bo bo alternating $s 4; done

# E18: evaluate the (finished) design pool on 1024 draws
for t in sequential lavender_first alternating; do
  [ -f runs/v2/e18_eval_${t:0:3}.npz ] || setsid nohup $PY e18_evppi.py eval --target $t > runs/v2/e18_eval_${t:0:3}.log 2>&1 < /dev/null &
done
# E19: calibration-probe design
for s in 0 1 2 3; do
  [ -f runs/v2/e19_opt_s$s.json ] || setsid nohup $PY e19_probe.py opt --seed $s --bank 1024 --evals 180 > runs/v2/e19_opt_s$s.log 2>&1 < /dev/null &
done
for s in 10 11; do   # restarts from the naive 2-coat probe (added by the E18/E19 fork)
  [ -f runs/v2/e19_opt_s${s}n.json ] || setsid nohup $PY e19_probe.py opt --seed $s --init naive --bank 1024 --evals 180 > runs/v2/e19_opt_s${s}n.log 2>&1 < /dev/null &
done
# post-processing waiters (run when their inputs exist)
setsid nohup bash e18_after.sh > runs/v2/e18_after.log 2>&1 < /dev/null &
setsid nohup bash e19_after.sh > runs/v2/e19_after.log 2>&1 < /dev/null &
# E16: 16 configurations, 8 at a time
JOBS=""
for t in sequential lavender_first burst_then_sustain alternating; do for K in 5 6; do for tm in 0.3 0.5; do
  [ -f runs/v2/e16_${t:0:3}_K${K}_t${tm}.json ] || JOBS="$JOBS $t:$K:$tm"
done; done; done
setsid nohup bash -c 'for j in '"$JOBS"'; do echo $j; done | xargs -P '"${E16_P:-8}"' -I{} bash -c '"'"'IFS=: read t K tm <<< "{}"; '"$PY"' e16_optimality.py --target $t --K $K --tmin $tm > runs/v2/e16_${t:0:3}_K${K}_t${tm}.log 2>&1'"'"'' \
  > runs/v2/e16_queue.log 2>&1 < /dev/null &
echo "launched at $(date)"
