#!/bin/bash
# Slot-limited queue for E27/E28: runs each line of $1 (a shell command, run from fab/sim) when fewer than
# MAXP of our own e27*/e28* python processes are running. Skips a job whose output file (2nd field after '#') exists.
cd /data/rbg/users/pblascof/compfab/fab/sim
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
MAXP=${MAXP:-6}
slots() { [ -f runs/v2/e28/MAXP ] && cat runs/v2/e28/MAXP || echo $MAXP; }
while IFS= read -r line; do
  [ -z "$line" ] && continue
  out=$(echo "$line" | sed -n 's/.*# *OUT=\([^ ]*\).*/\1/p')
  if [ -n "$out" ] && { [ -f "$out" ] || [ -f "${out%.json}.log" ]; }; then echo "skip $out (exists or started)"; continue; fi
  while [ "$(pgrep -u $USER -fc '^/data/rbg/users/pblascof/envs/aroma/bin/python e2[78]')" -ge "$(slots)" ]; do sleep 30; done
  echo "$(date +%H:%M:%S) start: $line"
  bash -c "$line" &
  sleep 20
done < "$1"
wait
echo "$(date +%H:%M:%S) queue $1 done"
