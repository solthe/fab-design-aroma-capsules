#!/bin/bash
# usage: queue_a.sh GPU "target seed" "target seed" ...
cd /data/rbg/users/pblascof/compfab/fab/sim
G=$1; shift
for job in "$@"; do
  set -- $job
  CUDA_VISIBLE_DEVICES=$G XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 \
    /data/rbg/users/pblascof/envs/aroma/bin/python e31a_robust.py $1 $2 --budget 1500 ${3:+--brittle $3} 2>&1 | grep -v Warn
done
echo QUEUE_DONE
