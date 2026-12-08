#!/bin/bash
# usage: queue_b.sh GPU EXTRA_ARGS "target seed" ...
cd /data/rbg/users/pblascof/compfab/fab/sim
G=$1; X=$2; shift 2
for job in "$@"; do
  set -- $job
  CUDA_VISIBLE_DEVICES=$G XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 \
    /data/rbg/users/pblascof/envs/aroma/bin/python e31b_3d.py $1 $2 $X 2>&1 | grep -v Warn
done
echo QUEUE_DONE
