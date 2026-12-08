#!/bin/bash
# chain_eval.sh WAITLOG GPU "file1 file2 ..." target1 target2 ...
cd /data/rbg/users/pblascof/compfab/fab/sim
LOG=$1; G=$2; FILES=$3; shift 3
until grep -q QUEUE_DONE $LOG; do sleep 30; done
for f in $FILES; do until [ -f $f ]; do sleep 30; done; done
for tn in "$@"; do
  CUDA_VISIBLE_DEVICES=$G XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 \
    /data/rbg/users/pblascof/envs/aroma/bin/python e31a_eval.py $tn --eaters 64 2>&1 | grep --line-buffered -v Warn
done
echo CHAIN_DONE
