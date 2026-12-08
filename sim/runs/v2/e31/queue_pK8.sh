#!/bin/bash
cd /data/rbg/users/pblascof/compfab/fab/sim
for t in alternating burst_then_sustain; do
  CUDA_VISIBLE_DEVICES=3 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 \
    /data/rbg/users/pblascof/envs/aroma/bin/python e31b_print.py $t 0 --features 0 --K 8 --budget 3000 2>&1 | grep -v Warn
done
echo QUEUE_DONE
