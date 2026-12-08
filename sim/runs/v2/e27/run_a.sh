#!/bin/bash
# E27a queue: 3 targets x 4 chunks, 4 at a time
cd /data/rbg/users/pblascof/compfab/fab/sim
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
for t in sequential lavender_first alternating; do for c in 0 1 2 3; do echo "$t $c"; done; done | \
  xargs -P 4 -L 1 bash -c '/data/rbg/users/pblascof/envs/aroma/bin/python e27a_bite.py $0 $1 4 > runs/v2/e27/a_${0:0:3}_$1.log 2>&1'
echo done > runs/v2/e27/a_DONE
