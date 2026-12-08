#!/bin/bash
cd /data/rbg/users/pblascof/compfab/fab/sim
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
cat $1 | xargs -P ${P:-9} -L 1 bash -c '/data/rbg/users/pblascof/envs/aroma/bin/python e30_lloyd.py "$@" >> runs/v2/e30/eaters/lloyd.log 2>&1' _
echo QUEUE_DONE $1 >> runs/v2/e30/eaters/lloyd.log
