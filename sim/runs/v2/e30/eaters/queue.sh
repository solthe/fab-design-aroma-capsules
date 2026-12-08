#!/bin/bash
cd /data/rbg/users/pblascof/compfab/fab/sim
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
cat runs/v2/e30/eaters/jobs.txt | xargs -P ${P:-12} -L 1 bash -c '/data/rbg/users/pblascof/envs/aroma/bin/python e30_robust.py "$@" >> runs/v2/e30/eaters/robust.log 2>&1' _
echo QUEUE_DONE >> runs/v2/e30/eaters/robust.log
