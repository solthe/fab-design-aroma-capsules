#!/bin/bash
cd /data/rbg/users/pblascof/compfab/fab/sim
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl_e34
xargs -P 8 -L 1 /data/rbg/users/pblascof/envs/aroma/bin/python e34_pillcode.py < runs/v2/e34/jobs_pill.txt > runs/v2/e34/run_pill.log 2>&1
echo DONE >> runs/v2/e34/run_pill.log
