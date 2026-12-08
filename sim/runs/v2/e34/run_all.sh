#!/bin/bash
# E34 launcher: 120 CPU runs, 12 at a time, JAX on CPU with 2 threads each.
cd /data/rbg/users/pblascof/compfab/fab/sim
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/mpl_e34
xargs -P 12 -L 1 /data/rbg/users/pblascof/envs/aroma/bin/python e34_baselines.py < runs/v2/e34/jobs.txt > runs/v2/e34/run.log 2>&1
echo DONE >> runs/v2/e34/run.log
