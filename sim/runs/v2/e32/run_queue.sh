#!/bin/bash
# usage: run_queue.sh JOBFILE NPROC  (run from fab/sim); each line = python args + redirection
cd /data/rbg/users/pblascof/compfab/fab/sim
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
P=/data/rbg/users/pblascof/envs/aroma/bin/python
xargs -P "$2" -I{} bash -c "$P {}" < "$1"
echo "QUEUE DONE $1 $(date)"
