#!/bin/bash
cd /data/rbg/users/pblascof/compfab/fab/sim
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
P=/data/rbg/users/pblascof/envs/aroma/bin/python
( for t in sequential lavender_first alternating; do $P e27_map.py $t runs/v2/e13_${t:0:3}_B1_s0.json e13B1s0; done ) > runs/v2/e27/maps_B1.log 2>&1 &
( for t in sequential lavender_first alternating; do $P e27_map.py $t runs/v2/recipes/${t}_K5.json recipe; done ) > runs/v2/e27/maps_recipe.log 2>&1 &
wait
