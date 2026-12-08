#!/bin/bash
# Waits for the E18 pool evaluations, then runs the EVPPI analysis for each target (logs runs/v2/e18_analyze_{t3}.log).
cd /data/rbg/users/pblascof/compfab/fab/sim
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=/data/rbg/users/pblascof/envs/aroma/bin/python
for t in sequential lavender_first alternating; do
  t3=${t:0:3}
  until [ -f runs/v2/e18_eval_$t3.npz ]; do sleep 60; done
  sleep 20
  $PY e18_evppi.py analyze --target $t > runs/v2/e18_analyze_$t3.log 2>&1
done
echo E18_ANALYZE_DONE
