#!/bin/bash
# Waits for the 6 E19 optimisations, then rescores on a bank of 8192, propagates to the E13b chart, and draws figures.
cd /data/rbg/users/pblascof/compfab/fab/sim
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=/data/rbg/users/pblascof/envs/aroma/bin/python
for f in s0 s1 s2 s3 s10n s11n; do until [ -f runs/v2/e19_opt_$f.json ]; do sleep 120; done; done
$PY e19_probe.py rescore --bank 8192 > runs/v2/e19_rescore.log 2>&1
$PY e19_propagate.py --bank 8192 > runs/v2/e19_propagate.log 2>&1
$PY e18_figs.py > runs/v2/e18_figs.log 2>&1
echo E19_DONE
