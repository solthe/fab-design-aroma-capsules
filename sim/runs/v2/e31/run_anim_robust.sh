#!/bin/bash
cd /data/rbg/users/pblascof/compfab/fab/sim
export CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.3
for t in burst_then_sustain alternating; do
  /data/rbg/users/pblascof/envs/aroma/bin/python e31_anim.py --mode robust --target $t --scen 17 2>&1 | grep -v Warn | tail -3
done
/data/rbg/users/pblascof/envs/aroma/bin/python -c "import e31_figs as F; F.fig_robust_curves()" 2>&1 | grep -v Warn | tail -3
echo ANIM_DONE
