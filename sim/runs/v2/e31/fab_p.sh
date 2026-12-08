#!/bin/bash
cd /data/rbg/users/pblascof/compfab/fab/sim
export CUDA_VISIBLE_DEVICES=3 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.35
for d in runs/v2/e31/p/alternating_s0_w0.4_z0.3_f1.json runs/v2/e31/p/burst_then_sustain_s0_w0.4_z0.3_f1.json; do
  echo $d; /data/rbg/users/pblascof/envs/aroma/bin/python e31c_fab.py $d 2>&1 | grep -v Warn | grep -E "designed_loss|as_built_loss|gap|f2|Traceback|Error" -A2
done
while ! grep -q "== a_eval" runs/v2/e31/final.log; do sleep 20; done
d=runs/v2/e31/p/alternating_s0_w0.4_z0.3_f0_K8.json; echo $d
/data/rbg/users/pblascof/envs/aroma/bin/python e31c_fab.py $d 2>&1 | grep -v Warn | grep -E "designed_loss|as_built_loss|gap|Traceback|Error"
echo FAB_DONE
