#!/bin/bash
# runs after all optimisation jobs end: b_eval, fab exports, a_eval with brittle designs, tables, figures, 3D animation
cd /data/rbg/users/pblascof/compfab/fab/sim
PY=/data/rbg/users/pblascof/envs/aroma/bin/python
export CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.35
while pgrep -f "[e]31a_robust.py|[e]31b_3d.py|[e]31b_print.py|[e]31_anim.py" > /dev/null; do sleep 30; done
echo "== b_eval"; $PY e31b_eval.py 2>&1 | grep -v Warn | tail -20
echo "== fab"
for d in runs/v2/e31/p/alternating_s0_w0.4_z0.3_f1.json runs/v2/e31/p/burst_then_sustain_s0_w0.4_z0.3_f1.json runs/v2/e31/p/alternating_s0_w0.4_z0.3_f0_K8.json; do
  $PY e31c_fab.py $d 2>&1 | grep -v Warn | grep -E "designed_loss|as_built_loss|gap|Traceback|Error"
done
for wz in "0.4 0.3" "0.2 0.2"; do set -- $wz
  $PY e31c_fab.py runs/v2/e31/b/alternating_s1.json --w $1 --lz $2 2>&1 | grep -v Warn | grep -E "designed_loss|as_built_loss|gap|Traceback|Error"
done
echo "== a_eval brittle"
for t in burst_then_sustain alternating; do $PY e31a_eval.py $t 2>&1 | grep -v Warn | grep -E "eaters|wrote|Traceback|Error"; done
echo "== 3d anim"; $PY e31_anim.py --mode 3d --design runs/v2/e31/p/alternating_s1_w0.4_z0.3_f1.json 2>&1 | grep -v Warn | tail -2
echo "== tables, figs"; JAX_PLATFORMS=cpu $PY e31_tables.py > /dev/null 2>&1; $PY e31_figs.py 2>&1 | grep -v Warn | tail -5
echo FINAL_DONE
