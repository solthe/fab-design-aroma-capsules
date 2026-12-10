"""Export release curves of representative designs -> runs/v2/curves.json (for figures and the web page).

For each target: the target curves, and the as-built curves of seed 0 of
  topo      checkpoint method E (voxel topology optimization)
  cmaes     CMA-ES over 6 hard shells
  cmaes_bl  CMA-ES + exact aroma placement (ours)
all at the 3500-FSE budget, simulated without the design filter (as built).
"""
import json
import numpy as np, jax.numpy as jnp
import common as Cm, bench as Bn, designspaces as DS

designs = {}
for l in open("runs/v2/bench_fast6.jsonl"):
    r = json.loads(l)
    if r["seed"] == 0:
        designs[(r["method"], r["target"])] = r["design"]

out = {}
for tn in Cm.TARGETS:
    pr = Cm.Problem(tn)
    rec = dict(t=[float(x) for x in pr.t], target=np.asarray(pr.Ct).tolist(), methods={})
    for meth in ("topo", "cmaes", "cmaes_bl"):
        p = {k: jnp.asarray(v) for k, v in np.load(f"runs/v2/bench/{meth}_K6_{tn}_s0.npz").items()}
        met = Bn.metrics_from_out(pr, pr.sim_j(p if meth.endswith("_bl") else DS.hard(p)))
        C = met.pop("C")
        rec["methods"][meth] = dict(C=np.asarray(C).tolist(), design=designs.get((meth, tn)), **met)
        print(tn, meth, round(met["loss"], 4), flush=True)
    out[tn] = rec
json.dump(out, open("runs/v2/curves.json", "w"))
