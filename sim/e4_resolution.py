"""E4: price of fabricability = loss vs. minimum shell thickness t_min (the process resolution).

t_min ~ panning 0.1 mm, dip coating 0.3 mm, extrusion printing 0.4-0.8 mm, moulding 1.2 mm.
Same method everywhere (CMA-ES over thickness+material, exact convex graded-aroma placement),
K = 8 shells, 3 seeds, budget 3500 designs. Grid dx = 0.15 mm for t_min >= 0.3, dx = 0.05 for 0.1-0.2.
Scored on the hard design in the full simulator.
"""
import json, sys, time
import numpy as np, jax, jax.numpy as jnp
import common as Cm, bilevel as BL, designspaces as DS, optimize as O
import bench as Bn

TMIN = [float(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0.1, 0.2, 0.3, 0.5, 0.8, 1.2]
K = 8
res = []
for tm in TMIN:
    dx = 0.05 if tm < 0.3 else 0.15
    Kk = min(K, int(6.0 / tm) - 1)
    for tn in Cm.TARGETS:
        pr = Cm.Problem(tn, Cm.lit_fast(dx=dx, filter_radius=0.0))
        fb, params_of = BL.make_vec_eval_bl(pr, Kk, t_min=tm)

        class Ev(Bn.VecEvalBL):
            def __init__(self):
                self.prob, self.K, self.n, self.hist = pr, Kk, 0, []
                self.d = (Kk - 1) + 3 * Kk; self.fb, self.params_of = fb, params_of
        for s in (0, 1, 2):
            t0 = time.time(); ev = Ev()
            x = Bn.m_cmaes(ev, 3500, s)
            p, th, m = params_of(x)
            met = Bn.metrics_from_out(pr, pr.sim_j(p)); met.pop("C")
            rec = dict(t_min=tm, dx=dx, K=Kk, target=tn, seed=s, wall_s=time.time() - t0,
                       design=DS.describe_shells(th, 6.0, t_min=tm, masses=np.asarray(m)), **met)
            res.append(rec)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                              if k in ("t_min", "target", "seed", "loss", "onset_err", "f2", "wall_s")}), flush=True)
            json.dump(res, open(f"runs/v2/e4_resolution_{'_'.join(map(str, TMIN))}.json", "w"), indent=1)
