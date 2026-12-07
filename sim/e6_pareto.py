"""E6: fit vs. process complexity (number of coats K) at dip-coating resolution t_min = 0.3 mm.
Each coat is one manufacturing step, so K is the cost axis of a two-objective trade-off (course L22)."""
import json, time
import numpy as np
import common as Cm, bilevel as BL, designspaces as DS, bench as Bn
res = []
for K in (2, 3, 4, 5, 6, 8):
    for tn in Cm.TARGETS:
        pr = Cm.Problem(tn, Cm.lit_fast(filter_radius=0.0))
        fb, params_of = BL.make_vec_eval_bl(pr, K, t_min=0.3)

        class Ev(Bn.VecEvalBL):
            def __init__(self):
                self.prob, self.K, self.n, self.hist = pr, K, 0, []
                self.d = (K - 1) + 3 * K; self.fb, self.params_of = fb, params_of
        for s in (0, 1, 2):
            t0 = time.time(); ev = Ev(); x = Bn.m_cmaes(ev, 3500, s)
            p, th, m = params_of(x)
            met = Bn.metrics_from_out(pr, pr.sim_j(p)); met.pop("C")
            rec = dict(K=K, target=tn, seed=s, wall_s=time.time() - t0,
                       design=DS.describe_shells(th, 6.0, t_min=0.3, masses=np.asarray(m)), **met)
            res.append(rec)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                              if k in ("K", "target", "seed", "loss", "f2")}), flush=True)
            json.dump(res, open("runs/v2/e6_pareto.json", "w"), indent=1)
