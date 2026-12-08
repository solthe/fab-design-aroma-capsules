"""E6b: E6 with 7 more seeds (3-9), to measure the seed spread that the 3-seed medians of E6 hid.
Same evaluator, budget and rescoring as e6_pareto.py; writes runs/v2/e6b_seeds.json (E6's file untouched).
Combined with E6 seeds 0-2 this gives 10 seeds per (K, target): report median, best, and P(seed within
0.002 of the best), i.e. how often one cmaes_bl run finds the best basin."""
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
        for s in range(3, 10):
            t0 = time.time(); ev = Ev(); x = Bn.m_cmaes(ev, 3500, s)
            p, th, m = params_of(x)
            met = Bn.metrics_from_out(pr, pr.sim_j(p)); met.pop("C")
            rec = dict(K=K, target=tn, seed=s, wall_s=time.time() - t0,
                       design=DS.describe_shells(th, 6.0, t_min=0.3, masses=np.asarray(m)), **met)
            res.append(rec)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                              if k in ("K", "target", "seed", "loss", "f2")}), flush=True)
            json.dump(res, open("runs/v2/e6b_seeds.json", "w"), indent=1)
