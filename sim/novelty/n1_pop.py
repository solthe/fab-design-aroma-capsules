"""N1d: population ceiling. For each of the 256 fresh test eaters (RB.sample_cfgs(256, 2027), the E20/E30 test
set), the certified upper bound on f2 of ANY concentric capsule (speed-limited relaxation, h 0.3) and of ANY
release mechanism (clearance-only), per aroma. An eater is 'servable' if both aromas' bounds reach 50.
The share of servable eaters is a ceiling for every product (single capsule, size chart, personalised capsule).
Run from fab/sim: python novelty/n1_pop.py TARGET [n_eaters]  ->  runs/v2/novelty/n1_pop_{target}.json"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import bound as Bd, robust as RB

tn = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 256
cfgs = RB.sample_cfgs(256, 2027)[:n]
rows = []; t0 = time.time()
for i, cfg in enumerate(cfgs):
    row = dict(i=i, lam=float(cfg.lam), v_gel=float(cfg.speeds[1]), t_bite=float(cfg.t_bite))
    for name, h in [("clear", None), ("h0.3", 0.3)]:
        f = Bd.bound(tn, cfg, h, "f2", iters=8000)
        row[name] = [float(x) for x in f["f2_max"]]
        row[name + "_gap"] = [float(u - l) for u, l in zip(f["ub"], f["lb"])]
    rows.append(row)
    if i % 16 == 0:
        print(i, row, f"{time.time() - t0:.0f}s", flush=True)
srv = lambda k: float(np.mean([min(r[k]) >= 50 for r in rows]))
out = dict(target=tn, n=n, servable_any_mechanism=srv("clear"), servable_concentric_h0_3=srv("h0.3"),
           wall_s=time.time() - t0, rows=rows)
json.dump(out, open(f"runs/v2/novelty/n1_pop_{tn}.json", "w"), indent=1)
print({k: v for k, v in out.items() if k != "rows"})
