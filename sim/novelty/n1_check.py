"""N1 step 1: validity (H-N1a) and nominal-eater bounds (H-N1b, H-N1c). Run from fab/sim:
JAX_PLATFORMS=cpu python novelty/n1_check.py  ->  runs/v2/novelty/n1_nominal.json"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax.numpy as jnp
import bound as Bd, shell_exact as SE, robust as RB, optimize as O, e30_lib as E30, common as Cm

OUT = "runs/v2/novelty"
TG = ["sequential", "lavender_first", "burst_then_sustain", "alternating"]
SH = dict(sequential="seq", lavender_first="lav", burst_then_sustain="bur", alternating="alt")
BASE = Bd.BASE
res = dict(validity={}, nominal={})

# ---- H-N1a: validity. Recipes + random designs at random eaters.
t0 = time.time()
rng = np.random.default_rng(0)
eaters = RB.sample_cfgs(20, 99)
viol_max, cmatch = 0.0, 0.0
cases = []
for tn in TG:
    th, mats, doses = SE.from_desc(json.load(open(f"runs/v2/recipes_exact/{tn}_K5.json"))["design"])
    cases.append((th, mats, doses, BASE))
for i in range(200):
    K = int(rng.integers(2, 8)); h = 0.3
    cuts = np.sort(rng.uniform(0, 1, K - 1)) * (BASE.R_cap - K * h)
    th = np.diff(np.concatenate([[0], cuts, [BASE.R_cap - K * h]])) + h
    cases.append((th, rng.integers(0, 3, K), rng.dirichlet(np.ones(K) * 0.5, 2).T, eaters[i % 20]))
gcache = {}
for th, mats, doses, cfg in cases:
    rel = Bd.design_release(th, mats, doses, cfg)
    key = id(cfg)
    if key not in gcache:
        gcache[key] = Bd.rate_cap(cfg, 0.3)
    M = np.asarray(cfg.amounts)[None] / Bd.V
    viol_max = max(viol_max, float(np.max(rel / (M * gcache[key][:, None]) - 1)))
    A = Bd.clearance_matrix(float(cfg.lam))
    C = A @ rel
    Cs = np.asarray(SE.curves(jnp.asarray(th, jnp.float32), jnp.asarray(mats), jnp.asarray(doses, jnp.float32), cfg))
    cmatch = max(cmatch, float(np.max(np.abs(C - Cs)) / (np.max(np.abs(Cs)) + 1e-12)))
res["validity"] = dict(n_designs=len(cases), max_rel_excess_over_cap=viol_max, max_rel_curve_mismatch_vs_shell_exact=cmatch,
                       wall_s=time.time() - t0)
print("validity", res["validity"], flush=True)

# ---- nominal eater bounds
best_known = dict(sequential=0.01347, lavender_first=0.00912, burst_then_sustain=0.02042, alternating=0.01446)
for tn in TG:
    rec = json.load(open(f"runs/v2/recipes_exact/{tn}_K5.json"))
    th, mats, doses = SE.from_desc(rec["design"])
    Crec = np.asarray(SE.curves(jnp.asarray(th), jnp.asarray(mats), jnp.asarray(doses), BASE))
    ct = E30.Ct_of(tn, BASE)
    rec_loss = float(O.curve_loss(jnp.asarray(Crec), jnp.asarray(ct), Bd.DT))
    rec_f2 = [float(v) for v in RB.f2_of(Crec, ct, Bd.TAX, Bd.DT)]
    row = dict(recipe_K5_loss=rec_loss, recipe_f2=rec_f2, best_known=best_known[tn])
    for name, h in [("clearance_only", None), ("speed_h0.1", 0.1), ("speed_h0.3", 0.3)]:
        t1 = time.time()
        b = Bd.bound(tn, BASE, h, "loss", iters=20000)
        f = Bd.bound(tn, BASE, h, "f2", iters=20000)
        row[name] = dict(lb=float(sum(b["lb"])), ub=float(sum(b["ub"])), lb_per_aroma=b["lb"],
                         f2_max=f["f2_max"], wall_s=time.time() - t1)
        if name == "speed_h0.3":
            np.save(f"{OUT}/n1_r_{SH[tn]}.npy", b["r"])
        print(tn, name, row[name], flush=True)
    row["ratio_best_over_LB_h0.3"] = best_known[tn] / row["speed_h0.3"]["lb"]
    row["ratio_best_over_LB_clear"] = best_known[tn] / row["clearance_only"]["lb"]
    res["nominal"][tn] = row
json.dump(res, open(f"{OUT}/n1_nominal.json", "w"), indent=1)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if "ratio" in kk} for k, v in res["nominal"].items()}))
