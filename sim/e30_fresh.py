"""E30b step 2: every product re-tested on E20's 256 fresh eaters with the EXACT solver.

Same eaters (RB.sample_cfgs(256, 2027)), same calibration noise (10% log-normal, seeds 2055 / 2056),
same band-assignment rule (e20_fresh.assign) and the same two f2 versions (e20_fresh.f2_both: all points,
FDA rule) as E20. Products:
  exact designs (E30b): "recipe K5 (nominal)" = best of the 10 seeds of runs/v2/e30/core/{t3}_K5_t0.3_n1_s*.json
      (the nominal-eater 5-coat recipe, lowest nominal loss), "E9 <kind>" and "E13 <tag>" from runs/v2/e30/eaters/;
  old designs rescored exactly: "old| <name>", the frozen E20 products (aroma_sim-optimised designs, exact physics).
Writes runs/v2/e30/eaters/fresh/{t3}.json in E20's chunk format ({name: [{seed, L, f2_all, f2_fda}]}).
Usage: python e30_fresh.py [TARGET ...]"""
import glob, json, os, sys
import numpy as np
import robust as RB, e30_lib as L
from e22_lloyd import which
from e20_fresh import N_TEST, TEST_SEED, SIG, KINDS, f2_both, assign, products as old_products

E = "runs/v2/e30/eaters/"
TAGS = ("B1", "B2", "B3", "B4", "B3x2", "B3a")


def recipe_k5(tn):
    fs = sorted(glob.glob(f"runs/v2/e30/core/{tn[:3]}_K5_t0.3_n1_s*.json"))
    rs = [json.load(open(f)) for f in fs]
    if not rs:
        return None, 0
    best = min(rs, key=lambda r: r["loss"])
    return best, len(rs)


def products(tn):
    t3 = tn[:3]; P = {}; meta = {}
    best, n = recipe_k5(tn)
    if best is not None:
        P["recipe K5 (nominal)"] = [dict(kind="single", design=best["design"], seed=best["seed"])]
        meta["recipe K5 (nominal)"] = dict(n_core_seeds=n, chosen_seed=best["seed"], nominal_loss=best["loss"])
    for k in KINDS:
        rows = [json.load(open(f)) for f in sorted(glob.glob(f"{E}e9_{t3}_{k}_s*.json"))]
        if rows:
            P[f"E9 {k}"] = [dict(kind="single", design=r["design"], seed=r["seed"]) for r in rows]
    for tag in TAGS:
        rows = [json.load(open(f)) for f in sorted(glob.glob(f"{E}e13_{t3}_{tag}_s*.json"))]
        if rows:
            P[f"E13 {tag}"] = [dict(kind="chart", designs=r["designs"], seed=r["seed"]) for r in rows]
    for mode in ("lloyd3", "lloyd3std"):
        for pre, pat in (("", f"{E}e22_{t3}_{mode}_s*.json"), ("old| ", f"runs/v2/e22/{t3}_{mode}_s*.json")):
            rows = [json.load(open(f)) for f in sorted(glob.glob(pat))]
            if rows:
                P[f"{pre}E22 {mode}"] = [dict(kind="lloyd", designs=r["designs"], order=r["order"], cuts=r["cuts"], seed=r["seed"]) for r in rows]
    for name, v in old_products(tn).items():
        P[f"old| {name}"] = v
    return P, meta


def run(tn, test, vg_meas, lam_meas, Rall):
    P, meta = products(tn)
    Cts = np.stack([L.Ct_of(tn, c) for c in test])
    cache = {}
    out = {}
    for name, vs in P.items():
        out[name] = []
        for v in vs:
            o = dict(seed=v.get("seed"), L={}, f2_all={}, f2_fda={})
            for j in range(N_TEST):
                if v["kind"] == "single": desc = v["design"]
                elif v["kind"] == "lloyd": desc = v["designs"][which(vg_meas[j], v["order"], v["cuts"])]
                else: desc = assign(v["designs"], vg_meas[j], lam_meas[j])
                key = json.dumps(desc, sort_keys=True)
                if key not in cache:
                    C = L.curves_many(desc, R=Rall)
                    cache[key] = (C, L.loss_np(C, Cts))
                C, Ls = cache[key]
                fa, ff = f2_both(C[j], Cts[j], L.T_AX, L.DT)
                o["L"][j] = float(Ls[j]); o["f2_all"][j] = fa.tolist(); o["f2_fda"][j] = ff.tolist()
            out[name].append(o)
        print(tn, name, len(vs), "seeds", "median loss", round(float(np.mean([np.median(list(o["L"].values())) for o in out[name]])), 4), flush=True)
    os.makedirs(E + "fresh", exist_ok=True)
    json.dump(out, open(f"{E}fresh/{tn[:3]}.json", "w"))
    json.dump(meta, open(f"{E}fresh/{tn[:3]}_meta.json", "w"), indent=1)


if __name__ == "__main__":
    targets = sys.argv[1:] or ["sequential", "lavender_first", "burst_then_sustain", "alternating"]
    test = RB.sample_cfgs(N_TEST, TEST_SEED)
    vg_meas = np.array([c.speeds[1] for c in test]) * np.exp(SIG * np.random.default_rng(2055).standard_normal(N_TEST))
    lam_meas = np.array([c.lam for c in test]) * np.exp(SIG * np.random.default_rng(2056).standard_normal(N_TEST))
    Rall = L.stack_rates(test)
    for tn in targets:
        run(tn, test, vg_meas, lam_meas, Rall)
