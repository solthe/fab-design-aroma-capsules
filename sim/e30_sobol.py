"""E30b step 4 (H5, E10 redone): which uncertain rate drives the error, on the exact solver.

Design per target: the new 5-coat recipe (best of the 10 nominal seeds of runs/v2/e30/core/{t3}_K5_t0.3_n1_s*.json),
and, for old-vs-exact, the old 5-coat recipe (runs/v2/recipes/{tn}_K5.json) scored with exact physics.
Draws: e10_sensitivity.draws(N, 4242) (log-uniform over robust.RANGES; the first 1024 rows are E10's draws),
N = 8192 (8x E10). Y = log loss (and the f2 pass indicator, both aromas, all points).
Estimator: e10_ci.py exactly: 16-bin first-order index, bias correction by the mean of 500 permutations,
basic bootstrap CI (1000 resamples) shifted by the same bias, null95 = 95th percentile under permutation.
Also reported at N = 1024 (E10's size) to show the CI gain. Writes runs/v2/e30/eaters/sobol.json."""
import glob, json, sys
import numpy as np
import e10_sensitivity as E10, e30_lib as L, robust as RB

N = 8192


def ci(x, y, rng, nperm=500, nboot=1000):
    S = E10.first_order(x, y); n = len(x)
    null = np.array([E10.first_order(rng.permutation(x), y) for _ in range(nperm)])
    bs = np.array([E10.first_order(x[j], y[j]) for j in (rng.integers(0, n, n) for _ in range(nboot))])
    b0 = null.mean()
    lo, hi = 2 * S - np.percentile(bs, 97.5) - b0, 2 * S - np.percentile(bs, 2.5) - b0
    return dict(S_raw=S, S_bc=S - b0, ci=[max(lo, 0.0), max(hi, 0.0)], null95=float(np.percentile(null, 95)),
                distinguishable=bool(S > np.percentile(null, 95)))


def designs(tn):
    out = {}
    rs = [json.load(open(f)) for f in glob.glob(f"runs/v2/e30/core/{tn[:3]}_K5_t0.3_n1_s*.json")]
    if rs:
        b = min(rs, key=lambda r: r["loss"]); out["exact recipe K5"] = dict(design=b["design"], seed=b["seed"], n_core=len(rs))
    out["old recipe K5 (exact physics)"] = dict(design=json.load(open(f"runs/v2/recipes/{tn}_K5.json"))["design"])
    return out


def per_seed(targets):
    """Design dependence of H5: bias-corrected index (100 permutations, no bootstrap) for every core K5 seed."""
    V, cfgs = E10.draws(N, 4242); R = L.stack_rates(cfgs); out = {}
    for tn in targets:
        Cts = np.stack([L.Ct_of(tn, c) for c in cfgs]); out[tn] = []
        for f in sorted(glob.glob(f"runs/v2/e30/core/{tn[:3]}_K5_t0.3_n1_s*.json")):
            r = json.load(open(f)); y = np.log(L.loss_np(L.curves_many(r["design"], R=R), Cts)); rng = np.random.default_rng(1)
            S = {}
            for i, k in enumerate(E10.KEYS):
                x = np.log(V[:, i]); S[k] = E10.first_order(x, y) - np.mean([E10.first_order(rng.permutation(x), y) for _ in range(100)])
            out[tn].append(dict(seed=r["seed"], nominal_loss=r["loss"], materials=[c["material"] for c in r["design"]], S_bc=S))
            print(tn, r["seed"], round(r["loss"], 4), [c["material"][:3] for c in r["design"]], {k: round(v, 2) for k, v in S.items() if v > 0.03}, flush=True)
    json.dump(out, open("runs/v2/e30/eaters/sobol_seeds.json", "w"), indent=1)


if __name__ == "__main__" and sys.argv[1:2] == ["seeds"]:
    per_seed(sys.argv[2:] or ["sequential", "lavender_first", "burst_then_sustain", "alternating"])
elif __name__ == "__main__":
    targets = sys.argv[1:] or ["sequential", "lavender_first", "burst_then_sustain", "alternating"]
    V, cfgs = E10.draws(N, 4242)
    R = L.stack_rates(cfgs)
    res = dict(keys=E10.KEYS, N=N)
    for tn in targets:
        Cts = np.stack([L.Ct_of(tn, c) for c in cfgs])
        res[tn] = {}
        for name, d in designs(tn).items():
            C = L.curves_many(d["design"], R=R)
            Ls = L.loss_np(C, Cts)
            F = np.stack([RB.f2_of(C[j], Cts[j], L.T_AX, L.DT) for j in range(N)])
            y = np.log(Ls); yp = (F >= 50).all(-1).astype(float)
            rec = dict(meta={k: v for k, v in d.items() if k != "design"}, pass_rate=float(yp.mean()),
                       median_loss=float(np.median(Ls)), S={}, S_1024={}, S_pass={})
            for i, k in enumerate(E10.KEYS):
                x = np.log(V[:, i])
                rec["S"][k] = ci(x, y, np.random.default_rng(1))
                rec["S_1024"][k] = ci(x[:1024], y[:1024], np.random.default_rng(1))
                rec["S_pass"][k] = ci(x, yp, np.random.default_rng(1), nperm=200, nboot=200)
            res[tn][name] = rec
            print(tn, "|", name, "| pass", round(rec["pass_rate"], 3), "| median", round(rec["median_loss"], 4), "|",
                  {k: (round(v["S_bc"], 3), [round(c, 3) for c in v["ci"]], "*" if v["distinguishable"] else "")
                   for k, v in rec["S"].items() if v["distinguishable"]}, flush=True)
    json.dump(res, open("runs/v2/e30/eaters/sobol.json", "w"), indent=1)
