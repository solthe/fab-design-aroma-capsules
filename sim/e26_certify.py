"""E26: a distribution-free certificate for the size chart (Learn-then-Test, Angelopoulos et al. 2021,
arXiv 2110.01052). Question: if the shop only SELLS to eaters its calibration predicts will pass, can it
certify "at least 1 - alpha of the eaters we serve pass f2" with probability 1 - delta?

Data: E20's 256 fresh eaters (seed 2027), measurement noise seeds 2055/2056 (10% log-normal), per-eater
f2 of every frozen product (runs/v2/e20/*.json). No new simulation.
Per random 3-way split (train / calibration / test, 200 splits):
  score(eater) = pass share among its k = 15 nearest TRAIN eaters in (log measured v_gel, log measured clearance)
  serve(eater) = score >= lambda
  LTT: for lambda from strict to lax, H0: P(fail | served) > alpha, binomial p-value on the calibration
  third; fixed-sequence testing stops at the first non-rejection (family-wise error <= delta = 0.1).
Reported on the test third: fraction served, realised pass share among the served, and how often the
realised share is >= 1 - alpha (validity check; finite-sample noise on ~85 test eaters).
Writes runs/v2/e26_certify.json and figs/e26_certify.png."""
import glob, json
import numpy as np
from scipy.stats import binom
import robust as RB

SIG, N = 0.1, 256
DELTA, K_NN, SPLITS = 0.1, 15, 200
ALPHAS = [0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1]
PRODUCTS = ["recipe K5 (nominal)", "E13 B3", "E13 B3x2"]


def load(t3):
    P = {}
    for f in glob.glob(f"runs/v2/e20/{t3}_*.json"):
        for name, seeds in json.load(open(f)).items():
            if name not in PRODUCTS: continue
            P.setdefault(name, [dict() for _ in seeds])
            for k, s in enumerate(seeds):
                P[name][k].update({int(e): min(v) for e, v in s["f2_all"].items()})
    return {n: np.array([[d[e] for e in range(N)] for d in v]) for n, v in P.items()}   # (seeds, N) min f2


def run(passed, X, rng):
    out = {a: [] for a in ALPHAS}
    lams = np.linspace(1.0, 0.0, 41)
    for _ in range(SPLITS):
        idx = rng.permutation(N); tr, ca, te = np.array_split(idx, 3)
        def score(ii):
            d = ((X[ii, None, :] - X[None, tr, :]) ** 2).sum(-1)
            nn = np.argsort(d, 1)[:, :K_NN]
            return passed[tr][nn].mean(1)
        sc, st = score(ca), score(te)
        for a in ALPHAS:
            lam_ok = None
            for lam in lams:                      # fixed sequence, strict -> lax
                s = sc >= lam; n = int(s.sum())
                if n == 0: continue
                fails = int((~passed[ca][s]).sum())
                if binom.cdf(fails, n, a) <= DELTA: lam_ok = lam
                else: break
            if lam_ok is None:
                out[a].append((0.0, np.nan)); continue
            s = st >= lam_ok
            out[a].append((float(s.mean()), float(passed[te][s].mean()) if s.any() else np.nan))
    res = {}
    for a, v in out.items():
        v = np.array(v); ok = v[:, 1][~np.isnan(v[:, 1])]
        res[str(a)] = dict(served=float(v[:, 0].mean()), pass_served=float(np.nanmean(v[:, 1])) if len(ok) else None,
                           valid=float((ok >= 1 - a).mean()) if len(ok) else None, n_nonempty=int(len(ok)))
    return res


if __name__ == "__main__":
    test = RB.sample_cfgs(N, 2027)
    vg = np.array([c.speeds[1] for c in test]) * np.exp(SIG * np.random.default_rng(2055).standard_normal(N))
    lam = np.array([c.lam for c in test]) * np.exp(SIG * np.random.default_rng(2056).standard_normal(N))
    X = np.stack([np.log(vg), np.log(lam)], 1); X = (X - X.mean(0)) / X.std(0)
    R = {}
    for tn in ("sequential", "lavender_first", "alternating"):
        P = load(tn[:3]); R[tn] = {}
        for name, F in P.items():
            R[tn][name] = {"base_pass": float((F >= 50).mean()), "seeds": []}
            for s in range(F.shape[0]):
                R[tn][name]["seeds"].append(run(F[s] >= 50, X, np.random.default_rng(100 + s)))
            print(f"## {tn} | {name} | pass without selling rule {100 * R[tn][name]['base_pass']:.0f}%")
            for a in ALPHAS:
                rows = [r[str(a)] for r in R[tn][name]["seeds"]]
                sv = np.mean([r["served"] for r in rows]); ps = [r["pass_served"] for r in rows if r["pass_served"] is not None]
                va = [r["valid"] for r in rows if r["valid"] is not None]
                print(f"   certify >= {100 * (1 - a):.0f}%: serve {100 * sv:5.1f}%  realised pass among served "
                      f"{100 * np.mean(ps) if ps else float('nan'):5.1f}%  valid {np.mean(va) if va else float('nan'):.2f}")
    json.dump(R, open("runs/v2/e26_certify.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, tn in zip(axs, R):
        for (name, v), c in zip(R[tn].items(), ("#9a9a9a", "#f4a070", "#d24a00")):
            sv = [np.mean([r[str(a)]["served"] for r in v["seeds"]]) for a in ALPHAS]
            ax.plot([100 * (1 - a) for a in ALPHAS], [100 * x for x in sv], "o-", color=c, label=name)
        ax.set_title(tn, loc="left", fontsize=10); ax.set_xlabel("certified pass rate among served (%)")
    axs[0].set_ylabel("eaters served (%)"); axs[0].legend(fontsize=8, frameon=False)
    plt.tight_layout(); plt.savefig("runs/v2/figs/e26_certify.png", dpi=130)
