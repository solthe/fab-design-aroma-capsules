"""E30b step 4: the E26 Learn-then-Test certificate rerun on the EXACT fresh-eater results.

Identical procedure to e26_certify.py (same 256 eaters, measurement noise seeds 2055/2056, 200 random
train/calibration/test splits, kNN score with k = 15 in (log measured v_gel, log measured clearance),
fixed-sequence binomial tests, delta = 0.1, the same alphas, rng 100 + seed); only the per-eater f2 come
from runs/v2/e30/eaters/fresh/{t3}.json (exact solver, E30b designs). Also reports the AUC of the score
on the test third (rank AUC, mean over splits), the quantity E26 used to explain the failure.
Writes runs/v2/e30/eaters/certify.json and runs/v2/figs/e30_certify.png."""
import json
import numpy as np
import robust as RB, e26_certify as E26

PRODUCTS = ["recipe K5 (nominal)", "E13 B3", "E13 B3x2"]


def load(t3):
    P = {}
    for name, seeds in json.load(open(f"runs/v2/e30/eaters/fresh/{t3}.json")).items():
        if name in PRODUCTS:
            P[name] = np.array([[min(s["f2_all"][str(e)]) for e in range(E26.N)] for s in seeds])
    return P


def auc(passed, X, rng, splits=200):
    out = []
    for _ in range(splits):
        idx = rng.permutation(E26.N); tr, ca, te = np.array_split(idx, 3)
        d = ((X[te, None, :] - X[None, tr, :]) ** 2).sum(-1)
        sc = passed[tr][np.argsort(d, 1)[:, :E26.K_NN]].mean(1); y = passed[te]
        if y.all() or (~y).all(): continue
        pos, neg = sc[y], sc[~y]
        out.append(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))
    return float(np.mean(out))


if __name__ == "__main__":
    test = RB.sample_cfgs(E26.N, 2027)
    vg = np.array([c.speeds[1] for c in test]) * np.exp(E26.SIG * np.random.default_rng(2055).standard_normal(E26.N))
    lam = np.array([c.lam for c in test]) * np.exp(E26.SIG * np.random.default_rng(2056).standard_normal(E26.N))
    X = np.stack([np.log(vg), np.log(lam)], 1); X = (X - X.mean(0)) / X.std(0)
    R = {}
    for tn in ("sequential", "lavender_first", "alternating"):
        P = load(tn[:3]); R[tn] = {}
        for name, F in P.items():
            R[tn][name] = {"base_pass": float((F >= 50).mean()), "seeds": [],
                           "auc": float(np.mean([auc(F[s] >= 50, X, np.random.default_rng(100 + s)) for s in range(F.shape[0])]))}
            for s in range(F.shape[0]):
                R[tn][name]["seeds"].append(E26.run(F[s] >= 50, X, np.random.default_rng(100 + s)))
            print(f"## {tn} | {name} | pass without selling rule {100 * R[tn][name]['base_pass']:.0f}% | AUC {R[tn][name]['auc']:.2f}")
            for a in E26.ALPHAS:
                rows = [r[str(a)] for r in R[tn][name]["seeds"]]
                sv = np.mean([r["served"] for r in rows]); ps = [r["pass_served"] for r in rows if r["pass_served"] is not None]
                va = [r["valid"] for r in rows if r["valid"] is not None]
                print(f"   certify >= {100 * (1 - a):.0f}%: serve {100 * sv:5.1f}%  realised pass among served "
                      f"{100 * np.mean(ps) if ps else float('nan'):5.1f}%  valid {np.mean(va) if va else float('nan'):.2f}")
    json.dump(R, open("runs/v2/e30/eaters/certify.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, tn in zip(axs, R):
        for (name, v), c in zip(R[tn].items(), ("#9a9a9a", "#f4a070", "#d24a00")):
            sv = [np.mean([r[str(a)]["served"] for r in v["seeds"]]) for a in E26.ALPHAS]
            ax.plot([100 * (1 - a) for a in E26.ALPHAS], [100 * x for x in sv], "o-", color=c,
                    label=f"{name} (base {100 * v['base_pass']:.0f}%)")
        ax.set_title(tn, loc="left", fontsize=10); ax.set_xlabel("certified pass rate among served (%)")
        ax.legend(fontsize=7, frameon=False)
    axs[0].set_ylabel("eaters served (%)")
    fig.suptitle("E30b / E26 on the exact solver: share of eaters the shop can serve with a certified pass rate (delta 0.1)", x=0.01, ha="left", fontsize=10)
    plt.tight_layout(); plt.savefig("runs/v2/figs/e30_certify.png", dpi=130)
