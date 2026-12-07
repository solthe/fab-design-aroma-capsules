"""E10: which uncertain parameter should we measure first?  (global sensitivity, given-data estimator)

For the best nominal design of each target (cmaes_bl seed 0), draw N parameter vectors from the
literature ranges (log-uniform, robust.RANGES), simulate, and estimate the first-order Sobol index of
each parameter, S_i = Var(E[Y | theta_i]) / Var(Y), by binning theta_i into equiprobable bins
(Plischke 2010; no extra simulations beyond the N draws). Y = log loss and Y = f2 pass (0/1).
Bootstrap (200 resamples) gives the spread. The ranking says which measurement buys most.
"""
import dataclasses, json, sys
import numpy as np, jax.numpy as jnp
import common as Cm, robust as RB

N, BINS, BOOT = 1024, 16, 200
KEYS = list(RB.RANGES)


def draws(n, seed):
    rng = np.random.default_rng(seed)
    V = np.exp(rng.uniform(np.log([RB.RANGES[k][0] for k in KEYS]), np.log([RB.RANGES[k][1] for k in KEYS]),
                           size=(n, len(KEYS))))
    base = Cm.lit_fast()
    cfgs = [dataclasses.replace(base, speeds=tuple(v[0:3]), chew=tuple(v[3:6]),
                                kappa=((1.0, 1.0), (1.0, 1.0), (v[6], v[7])), lam=v[8], t_bite=v[9]) for v in V]
    return V, cfgs


def first_order(x, y, bins=BINS):
    q = np.quantile(x, np.linspace(0, 1, bins + 1)); idx = np.clip(np.searchsorted(q, x, side="right") - 1, 0, bins - 1)
    mu = np.array([y[idx == b].mean() for b in range(bins)]); w = np.array([(idx == b).mean() for b in range(bins)])
    v = y.var()
    return float((w * (mu - y.mean()) ** 2).sum() / v) if v > 0 else 0.0


if __name__ == "__main__":
    targets = sys.argv[1:] or Cm.TARGETS
    V, cfgs = draws(N, 4242)
    out = {}
    for tn in targets:
        p = {k: jnp.asarray(v) for k, v in np.load(f"runs/v2/bench/cmaes_bl_K6_{tn}_s0.npz").items()}
        L, F = RB.evaluate([p], tn, cfgs)
        L, F = L[0], F[0]
        ylog, ypass = np.log(L), (F >= 50).all(-1).astype(float)
        rng = np.random.default_rng(0)
        rec = dict(loss=L.tolist(), f2=F.tolist(), pass_rate=float(ypass.mean()), S={}, S_pass={})
        for i, k in enumerate(KEYS):
            x = np.log(V[:, i])
            bs = [first_order(x[j], ylog[j]) for j in (rng.integers(0, N, N) for _ in range(BOOT))]
            bp = [first_order(x[j], ypass[j]) for j in (rng.integers(0, N, N) for _ in range(BOOT))]
            rec["S"][k] = [first_order(x, ylog), float(np.percentile(bs, 5)), float(np.percentile(bs, 95))]
            rec["S_pass"][k] = [first_order(x, ypass), float(np.percentile(bp, 5)), float(np.percentile(bp, 95))]
        out[tn] = rec
        print(tn, "pass", round(rec["pass_rate"], 3), {k: round(v[0], 3) for k, v in rec["S"].items()}, flush=True)
    out["params"] = V.tolist(); out["keys"] = KEYS
    json.dump(out, open("runs/v2/e10_sensitivity.json", "w"))
