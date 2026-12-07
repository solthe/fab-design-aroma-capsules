"""E10 fix: bias-corrected first-order indices with consistent confidence intervals.

The binning estimator is biased upward (about (bins-1)/N = 0.015 for a parameter with no effect) and
the percentile bootstrap adds more (duplicated draws make bins look purer), so the old intervals could
exclude their own point estimate. Here, from the SAVED draws (no new simulations):
  S_bc   = S - mean of S under 500 permutations of theta_i (the no-effect level)
  CI     = basic bootstrap: [2 S - q97.5, 2 S - q2.5] of 1000 resamples (cancels the resampling bias),
           shifted by the same permutation mean
  null95 = 95th percentile of S under permutation: an index below it is indistinguishable from zero
"""
import json, numpy as np
from e10_sensitivity import first_order, KEYS
D = json.load(open("runs/v2/e10_sensitivity.json"))
V = np.array(D["params"]); N = len(V)
rng = np.random.default_rng(1)
out = {}
for tn in [k for k in D if k not in ("params", "keys")]:
    y = np.log(np.array(D[tn]["loss"]))
    out[tn] = {}
    for i, k in enumerate(KEYS):
        x = np.log(V[:, i]); S = first_order(x, y)
        null = np.array([first_order(rng.permutation(x), y) for _ in range(500)])
        bs = np.array([first_order(x[j], y[j]) for j in (rng.integers(0, N, N) for _ in range(1000))])
        b0 = null.mean()
        lo, hi = 2 * S - np.percentile(bs, 97.5) - b0, 2 * S - np.percentile(bs, 2.5) - b0
        out[tn][k] = dict(S_raw=S, S_bc=S - b0, ci=[max(lo, 0.0), max(hi, 0.0)], null95=float(np.percentile(null, 95)),
                          distinguishable=bool(S > np.percentile(null, 95)))
    print(tn, {k: (round(v["S_bc"], 3), [round(c, 3) for c in v["ci"]], "*" if v["distinguishable"] else "") for k, v in out[tn].items()})
json.dump(out, open("runs/v2/e10_ci.json", "w"), indent=1)
