"""E22 analysis: jointly optimised size charts vs the fixed-band charts of E13/E13b on the SAME 256 fresh
eaters and calibration noise (E20). Paired bootstrap over eaters (seeds paired: E22 seed s was
warm-started from E13 B3 seed s), 1000 resamples. Loss statistics only (E22 stores per-eater losses;
pass shares are reported as point values)."""
import json, glob, numpy as np
rng = np.random.default_rng(0)
out = {}
for tn in ("sequential", "lavender_first", "alternating"):
    t3 = tn[:3]
    E20 = {}
    for f in glob.glob(f"runs/v2/e20/{t3}_*.json"):
        for name, seeds in json.load(open(f)).items():
            E20.setdefault(name, [dict() for _ in seeds])
            for k, s in enumerate(seeds):
                E20[name][k].update(s["L"])
    eat = sorted(E20["E13 B3"][0], key=int)
    ref = {n: np.array([[E20[n][k][e] for e in eat] for k in range(3)]) for n in ("E13 B3", "E13 B4", "E13 B3x2")}
    e22 = {m: np.array([json.load(open(f"runs/v2/e22/{t3}_{m}_s{s}.json"))["test_losses"] for s in range(3)])
           for m in ("lloyd3", "lloyd3std")}
    stat = {"p50": lambda X: np.median(X, 1).mean(), "p90": lambda X: np.percentile(X, 90, 1).mean(), "mean": lambda X: X.mean()}
    B = rng.integers(0, len(eat), (1000, len(eat)))
    res = []
    for a, b in (("lloyd3", "E13 B3"), ("lloyd3std", "E13 B4"), ("lloyd3std", "E13 B3x2")):
        A, R = e22[a], ref[b]
        for k, f in stat.items():
            d0 = f(A) - f(R); ds = np.array([f(A[:, i]) - f(R[:, i]) for i in B])
            res.append(dict(a=a, b=b, stat=k, diff=float(d0), lo=float(np.percentile(ds, 2.5)), hi=float(np.percentile(ds, 97.5))))
    out[tn] = res
    print("##", tn)
    for r in res:
        print(f"  {'*' if r['lo'] > 0 or r['hi'] < 0 else ' '} {r['a']:9s} - {r['b']:8s} {r['stat']:4s} {r['diff']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}]")
json.dump(out, open("runs/v2/e22_summary.json", "w"), indent=1)
