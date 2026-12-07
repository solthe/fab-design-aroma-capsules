"""E20 analysis: pool the chunks, bootstrap over eaters (2000 resamples; seeds kept, averaged)."""
import json, glob, numpy as np
T = ["sequential", "lavender_first", "burst_then_sustain", "alternating"]
rng = np.random.default_rng(0); NB = 2000
res = {}
for tn in T:
    D = {}
    for f in glob.glob(f"runs/v2/e20/{tn[:3]}_*.json"):
        for name, seeds in json.load(open(f)).items():
            D.setdefault(name, [dict(L={}, A={}, F={}) for _ in seeds])
            for k, s in enumerate(seeds):
                D[name][k]["L"].update(s["L"]); D[name][k]["A"].update(s["f2_all"]); D[name][k]["F"].update(s["f2_fda"])
    eat = sorted(D[next(iter(D))][0]["L"], key=int); n = len(eat)
    arr = {name: dict(L=np.array([[s["L"][e] for e in eat] for s in ss]),
                      pa=np.array([[min(s["A"][e]) >= 50 for e in eat] for s in ss], float),
                      pf=np.array([[min(s["F"][e]) >= 50 for e in eat] for s in ss], float)) for name, ss in D.items()}
    B = rng.integers(0, n, (NB, n))
    out = {}
    for name, a in arr.items():
        st = lambda L, pa, pf: (np.median(L, 1).mean(), np.percentile(L, 90, 1).mean(), pa.mean(), pf.mean())
        pt = st(a["L"], a["pa"], a["pf"])
        bs = np.array([st(a["L"][:, b], a["pa"][:, b], a["pf"][:, b]) for b in B[:500]])
        lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
        out[name] = dict(n_seeds=len(a["L"]), p50=pt[0], p90=pt[1], pass_all=pt[2], pass_fda=pt[3],
                         ci_lo=lo.tolist(), ci_hi=hi.tolist())
    # paired differences (same eaters, seeds averaged)
    def diff(x, y, key):
        if x not in arr or y not in arr: return None
        f = {"pass": lambda a, b: a["pa"][:, b].mean() , "p50": lambda a, b: np.median(a["L"][:, b], 1).mean(),
             "p90": lambda a, b: np.percentile(a["L"][:, b], 90, 1).mean()}[key]
        full = np.arange(n); d0 = f(arr[x], full) - f(arr[y], full)
        ds = np.array([f(arr[x], b) - f(arr[y], b) for b in B[:1000]])
        return dict(a=x, b=y, stat=key, diff=float(d0), lo=float(np.percentile(ds, 2.5)), hi=float(np.percentile(ds, 97.5)))
    pairs = [(a, b, k) for a, b in [("E13 B3", "E13 B1"), ("E13 B4", "E13 B1"), ("E13 B3x2", "E13 B3"), ("E13 B3a", "E13 B3"),
                                    ("E9 f2pass", "E9 lossrobust"), ("E9 lossrobust", "E9 lossnominal"), ("E13 B1", "recipe K5 (nominal)")]
             for k in ("p50", "p90", "pass")]
    res[tn] = dict(n_eaters=n, products=out, diffs=[d for d in (diff(*p) for p in pairs) if d])
json.dump(res, open("runs/v2/e20_fresh_summary.json", "w"), indent=1)
for tn in T:
    print("\n##", tn, res[tn]["n_eaters"], "eaters")
    for name, o in res[tn]["products"].items():
        print(f"{name:22s} seeds {o['n_seeds']} p50 {o['p50']:.3f} [{o['ci_lo'][0]:.3f},{o['ci_hi'][0]:.3f}] p90 {o['p90']:.3f} [{o['ci_lo'][1]:.3f},{o['ci_hi'][1]:.3f}] pass {o['pass_all']:.2f} [{o['ci_lo'][2]:.2f},{o['ci_hi'][2]:.2f}] fda {o['pass_fda']:.2f} [{o['ci_lo'][3]:.2f},{o['ci_hi'][3]:.2f}]")
    for d in res[tn]["diffs"]:
        sig = "*" if d["lo"] > 0 or d["hi"] < 0 else " "
        print(f"  {sig} {d['a']} - {d['b']} {d['stat']}: {d['diff']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}]")
