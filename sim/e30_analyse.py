"""E30b analysis: the E20 statistics on the exact-solver fresh-eater results, plus old-vs-exact.

Exactly e20_analyse.py's estimators: per product, median / p90 loss (per seed, averaged over seeds), pass
share (all points, FDA rule) pooled over seeds; percentile bootstrap over eaters (rng 0, 500 resamples for
the CIs, 1000 for paired differences on the same eaters). Extra paired comparisons: H6 (B3x2 against B4/B2/B1),
and every re-optimized product against the same old (aroma_sim) design scored with exact physics ("old| ...").
Writes runs/v2/e30/fresh_summary.json and runs/v2/e30/eaters/old_vs_exact.md; prints the tables."""
import json, glob, numpy as np
T = ["sequential", "lavender_first", "burst_then_sustain", "alternating"]
rng = np.random.default_rng(0); NB = 2000
OLD = json.load(open("runs/v2/e20_fresh_summary.json"))
res = {}
for tn in T:
    D = {}
    for f in glob.glob(f"runs/v2/e30/eaters/fresh/{tn[:3]}.json"):
        for name, seeds in json.load(open(f)).items():
            D.setdefault(name, [dict(L={}, A={}, F={}) for _ in seeds])
            for k, s in enumerate(seeds):
                D[name][k]["L"].update(s["L"]); D[name][k]["A"].update(s["f2_all"]); D[name][k]["F"].update(s["f2_fda"])
    if not D: continue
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
                         ci_lo=lo.tolist(), ci_hi=hi.tolist(),
                         pass_seeds=a["pa"].mean(1).tolist(), p50_seeds=np.median(a["L"], 1).tolist())

    def diff(x, y, key):
        if x not in arr or y not in arr: return None
        f = {"pass": lambda a, b: a["pa"][:, b].mean(), "p50": lambda a, b: np.median(a["L"][:, b], 1).mean(),
             "p90": lambda a, b: np.percentile(a["L"][:, b], 90, 1).mean()}[key]
        full = np.arange(n); d0 = f(arr[x], full) - f(arr[y], full)
        ds = np.array([f(arr[x], b) - f(arr[y], b) for b in B[:1000]])
        return dict(a=x, b=y, stat=key, diff=float(d0), lo=float(np.percentile(ds, 2.5)), hi=float(np.percentile(ds, 97.5)))
    base_pairs = [("E13 B3", "E13 B1"), ("E13 B4", "E13 B1"), ("E13 B3x2", "E13 B3"), ("E13 B3a", "E13 B3"),
                  ("E9 f2pass", "E9 lossrobust"), ("E9 lossrobust", "E9 lossnominal"), ("E13 B1", "recipe K5 (nominal)")]
    extra = [("E13 B2", "E13 B1"), ("E13 B3x2", "E13 B4"), ("E13 B3x2", "E13 B2"), ("E13 B3x2", "E13 B1"),
             ("E9 lossrobust", "recipe K5 (nominal)"), ("E22 lloyd3", "E13 B3"), ("E22 lloyd3std", "E13 B4"), ("E13 B3x2", "E22 lloyd3std")]
    reopt = [(k, "old| " + k) for k in arr if not k.startswith("old| ") and "old| " + k in arr]
    pairs = [(a, b, k) for a, b in base_pairs + extra + reopt for k in ("p50", "p90", "pass")]
    res[tn] = dict(n_eaters=n, products=out, diffs=[d for d in (diff(*p) for p in pairs) if d])

# old (E20, aroma_sim designs and physics) vs exact (E30b, re-optimized and scored exactly)
ove = {}
for tn in res:
    ove[tn] = {}
    for name, o in res[tn]["products"].items():
        if name.startswith("old| "): continue
        old = OLD.get(tn, {}).get("products", {}).get(name)
        if name.startswith("E22 "):
            rr = [json.load(open(f)) for f in glob.glob(f"runs/v2/e22/{tn[:3]}_{name[4:]}_s*.json")]
            if rr: old = dict(p50=float(np.mean([r["test_p50"] for r in rr])), pass_all=float(np.mean([r["pass_all"] for r in rr])),
                              pass_fda=float(np.mean([r["pass_fda"] for r in rr])), p90=float(np.mean([r["test_p90"] for r in rr])))
        rs = res[tn]["products"].get("old| " + name)
        ove[tn][name] = dict(old_p50=old and old["p50"], old_pass=old and old["pass_all"], old_fda=old and old["pass_fda"],
                             olddesign_exact_p50=rs and rs["p50"], olddesign_exact_pass=rs and rs["pass_all"],
                             exact_p50=o["p50"], exact_pass=o["pass_all"], exact_fda=o["pass_fda"],
                             exact_pass_ci=[o["ci_lo"][2], o["ci_hi"][2]], exact_p90=o["p90"], old_p90=old and old["p90"])
    od = {(d["a"], d["b"], d["stat"]): d for d in OLD.get(tn, {}).get("diffs", [])}
    for d in res[tn]["diffs"]:
        o = od.get((d["a"], d["b"], d["stat"]))
        if o: d["old"] = dict(diff=o["diff"], lo=o["lo"], hi=o["hi"])
res["old_vs_exact"] = ove
json.dump(res, open("runs/v2/e30/fresh_summary.json", "w"), indent=1)

f = lambda v, p=False: "–" if v is None else (f"{100 * v:.0f}%" if p else f"{v:.3f}")
lines = ["| target | product | old: p50 / pass (E20) | old design, exact physics: p50 / pass | re-optimized exact: p50 / pass [95% CI] / FDA |",
         "|---|---|---|---|---|"]
for tn in ove:
    for name, r in ove[tn].items():
        lines.append(f"| {tn} | {name} | {f(r['old_p50'])} / {f(r['old_pass'], 1)} | {f(r['olddesign_exact_p50'])} / {f(r['olddesign_exact_pass'], 1)} | "
                     f"{f(r['exact_p50'])} / {f(r['exact_pass'], 1)} [{100 * r['exact_pass_ci'][0]:.0f}-{100 * r['exact_pass_ci'][1]:.0f}] / {f(r['exact_fda'], 1)} |")
lines += ["", "| target | comparison | stat | exact diff [95% CI] | old diff [95% CI] |", "|---|---|---|---|---|"]
for tn in ove:
    for d in res[tn]["diffs"]:
        sig = "*" if d["lo"] > 0 or d["hi"] < 0 else ""
        o = d.get("old"); os_ = "" if not o else f"{o['diff']:+.3f} [{o['lo']:+.3f},{o['hi']:+.3f}]{'*' if o['lo'] > 0 or o['hi'] < 0 else ''}"
        lines.append(f"| {tn} | {d['a']} - {d['b']} | {d['stat']} | {d['diff']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}]{sig} | {os_} |")
open("runs/v2/e30/eaters/old_vs_exact.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
