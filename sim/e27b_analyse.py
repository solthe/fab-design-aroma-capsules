"""E27b analysis: co-designed capsule(s) + bite policy vs frozen products, on the same 256 fresh eaters,
same calibration noise and same execution errors (E27a). Seeds paired (E27b seed s starts from E13 seed s).
Pre-registered criteria (IDEAS_cross_field.md, D1):
  success if ONE co-designed capsule + policy reaches the pass share of the E13b 3x2 chart (own bite),
  or if a chart + bite beats the chart by >= 5 points (paired bootstrap CI excludes 0);
  failure if E27a gained < 2 points AND (b) does not beat E13b.
Writes runs/v2/e27/b_summary.json and runs/v2/figs/e27_codesign.png."""
import json, os
import numpy as np
import e27a_analyse as EA

T = ("sequential", "lavender_first", "alternating")
rng = np.random.default_rng(1)
STAT = {"pass": lambda X: X.mean(), "fda": lambda X: X.mean(), "p50": lambda X: np.median(X, 1).mean(), "p90": lambda X: np.percentile(X, 90, 1).mean()}


def bootd(X, Y, k, B):
    f = STAT[k]; d0 = f(X) - f(Y); ds = np.array([f(X[:, b]) - f(Y[:, b]) for b in B])
    return dict(diff=float(d0), lo=float(np.percentile(ds, 2.5)), hi=float(np.percentile(ds, 97.5)))


if __name__ == "__main__":
    out = {}
    for tn in T:
        A, n = EA.load(tn)
        Bs = rng.integers(0, n, (1000, n))
        arr = {}
        for Bv in (1, 3):
            rr = [(s, json.load(open(f))) for s in range(3) if os.path.exists(f := f"runs/v2/e27/b_{tn[:3]}_B{Bv}_s{s}.json")]
            if not rr:
                continue
            seeds = [s for s, _ in rr]
            for k in ("pol", "own"):
                arr[f"co B{Bv} {k}"] = dict(seeds=seeds, L=np.array([r[k]["L"] for _, r in rr]),
                                           pa=np.array([np.min(r[k]["f2_all"], 1) >= 50 for _, r in rr], float),
                                           pf=np.array([np.min(r[k]["f2_fda"], 1) >= 50 for _, r in rr], float))
        if not arr:
            continue
        ref = lambda name, kind, seeds: dict(L=A[name][f"L_{kind}"][seeds], pa=A[name][f"pa_{kind}"][seeds], pf=A[name][f"pf_{kind}"][seeds])
        rows, diffs = {}, []
        for key, a in arr.items():
            rows[key] = {k: float(STAT[k](a[{"pass": "pa", "fda": "pf"}.get(k, "L")])) for k in STAT} | dict(n_seeds=len(a["seeds"]))
        comps = []
        for Bv, fro in ((1, "E13 B1"), (3, "E13 B3")):
            k = f"co B{Bv} pol"
            if k in arr:
                s = arr[k]["seeds"]
                comps += [(k, arr[k], "E13 B3x2 own", ref("E13 B3x2", "own", s)),
                          (k, arr[k], f"{fro} own", ref(fro, "own", s)),
                          (k, arr[k], f"{fro} +policy (E27a)", ref(fro, "pol", s)),
                          (k, arr[k], "E13 B3x2 +policy (E27a)", ref("E13 B3x2", "pol", s))]
        for an, a, bn, b in comps:
            for st in ("pass", "fda", "p50"):
                kk = {"pass": "pa", "fda": "pf"}.get(st, "L")
                diffs.append(dict(a=an, b=bn, stat=st, **bootd(a[kk], b[kk], st, Bs)))
        out[tn] = dict(rows=rows, diffs=diffs)
        print("\n##", tn)
        for k, r in rows.items():
            print(f"  {k:12s} p50 {r['p50']:.4f} pass {100*r['pass']:.1f}% fda {100*r['fda']:.1f}% seeds {r['n_seeds']}")
        for d in diffs:
            s = "*" if d["lo"] > 0 or d["hi"] < 0 else " "; sc = 100 if d["stat"] in ("pass", "fda") else 1
            print(f"  {s} {d['a']:10s} - {d['b']:24s} {d['stat']:4s} {sc*d['diff']:+.3f} [{sc*d['lo']:+.3f},{sc*d['hi']:+.3f}]")
    json.dump(out, open("runs/v2/e27/b_summary.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    S = json.load(open("runs/v2/e27/a_summary.json"))
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, tn in zip(axs, T):
        P = S[tn]["products"]
        bars = [("E13 1 robust\nown bite", 100 * P["E13 B1"]["own"]["pass_all"], "#bbbbbb"),
                ("E13 1 robust\n+policy", 100 * P["E13 B1"]["pol"]["pass_all"], "#9ecae1"),
                ("co-designed 1\n+policy", 100 * out.get(tn, {}).get("rows", {}).get("co B1 pol", {}).get("pass", np.nan), "#1f77b4"),
                ("E13 3 var.\n+policy", 100 * P["E13 B3"]["pol"]["pass_all"], "#fdae6b"),
                ("co-designed 3\n+policy", 100 * out.get(tn, {}).get("rows", {}).get("co B3 pol", {}).get("pass", np.nan), "#e6550d"),
                ("E13b 3x2\nown bite", 100 * P["E13 B3x2"]["own"]["pass_all"], "#555555")]
        ax.bar(range(len(bars)), [b[1] for b in bars], color=[b[2] for b in bars])
        ax.set_xticks(range(len(bars))); ax.set_xticklabels([b[0] for b in bars], fontsize=7)
        ax.axhline(100 * P["E13 B3x2"]["own"]["pass_all"], color="k", ls="--", lw=1); ax.set_title(tn); ax.grid(axis="y", alpha=0.3)
    axs[0].set_ylabel("f2 pass share, all points (%)")
    fig.suptitle("E27b: capsule co-designed with the bite policy vs frozen products (dashed: the 6-variant chart E13b)")
    fig.tight_layout(); fig.savefig("runs/v2/figs/e27_codesign.png", dpi=150)
