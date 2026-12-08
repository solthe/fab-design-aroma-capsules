"""E27a analysis: pool chunks; per product: own bite (= E20), plug-in bite policy, oracle bite (ceiling),
best single fixed bite for everybody (chosen on these eaters: optimistic control).
Paired bootstrap over eaters (1000 resamples, seeds averaged as in e20_analyse), * = 95% CI excludes 0.
Writes runs/v2/e27/a_summary.json and runs/v2/figs/e27_rescore.png."""
import glob, json
import numpy as np

T = ("sequential", "lavender_first", "alternating")
PROD = ("recipe K5 (nominal)", "E13 B1", "E13 B3", "E13 B3x2")
SHORT = {"recipe K5 (nominal)": "5-coat recipe", "E13 B1": "E13 1 robust", "E13 B3": "E13 3 variants", "E13 B3x2": "E13b 3x2"}
rng = np.random.default_rng(0)


def load(tn):
    D = {}
    for f in sorted(glob.glob(f"runs/v2/e27/a_{tn[:3]}_*.json")):
        d = json.load(open(f))
        for name, seeds in d["products"].items():
            D.setdefault(name, [dict() for _ in seeds])
            for k, s in enumerate(seeds):
                D[name][k].update(s["eaters"])
    eat = sorted(D[PROD[0]][0], key=int)
    A = {}
    for name, ss in D.items():
        g = lambda f: np.array([[f(s[e]) for e in eat] for s in ss])
        a = dict(L_own=g(lambda e: e["own"]["L"]), pa_own=g(lambda e: min(e["own"]["fa"]) >= 50), pf_own=g(lambda e: min(e["own"]["ff"]) >= 50),
                 L_pol=g(lambda e: e["pol"]["L"]), pa_pol=g(lambda e: min(e["pol"]["fa"]) >= 50), pf_pol=g(lambda e: min(e["pol"]["ff"]) >= 50),
                 t_pol=g(lambda e: e["pol"]["t_choice"]),
                 Lg=np.array([[s[e]["grid"]["L"] for e in eat] for s in ss]),
                 pag=np.array([[np.min(s[e]["grid"]["fa"], 1) >= 50 for e in eat] for s in ss]),
                 pfg=np.array([[np.min(s[e]["grid"]["ff"], 1) >= 50 for e in eat] for s in ss]))
        o = np.argmin(a["Lg"], 2)                                   # oracle: loss-optimal grid bite
        tk = lambda X: np.take_along_axis(X, o[..., None], 2)[..., 0]
        a.update(L_orc=tk(a["Lg"]), pa_orc=tk(a["pag"]), pf_orc=tk(a["pfg"]))
        fb = np.argmax(a["pag"].mean(1), 1)                         # best fixed bite per seed (by pass share)
        a.update(L_fix=np.array([a["Lg"][k, :, fb[k]] for k in range(len(ss))]),
                 pa_fix=np.array([a["pag"][k, :, fb[k]] for k in range(len(ss))]),
                 pf_fix=np.array([a["pfg"][k, :, fb[k]] for k in range(len(ss))]), fix_bite=fb)
        A[name] = {k: (v.astype(float) if v.dtype == bool else v) for k, v in a.items()}
    return A, len(eat)


STAT = {"p50": lambda X: np.median(X, 1).mean(), "mean": lambda X: X.mean(), "pass": lambda X: X.mean(), "fda": lambda X: X.mean()}


def paired(X, Y, key, B):
    f = STAT[key]; d0 = f(X) - f(Y); ds = np.array([f(X[:, b]) - f(Y[:, b]) for b in B])
    return dict(diff=float(d0), lo=float(np.percentile(ds, 2.5)), hi=float(np.percentile(ds, 97.5)))


if __name__ == "__main__":
    out = {}
    for tn in T:
        A, n = load(tn)
        B = rng.integers(0, n, (1000, n))
        res = dict(n_eaters=n, products={}, diffs=[])
        for name in PROD:
            a = A[name]; r = {}
            for pol in ("own", "pol", "orc", "fix"):
                r[pol] = dict(p50=float(np.median(a[f"L_{pol}"], 1).mean()), p90=float(np.percentile(a[f"L_{pol}"], 90, 1).mean()),
                              pass_all=float(a[f"pa_{pol}"].mean()), pass_fda=float(a[f"pf_{pol}"].mean()))
            r["fix_bite_s"] = [float([1.5, 3, 5, 7.5, 10, 15, 20, 25][i]) for i in a["fix_bite"]]
            r["policy_bite_hist"] = {str(t): float((a["t_pol"] == t).mean()) for t in (1.5, 3, 5, 7.5, 10, 15, 20, 25)}
            res["products"][name] = r
            for key, (x, y) in {"pass": ("pa_pol", "pa_own"), "fda": ("pf_pol", "pf_own"), "p50": ("L_pol", "L_own"), "mean": ("L_pol", "L_own")}.items():
                res["diffs"].append(dict(a=name + " +policy", b=name, stat=key, **paired(a[x], a[y], key, B)))
            # personalisation vs one later bite for everybody (fixed bite chosen in-sample: favours "fix")
            for key, (x, y) in {"pass": ("pa_pol", "pa_fix"), "p50": ("L_pol", "L_fix")}.items():
                res["diffs"].append(dict(a=name + " +policy", b=name + " +fixed", stat=key, **paired(a[x], a[y], key, B)))
        # cross-product comparisons (criterion (b) preview): one capsule + bite vs the 6-variant chart
        for x, y in (("E13 B1", "E13 B3x2"), ("E13 B3", "E13 B3x2")):
            for key, (kx, ky) in {"pass": ("pa_pol", "pa_own"), "p50": ("L_pol", "L_own")}.items():
                X, Y = A[x][kx], A[y][ky]
                if X.shape == Y.shape:
                    res["diffs"].append(dict(a=x + " +policy", b=y, stat=key, **paired(X, Y, key, B)))
        out[tn] = res
        print("\n##", tn, n, "eaters   (p50 / pass all / pass FDA)")
        for name in PROD:
            r = res["products"][name]
            print(f"{SHORT[name]:16s}", "  ".join(f"{k}: {r[k]['p50']:.3f}/{100*r[k]['pass_all']:.0f}%/{100*r[k]['pass_fda']:.0f}%" for k in ("own", "pol", "fix", "orc")), "fixed bite", r["fix_bite_s"])
        for d in res["diffs"]:
            s = "*" if d["lo"] > 0 or d["hi"] < 0 else " "
            sc = 100 if d["stat"] in ("pass", "fda") else 1
            print(f"  {s} {d['a']:28s} - {d['b']:12s} {d['stat']:4s} {sc*d['diff']:+.3f} [{sc*d['lo']:+.3f},{sc*d['hi']:+.3f}]")
    json.dump(out, open("runs/v2/e27/a_summary.json", "w"), indent=1)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.3), sharey=True)
    cols = {"own": "#7f7f7f", "pol": "#1f77b4", "fix": "#ff7f0e", "orc": "#2ca02c"}
    lab = {"own": "own bite (E20)", "pol": "bite policy (measured rates, 15% execution error)", "fix": "best fixed bite for all (in-sample)", "orc": "oracle bite (true rates, ceiling)"}
    for ax, tn in zip(axs, T):
        for k, pol in enumerate(("own", "pol", "fix", "orc")):
            v = [100 * out[tn]["products"][p][pol]["pass_all"] for p in PROD]
            ax.bar(np.arange(len(PROD)) + 0.2 * (k - 1.5), v, 0.2, color=cols[pol], label=lab[pol])
        ax.set_xticks(range(len(PROD))); ax.set_xticklabels([SHORT[p] for p in PROD], rotation=20, fontsize=8)
        ax.set_title(tn); ax.grid(axis="y", alpha=0.3)
    axs[0].set_ylabel("f2 pass share, all points (%)")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, fontsize=8)
    fig.suptitle("E27a: the bite time as a control input on frozen products (256 fresh eaters, E20)")
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig("runs/v2/figs/e27_rescore.png", dpi=150)
