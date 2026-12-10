"""E28 analysis: commonality curve (pass share and median loss vs number of personalized outer coats j),
paired bootstrap against E13b 3x2 and E13 B1 on the same 256 fresh eaters (E20; seeds paired), and the
share of the single-design -> E13b pass gain captured. Writes runs/v2/e28/summary.json, runs/v2/figs/e28_commonality.png."""
import glob, json, os
import numpy as np

T = ("sequential", "lavender_first", "alternating")
J = (0, 1, 2, 3, 6)
rng = np.random.default_rng(0)


def e20(tn):
    D = {}
    for f in glob.glob(f"runs/v2/e20/{tn[:3]}_*.json"):
        for name, seeds in json.load(open(f)).items():
            if name not in ("E13 B1", "E13 B3x2"):
                continue
            D.setdefault(name, [dict(L={}, A={}, F={}) for _ in seeds])
            for k, s in enumerate(seeds):
                D[name][k]["L"].update(s["L"]); D[name][k]["A"].update(s["f2_all"]); D[name][k]["F"].update(s["f2_fda"])
    eat = [str(i) for i in range(256)]
    return {n: dict(L=np.array([[s["L"][e] for e in eat] for s in ss]), pa=np.array([[min(s["A"][e]) >= 50 for e in eat] for s in ss], float),
                    pf=np.array([[min(s["F"][e]) >= 50 for e in eat] for s in ss], float)) for n, ss in D.items()}


STAT = {"p50": lambda X: np.median(X, 1).mean(), "p90": lambda X: np.percentile(X, 90, 1).mean(), "pass": lambda X: X.mean(), "fda": lambda X: X.mean()}
KEY = {"p50": "L", "p90": "L", "pass": "pa", "fda": "pf"}

if __name__ == "__main__":
    B = rng.integers(0, 256, (1000, 256)); out = {}
    for tn in T:
        R = e20(tn); res = dict(rows={}, diffs=[])
        for j in J:
            fs = [f"runs/v2/e28/{tn[:3]}_j{j}_s{s}.json" for s in range(3)]
            fs = [f for f in fs if os.path.exists(f)]
            if not fs:
                continue
            rr = [json.load(open(f)) for f in fs]
            a = dict(L=np.array([r["test_losses"] for r in rr]), pa=np.array([np.min(r["f2_all"], 1) >= 50 for r in rr], float),
                     pf=np.array([np.min(r["f2_fda"], 1) >= 50 for r in rr], float))
            R[f"j{j}"] = a
            res["rows"][j] = dict(n_seeds=len(rr), **{k: float(STAT[k](a[KEY[k]])) for k in STAT}, train=float(np.mean([r["train_obj"] for r in rr])))
            for ref in ("E13 B3x2", "E13 B1"):
                seeds = [r["seed"] for r in rr]
                for k in STAT:
                    X, Y = a[KEY[k]], R[ref][KEY[k]][seeds]
                    d0 = STAT[k](X) - STAT[k](Y); ds = np.array([STAT[k](X[:, b]) - STAT[k](Y[:, b]) for b in B])
                    res["diffs"].append(dict(a=f"j{j}", b=ref, stat=k, diff=float(d0), lo=float(np.percentile(ds, 2.5)), hi=float(np.percentile(ds, 97.5))))
        for ref in ("E13 B1", "E13 B3x2"):
            res["rows"][ref] = {k: float(STAT[k](R[ref][KEY[k]])) for k in STAT}
        # captured share of the pass gain: (j - single) / (E13b - single); single = our j = 0 and E13 B1
        cap = {}
        for j in J:
            if j in res["rows"]:
                for single in (0, "E13 B1"):
                    s0 = res["rows"].get(single, {}).get("pass")
                    if s0 is not None:
                        g = res["rows"]["E13 B3x2"]["pass"] - s0
                        cap[f"j{j}_vs_{single}"] = float((res["rows"][j]["pass"] - s0) / g) if abs(g) > 1e-9 else None
        res["captured"] = cap
        out[tn] = res
        print("\n##", tn)
        for k, r in res["rows"].items():
            print(f"  {str(k):9s} p50 {r['p50']:.4f} p90 {r['p90']:.4f} pass {100*r['pass']:.1f}% fda {100*r['fda']:.1f}%", f"seeds {r.get('n_seeds','')}")
        for d in res["diffs"]:
            s = "*" if d["lo"] > 0 or d["hi"] < 0 else " "; sc = 100 if d["stat"] in ("pass", "fda") else 1
            print(f"  {s} {d['a']:4s} - {d['b']:9s} {d['stat']:4s} {sc*d['diff']:+.3f} [{sc*d['lo']:+.3f},{sc*d['hi']:+.3f}]")
        print("  captured:", {k: (round(v, 2) if v is not None else None) for k, v in cap.items()})
    json.dump(out, open("runs/v2/e28/summary.json", "w"), indent=1, default=str)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    cols = dict(sequential="#1f77b4", lavender_first="#9467bd", alternating="#2ca02c")
    for tn in T:
        rows = out[tn]["rows"]; js = [j for j in J if j in rows]
        for ax, k, sc in ((axs[0], "pass", 100), (axs[1], "p50", 1)):
            ax.plot(js, [sc * rows[j][k] for j in js], "o-", color=cols[tn], label=tn)
            ax.axhline(sc * rows["E13 B3x2"][k], color=cols[tn], ls="--", lw=1)
            ax.axhline(sc * rows["E13 B1"][k], color=cols[tn], ls=":", lw=1)
    axs[0].set_ylabel("f2 pass share, all points (%)"); axs[1].set_ylabel("median loss")
    for ax in axs:
        ax.set_xlabel("personalized outer coats j (of 6)"); ax.set_xticks(J); ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8, title="dashed: E13b 3x2; dotted: E13 one robust", title_fontsize=7)
    fig.suptitle("E28: shared core + j personalized outer coats (6 variants, 256 fresh eaters)")
    fig.tight_layout(); fig.savefig("runs/v2/figs/e28_commonality.png", dpi=150)
