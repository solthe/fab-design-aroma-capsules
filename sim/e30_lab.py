"""E30b step 4 (E11 redone): measure what matters, in a virtual lab, on the EXACT solver.

Same protocol as e11_measure.run: hidden truth theta* from rng 9000 + truth_id (log-uniform over the
ranges), one experiment reads one parameter with 10% log-normal error, the measured parameters are narrowed
(posterior_draws, 8 draws, rng 100 truth_id + k), the capsule is redesigned (kind lossrobust, 6 coats, t_min 0.3,
budget 800, seed truth_id) and tested AT the truth. Plans: none, top-k by sensitivity, k random (same
permutation as E11), all; k in {1, 2, 4}. The only changes: exact solver for design and test, and the
sensitivity order comes from the exact E10 redo (runs/v2/e30/eaters/sobol.json, bias-corrected index of
the design named by --order_from).
Usage: python e30_lab.py TARGET TRUTH [ORDER_FROM]    -> runs/v2/e30/eaters/lab/{t3}_{truth}.json
       python e30_lab.py analyse                     -> paired one-sided Wilcoxon + Holm, lab_summary.json"""
import glob, json, os, sys, time
import numpy as np
import robust as RB, e11_measure as E11, e30_lib as L

KEYS = E11.KEYS; KS = [1, 2, 4]; BUDGET = 800


def run(tn, tid, order_from):
    rng_t = np.random.default_rng(9000 + tid)
    lo = np.log([RB.RANGES[k][0] for k in KEYS]); hi = np.log([RB.RANGES[k][1] for k in KEYS])
    truth = np.exp(rng_t.uniform(lo, hi))
    meas = truth * np.exp(E11.SIG * rng_t.standard_normal(len(KEYS)))
    S = json.load(open("runs/v2/e30/eaters/sobol.json"))[tn][order_from]["S"]
    order_sens = sorted(range(len(KEYS)), key=lambda i: -S[KEYS[i]]["S_bc"])
    order_rand = list(rng_t.permutation(len(KEYS)))
    cfg_true = E11.cfg_from(truth)
    rows = []
    for pol, k in [("none", 0)] + [(p, k) for k in KS for p in ("sensitivity", "random")] + [("all", len(KEYS))]:
        order = order_sens if pol in ("sensitivity", "all", "none") else order_rand
        measured = {i: meas[i] for i in order[:k]}
        draws = E11.posterior_draws(measured, 8, np.random.default_rng(100 * tid + k))
        t0 = time.time()
        desc, jt = L.design_shells(tn, "lossrobust", seed=tid, budget=BUDGET, t_min=0.3, cfgs=[E11.cfg_from(v) for v in draws])
        l, f, _, _ = L.score(desc, tn, [cfg_true])
        rows.append(dict(target=tn, truth=tid, policy=pol, k=k, measured=[KEYS[i] for i in order[:k]], order_from=order_from,
                         loss_at_truth=float(l[0]), f2_at_truth=f[0].tolist(), passed=bool((f[0] >= 50).all()),
                         wall_s=time.time() - t0, design=desc))
        print(json.dumps({a: b for a, b in rows[-1].items() if a != "design"}), flush=True)
    os.makedirs("runs/v2/e30/eaters/lab", exist_ok=True)
    json.dump(rows, open(f"runs/v2/e30/eaters/lab/{tn[:3]}_{tid}.json", "w"), indent=1)


def analyse():
    from scipy.stats import wilcoxon
    out = dict(table={}, tests=[])
    for t3 in ("seq", "lav"):
        rows = [r for f in glob.glob(f"runs/v2/e30/eaters/lab/{t3}_*.json") for r in json.load(open(f))]
        if not rows: continue
        tab = {}
        for r in rows:
            tab.setdefault(f"{r['policy']} k{r['k']}", []).append(r)
        out["table"][t3] = {p: dict(n=len(v), median_loss=float(np.median([r["loss_at_truth"] for r in v])),
                                    mean_loss=float(np.mean([r["loss_at_truth"] for r in v])),
                                    pass_share=float(np.mean([r["passed"] for r in v]))) for p, v in tab.items()}
        for k in KS:
            a = {r["truth"]: r["loss_at_truth"] for r in tab.get(f"sensitivity k{k}", [])}
            b = {r["truth"]: r["loss_at_truth"] for r in tab.get(f"random k{k}", [])}
            ids = sorted(set(a) & set(b)); d = np.array([a[i] - b[i] for i in ids])
            p = float(wilcoxon(d, alternative="less").pvalue) if len(d) and np.any(d != 0) else 1.0
            out["tests"].append(dict(target=t3, k=k, n=len(ids), share_targeted_better=float(np.mean(d < 0)), p=p))
    ps = np.array([t["p"] for t in out["tests"]]); o = np.argsort(ps); m = len(ps); adj = np.zeros(m); run_max = 0
    for r, i in enumerate(o):
        run_max = max(run_max, min(1.0, (m - r) * ps[i])); adj[i] = run_max
    for t, a in zip(out["tests"], adj): t["p_holm"] = float(a)
    json.dump(out, open("runs/v2/e30/eaters/lab_summary.json", "w"), indent=1)
    for t3, tab in out["table"].items():
        print("##", t3)
        for p, v in sorted(tab.items(), key=lambda kv: (int(kv[0].split("k")[-1]), kv[0])):
            print(f"  {p:16s} n {v['n']:2d} median {v['median_loss']:.3f} mean {v['mean_loss']:.3f} pass {v['pass_share']:.2f}")
    for t in out["tests"]:
        print(t)


if __name__ == "__main__":
    if sys.argv[1] == "analyse":
        analyse()
    else:
        run(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "exact recipe K5")
