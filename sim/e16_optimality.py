"""E16: how far is cmaes_bl from the optimum of the coat design space?

For K coats there are 3^K material sequences (outer -> inner). For EVERY sequence we search the K-1
thickness logits with the exact aroma QP inside (same evaluator as cmaes_bl, bilevel.make_vec_eval_bl):
  stage 1  Sobol scan, N1 thickness vectors per sequence (all 3^K sequences)
  stage 2  local CMA-ES on the thicknesses only (lock-step batched), for the TOP sequences of
           stage 1: 4 starts each (best stage-1 points), sigma 0.08, G generations of 12
No pruning of sequences with equal neighbours: two adjacent coats of the same material may carry
different aroma doses, so they are distinct designs.
Baseline: cmaes_bl (3500 designs, IPOP restarts), 5 seeds, same evaluator and t_min.
All final designs rescored like the benchmark: params_of -> pr.sim_j -> metrics_from_out.
"""
import argparse, itertools, json, time
import numpy as np, jax.numpy as jnp
from scipy.stats import qmc
import cma
import common as Cm, bilevel as BL, bench as Bn, designspaces as DS

MATS = ("isomalt", "gelatin", "cocoa_butter")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="sequential")
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--tmin", type=float, default=0.3)
    ap.add_argument("--N1", type=int, default=256)
    ap.add_argument("--top", type=int, default=32)
    ap.add_argument("--G", type=int, default=40)
    a = ap.parse_args()
    K, tn = a.K, a.target
    pr = Cm.Problem(tn, Cm.lit_fast(filter_radius=0.0))
    fb, params_of = BL.make_vec_eval_bl(pr, K, t_min=a.tmin)
    BS = 256

    def ev(X):
        X = np.clip(np.asarray(X, np.float32), 0, 1); out = []
        for i in range(0, len(X), BS):
            xb = X[i:i + BS]; pad = BS - len(xb)
            if pad:
                xb = np.concatenate([xb, np.repeat(xb[-1:], pad, 0)])
            out.append(np.asarray(fb(jnp.asarray(xb))[0])[:BS - pad])
        return np.concatenate(out).astype(np.float64)

    def rescore(x):
        p, th, m = params_of(x)
        met = Bn.metrics_from_out(pr, pr.sim_j(p)); met.pop("C")
        return met, DS.describe_shells(th, 6.0, t_min=a.tmin, masses=np.asarray(m))

    def onehot(seq):
        z = np.zeros((K, 3), np.float32); z[np.arange(K), seq] = 1.0
        return z.ravel()

    t0 = time.time()
    res = dict(target=tn, K=K, t_min=a.tmin, N1=a.N1, top=a.top, G=a.G)
    # ---------------- baseline: cmaes_bl, 5 seeds
    base = []
    for s in range(5):
        e = Bn.VecEvalBL.__new__(Bn.VecEvalBL)
        e.prob, e.K, e.n, e.hist, e.d = pr, K, 0, [], (K - 1) + 3 * K
        e.fb, e.params_of = fb, params_of
        x = Bn.m_cmaes(e, 3500, s)
        met, desc = rescore(x)
        base.append(dict(seed=s, qp_loss=float(ev(x[None])[0]), loss=met["loss"], f2=met["f2"],
                         seq=[MATS[i] for i in np.argmax(x[K - 1:].reshape(K, 3), 1)], design=desc))
        print("cmaes_bl seed", s, round(met["loss"], 4), base[-1]["seq"], flush=True)
    res["cmaes_bl"] = base
    t_base = time.time() - t0
    # ---------------- stage 1: every material sequence, Sobol thicknesses
    seqs = list(itertools.product(range(3), repeat=K))
    T = qmc.Sobol(K - 1, scramble=True, seed=0).random(a.N1).astype(np.float32)
    best1 = np.zeros(len(seqs)); keep = []
    for j0 in range(0, len(seqs), 16):
        chunk = seqs[j0:j0 + 16]
        X = np.concatenate([np.concatenate([T, np.repeat(onehot(s)[None], a.N1, 0)], 1) for s in chunk])
        L = ev(X).reshape(len(chunk), a.N1)
        for i, s in enumerate(chunk):
            o = np.argsort(L[i])[:4]
            best1[j0 + i] = L[i, o[0]]; keep.append(T[o])
    n1 = len(seqs) * a.N1
    print(f"stage 1 done: {n1} designs, {time.time() - t0:.0f}s, best {best1.min():.4f}", flush=True)
    # ---------------- stage 2: lock-step CMA-ES on thicknesses for the top sequences
    order = np.argsort(best1)[:a.top]
    ess = []
    for j in order:
        for st in keep[j]:
            ess.append((j, cma.CMAEvolutionStrategy(st.astype(float), 0.08, dict(bounds=[0, 1], popsize=12, verbose=-9,
                                                                                   seed=int(1 + len(ess))))))
    bestx = {j: (np.inf, None) for j in order}
    n2 = 0
    for g in range(a.G):
        asks = [es.ask() for _, es in ess]
        X = np.concatenate([np.concatenate([np.asarray(A), np.repeat(onehot(seqs[j])[None], len(A), 0)], 1)
                            for (j, _), A in zip(ess, asks)])
        L = ev(X); n2 += len(X); k = 0
        for (j, es), A in zip(ess, asks):
            l = L[k:k + len(A)]; k += len(A)
            es.tell(A, l.tolist())
            i = int(np.argmin(l))
            if l[i] < bestx[j][0]:
                bestx[j] = (float(l[i]), np.concatenate([np.clip(A[i], 0, 1), onehot(seqs[j])]))
    print(f"stage 2 done: {n2} designs, {time.time() - t0:.0f}s", flush=True)
    # ---------------- rescore stage-2 winners (top 12 by QP loss)
    cand = sorted(bestx.items(), key=lambda kv: kv[1][0])[:12]
    enum = []
    for j, (lq, x) in cand:
        met, desc = rescore(x)
        enum.append(dict(seq=[MATS[i] for i in seqs[j]], qp_loss=lq, stage1=float(best1[j]), loss=met["loss"],
                         f2=met["f2"], design=desc))
    enum.sort(key=lambda r: r["loss"])
    res.update(enumerated=enum, stage1_best_by_seq={"".join("igc"[i] for i in seqs[j]): float(best1[j])
                                                     for j in np.argsort(best1)[:40]},
               n_designs_enum=n1 + n2, wall_s=time.time() - t0, wall_base_s=t_base)
    bl = np.array([b["loss"] for b in base])
    res["summary"] = dict(enum_best=enum[0]["loss"], cmaes_best=float(bl.min()), cmaes_median=float(np.median(bl)),
                          gap_best_pct=100 * (bl.min() - enum[0]["loss"]) / enum[0]["loss"],
                          gap_median_pct=100 * (np.median(bl) - enum[0]["loss"]) / enum[0]["loss"])
    print(json.dumps(res["summary"]), flush=True)
    json.dump(res, open(f"runs/v2/e16_{tn[:3]}_K{K}_t{a.tmin}.json", "w"), indent=1)


def report():
    """Gap table (markdown) + figure figs/e16_gap.png from the 16 result files."""
    import glob, matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows = []
    for f in sorted(glob.glob("runs/v2/e16_*_K*_t*.json")):
        d = json.load(open(f)); s = d["summary"]; bl = np.array([b["loss"] for b in d["cmaes_bl"]])
        best_seq = "".join(m[0].upper() for m in d["enumerated"][0]["seq"])
        cma_seq = "".join(m[0].upper() for m in d["cmaes_bl"][int(np.argmin(bl))]["seq"])
        rows.append(dict(target=d["target"], K=d["K"], t_min=d["t_min"], enum=s["enum_best"], cbest=float(bl.min()),
                         cmed=float(np.median(bl)), cmax=float(bl.max()), gb=s["gap_best_pct"], gm=s["gap_median_pct"],
                         spread=float(bl.max() - bl.min()), eseq=best_seq, cseq=cma_seq,
                         ef2=d["enumerated"][0]["f2"], n=d["n_designs_enum"]))
    print("| target | K | t_min | enumerated best | cmaes_bl best / median / worst (5 seeds) | gap best / median | seed spread | enum sequence | cmaes_bl sequence |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['target']} | {r['K']} | {r['t_min']} | {r['enum']:.4f} | {r['cbest']:.4f} / {r['cmed']:.4f} / {r['cmax']:.4f} | "
              f"{r['gb']:+.1f}% / {r['gm']:+.1f}% | {r['spread']:.4f} | {r['eseq']} | {r['cseq']} |")
    json.dump(rows, open("runs/v2/e16_summary.json", "w"), indent=1)
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.6), sharey=False)
    for ax, tn in zip(axs, ("sequential", "lavender_first", "burst_then_sustain", "alternating")):
        R = [r for r in rows if r["target"] == tn]
        lab = [f"K{r['K']}\n{r['t_min']}" for r in R]; x = np.arange(len(R))
        ax.bar(x - 0.2, [r["enum"] for r in R], 0.4, color="#f47230", label="enumeration")
        ax.bar(x + 0.2, [r["cmed"] for r in R], 0.4, color="#9a9a9a", label="cmaes_bl median")
        ax.errorbar(x + 0.2, [r["cmed"] for r in R], yerr=[[r["cmed"] - r["cbest"] for r in R], [r["cmax"] - r["cmed"] for r in R]],
                    fmt="none", ecolor="k", capsize=3, lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=8); ax.set_title(tn, fontsize=9, loc="left")
    axs[0].set_ylabel("rescored loss"); axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle("E16: enumeration of all material sequences vs cmaes_bl (bars: median, whiskers: best-worst of 5 seeds)", x=0.01, ha="left", fontsize=10)
    plt.tight_layout(); plt.savefig("runs/v2/figs/e16_gap.png", dpi=120)


if __name__ == "__main__":
    import sys
    if "--report" in sys.argv:
        report(); sys.exit()
    main()
