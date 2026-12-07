"""Figures for the v2 experiments -> runs/v2/figs/*.png (palette validated with the dataviz checker:
lime #008a17, lavender #6a4ce2, our method #f47230, everything else gray)."""
import json, glob, os, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LIME, LAV, OURS, GRAY, INK, INK2 = "#008a17", "#6a4ce2", "#f47230", "#9a9a9a", "#191919", "#666666"
MATC = {"isomalt": "#a9cdf5", "gelatin": "#f6cf73", "cocoa_butter": "#8d5b3a"}
TN = {"sequential": "sequential", "lavender_first": "lavender first", "burst_then_sustain": "burst, then sustain",
      "alternating": "alternating"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
OUT = "runs/v2/figs"; os.makedirs(OUT, exist_ok=True)


def load_bench():
    rows = []
    for f in glob.glob("runs/v2/bench_*.jsonl"):
        rows += [json.loads(l) for l in open(f)]
    rs = json.load(open("runs/v2/bench_rescored.json")) if os.path.exists("runs/v2/bench_rescored.json") else {}
    for r in rows:
        key = f"{r['method']}|{r['K']}|{r['target']}|{r['seed']}|" + ("_B3500" if r["budget"] == 3500 else f"_B{r['budget']}")
        if key in rs:
            r["loss"] = rs[key]["loss"]; r["f2"] = rs[key]["f2"]; r["onset_err"] = rs[key]["onset_err"]
    return rows


LABEL = {("random", 6): "random search", ("cmaes", 6): "CMA-ES", ("bo", 6): "Bayesian opt. (GP)",
         ("surrogate", 6): "MLP-ensemble surrogate", ("topo", 6): "checkpoint E: voxel topology opt.",
         ("random_bl", 6): "random + exact aroma (ours)", ("cmaes_bl", 6): "CMA-ES + exact aroma (ours)",
         ("cmaes", 4): "CMA-ES, 4 shells", ("llm_cmaes", 4): "LLM warm start + CMA-ES, 4 shells",
         ("random", 4): "random, 4 shells", ("bo", 4): "BO, 4 shells", ("llm_bo", 4): "LLM warm start + BO, 4 shells"}


def fig_bench(rows):
    """Strip plot: methods on the y axis, final loss of every seed, one panel per target."""
    order = [k for k in LABEL if any((r["method"], r["K"]) == k for r in rows)]
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.6), sharey=True)
    for ax, tn in zip(axs, TN):
        for i, key in enumerate(order):
            L = [r["loss"] for r in rows if (r["method"], r["K"]) == key and r["target"] == tn]
            if not L:
                continue
            ours = key[0].endswith("_bl")
            c = OURS if ours else GRAY
            budgets = {r["budget"] for r in rows if (r["method"], r["K"]) == key and r["target"] == tn}
            ax.scatter(L, np.full(len(L), i) + np.linspace(-0.15, 0.15, len(L)), s=16, color=c, zorder=3)
            ax.plot([np.median(L)] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.5)
        ax.set_xscale("log"); ax.set_title(TN[tn], color=INK)
        from matplotlib.ticker import FixedLocator, NullLocator, FormatStrFormatter
        ax.xaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.4])); ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.set_xlabel("loss of the built design (log, lower is better)")
    axs[0].set_yticks(range(len(order)))
    axs[0].set_yticklabels([LABEL[k] + ("" if True else "") for k in order])
    axs[0].invert_yaxis()
    fig.suptitle("Matched budget (3500 simulations; BO 500), 5 seeds each; black bar = median", color=INK, x=0.01, ha="left")
    plt.tight_layout(); plt.savefig(f"{OUT}/bench.png", dpi=150); plt.close()


def fig_resolution():
    R = collections.defaultdict(list)
    for f in glob.glob("runs/v2/e4_resolution_*.json"):
        for r in json.load(open(f)):
            R[(r["target"], r["t_min"])].append(r["loss"])
    fig, ax = plt.subplots(figsize=(6.2, 4))
    for tn, ls in zip(TN, ["-", "--", ":", "-."]):
        ts = sorted(t for (n, t) in R if n == tn)
        m = [np.mean(R[(tn, t)]) for t in ts]
        ax.plot(ts, m, ls, color=OURS, lw=2, marker="o", ms=5)
        if ts:
            ax.annotate(TN[tn], (ts[-1], m[-1]), xytext=(4, 0), textcoords="offset points", color=INK, va="center")
    for x, name in [(0.1, "panning"), (0.3, "dip coat"), (0.8, "extrusion print"), (1.2, "moulding")]:
        ax.axvline(x, color="#cccccc", lw=0.8, zorder=0)
        ax.text(x, 0.092, " " + name, rotation=90, va="top", ha="right", color=INK2, fontsize=8)
    ax.set_xlabel("minimum coat thickness the process can make, t_min (mm)")
    ax.set_ylabel("loss of the best design (mean of 3 seeds)")
    ax.set_title("Price of fabricability: coarser processes cannot play sharp aroma notes", color=INK, loc="left")
    plt.tight_layout(); plt.savefig(f"{OUT}/resolution.png", dpi=150); plt.close()


def fig_curves():
    """As-built release curves (seed 0) of checkpoint E vs ours, against the target, per target."""
    D = json.load(open("runs/v2/curves.json"))
    fig, axs = plt.subplots(2, 4, figsize=(15, 5.6), sharex=True)
    for j, tn in enumerate(TN):
        d = D[tn]; t = np.asarray(d["t"]); Ct = np.asarray(d["target"])
        for row, (meth, name) in enumerate([("topo", "checkpoint E (voxels)"), ("cmaes_bl", "ours (5-6 coats)")]):
            ax = axs[row, j]; m = d["methods"][meth]; C = np.asarray(m["C"])
            for i, c in enumerate([LIME, LAV]):
                ax.plot(t, Ct[:, i], "--", color=c, lw=1.2)
                ax.plot(t, C[:, i], color=c, lw=2)
            ax.set_title(f"{TN[tn]}: {name}, loss {m['loss']:.3f}", color=INK, loc="left", fontsize=9)
            if j == 0:
                ax.set_ylabel("aroma in mouth air")
            if row == 1:
                ax.set_xlabel("time in the mouth (s)")
    fig.suptitle("Release as built (solid) vs. target (dashed); green = lime, purple = lavender",
                 color=INK, x=0.01, ha="left")
    plt.tight_layout(); plt.savefig(f"{OUT}/curves.png", dpi=150); plt.close()


def fig_pareto():
    """E6: loss vs number of coats at t_min = 0.3 mm."""
    R = collections.defaultdict(list)
    for r in json.load(open("runs/v2/e6_pareto.json")):
        R[(r["target"], r["K"])].append(r["loss"])
    fig, ax = plt.subplots(figsize=(6.2, 4))
    for tn, ls in zip(TN, ["-", "--", ":", "-."]):
        Ks = sorted(K for (n, K) in R if n == tn); m = [np.median(R[(tn, K)]) for K in Ks]
        ax.plot(Ks, m, ls, color=OURS, lw=2, marker="o", ms=5)
        ax.annotate(TN[tn], (Ks[-1], m[-1]), xytext=(4, 0), textcoords="offset points", color=INK, va="center")
    ax.axvspan(4, 5, color="#f3f3f3", zorder=0)
    ax.set_xlabel("number of coats (= manufacturing steps)"); ax.set_ylabel("loss (median of 3 seeds)")
    ax.set_title("Fit vs. process complexity at dip-coating resolution (0.3 mm)", color=INK, loc="left")
    ax.set_xlim(1.8, 9.6)
    plt.tight_layout(); plt.savefig(f"{OUT}/pareto.png", dpi=150); plt.close()


if __name__ == "__main__":
    rows = load_bench()
    fig_bench(rows)
    fig_resolution()
    fig_curves()
    fig_pareto()
    print("figures in", OUT)
