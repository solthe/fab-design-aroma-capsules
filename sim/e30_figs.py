"""E30b figures (no simulation; from runs/v2/e30/fresh_summary.json, eaters/sobol.json, eaters/fresh/*.json).
  figs/e30_sizechart.png     readme_sizechart layout, exact solver: pass share and p90 loss on 256 fresh eaters
  figs/e30_old_vs_exact.png  per product: old (E20) vs old design in exact physics vs re-optimized exact
  figs/e30_sobol.png         E10 redo: bias-corrected first-order index, exact recipe (bars) vs old E10 (ticks)
  figs/e30_eatermap.png      which fresh eaters pass, in (measured gelatin speed, measured clearance), sequential"""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = "runs/v2/figs/"; T = ["sequential", "lavender_first", "burst_then_sustain", "alternating"]
S = json.load(open("runs/v2/e30/fresh_summary.json")); OLD = json.load(open("runs/v2/e20_fresh_summary.json"))
prods = [("recipe K5 (nominal)", "one 5-coat capsule"), ("E9 lossrobust", "one robust capsule"), ("E13 B3", "3 variants (gelatin)"),
         ("E13 B4", "4 variants (gelatin)"), ("E13 B3x2", "6 variants (gelatin x clearance)")]
cols = ["#bdbdbd", "#8f8f8f", "#f4a070", "#ee7d3b", "#c2410c"]
IDX = {"p50": 0, "p90": 1, "pass_all": 2, "pass_fda": 3}

# 1. size chart, same layout as make_readme_figs.readme_sizechart
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for a, (key, lab, scale) in zip(axs, (("pass_all", "eaters passing f2 (%)", 100), ("p90", "90th-percentile loss (lower is better)", 1))):
    for j, ((pk, pl), c) in enumerate(zip(prods, cols)):
        xs, ys, lo, hi = [], [], [], []
        for i, tn in enumerate(T):
            p = S.get(tn, {}).get("products", {}).get(pk)
            if p is None: continue
            xs.append(i + (j - 2) * 0.16); ys.append(scale * p[key]); lo.append(scale * p["ci_lo"][IDX[key]]); hi.append(scale * p["ci_hi"][IDX[key]])
        if not xs: continue
        ys, lo, hi = map(np.array, (ys, lo, hi))
        a.bar(xs, ys, 0.15, color=c, label=pl); a.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="none", ecolor="k", lw=0.7, capsize=2)
        # old (E20) value of the same product: black tick
        ox = [x for x, tn in zip(xs, [t for t in T if S.get(t, {}).get("products", {}).get(pk)])]
        oy = [scale * OLD[tn]["products"][pk][key] for tn in T if S.get(tn, {}).get("products", {}).get(pk) and pk in OLD[tn]["products"]]
        if len(oy) == len(ox): a.scatter(ox, oy, marker="_", s=90, color="k", lw=1.5, zorder=5, label="old solver (E20)" if j == 0 else None)
    a.set_xticks(range(4)); a.set_xticklabels([t.replace("_", " ") for t in T], fontsize=8); a.set_ylabel(lab, fontsize=9)
axs[0].legend(fontsize=7, frameon=False, ncol=2)
fig.suptitle("E30b (exact solver): 256 fresh eaters, calibration measured with 10% error (95% bootstrap CI); black tick = old-solver E20 value",
             x=0.01, ha="left", fontsize=10)
plt.tight_layout(); plt.savefig(O + "e30_sizechart.png", dpi=120); plt.close()

# 2. old vs exact, per product (pass share and median loss)
names = ["recipe K5 (nominal)", "E9 lossnominal", "E9 f2nominal", "E9 lossrobust", "E9 f2pass", "E13 B1", "E13 B2", "E13 B3", "E13 B4", "E13 B3x2", "E13 B3a", "E22 lloyd3", "E22 lloyd3std"]
fig, axs = plt.subplots(2, 4, figsize=(15, 6.5), sharey="row")
for c, tn in enumerate(T):
    P = S.get(tn, {}).get("products", {})
    for r, (key, lab, sc) in enumerate((("pass_all", "pass share (%)", 100), ("p50", "median loss", 1))):
        a = axs[r, c]; y = 0
        for k, nm in enumerate(names):
            if nm not in P: continue
            o = OLD[tn]["products"].get(nm, {}).get(key); od = P.get("old| " + nm, {}).get(key); ex = P[nm][key]
            vals = [v for v in (o, od, ex) if v is not None]
            a.plot([sc * min(vals), sc * max(vals)], [k, k], color="0.85", lw=3, zorder=1)
            if o is not None: a.scatter(sc * o, k, color="#8f8f8f", s=30, zorder=3, label="old design, old solver (E20)" if k == 0 else None)
            if od is not None: a.scatter(sc * od, k, color="#f4a070", s=30, marker="s", zorder=3, label="old design, exact physics" if k == 0 else None)
            a.scatter(sc * ex, k, color="#c2410c", s=40, marker="D", zorder=4, label="re-optimized, exact" if k == 0 else None)
        a.set_yticks(range(len(names))); a.set_yticklabels(names, fontsize=7); a.invert_yaxis(); a.tick_params(labelsize=7)
        a.set_xlabel(lab, fontsize=8)
        if r == 0: a.set_title(tn.replace("_", " "), loc="left", fontsize=9)
axs[0, 0].legend(fontsize=7, frameon=False, loc="lower right")
fig.suptitle("E30b: what the numerical error changed. Each row: one product on the same 256 fresh eaters", x=0.01, ha="left", fontsize=10)
plt.tight_layout(); plt.savefig(O + "e30_old_vs_exact.png", dpi=120); plt.close()

# 3. Sobol
if os.path.exists("runs/v2/e30/eaters/sobol.json"):
    E = json.load(open("runs/v2/e30/eaters/sobol.json")); OE = json.load(open("runs/v2/e10_ci.json"))
    lab = {"v_iso": "isomalt sucking speed", "v_gel": "gelatin sucking speed", "v_cb": "cocoa butter sucking speed", "c_iso": "isomalt chew factor",
           "c_gel": "gelatin chew factor", "c_cb": "cocoa butter chew factor", "k_lime": "fat retention, lime", "k_lav": "fat retention, lavender",
           "lam": "mouth clearance", "t_bite": "time of first bite"}
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.8), sharey=True)
    for a, tn in zip(axs, T):
        if tn not in E: continue
        d = E[tn].get("exact recipe K5") or E[tn]["old recipe K5 (exact physics)"]
        ks = list(lab); v = np.array([d["S"][k]["S_bc"] for k in ks]); ci = np.array([d["S"][k]["ci"] for k in ks])
        col = ["#c2410c" if d["S"][k]["distinguishable"] else "#bdbdbd" for k in ks]
        y = np.arange(len(ks))[::-1]
        a.barh(y, v, color=col); a.errorbar(v, y, xerr=[np.clip(v - ci[:, 0], 0, None), np.clip(ci[:, 1] - v, 0, None)], fmt="none", ecolor="k", lw=0.6)
        if tn in OE:
            a.scatter([OE[tn][k]["S_bc"] for k in ks], y, marker="|", s=120, color="k", lw=1.5, label="old E10 (old solver, K6 design)")
        a.set_title(f"{tn.replace('_', ' ')} (pass {100 * d['pass_rate']:.0f}%)", loc="left", fontsize=9); a.axvline(0, color="k", lw=0.5); a.tick_params(labelsize=7)
    axs[0].set_yticks(np.arange(len(lab))[::-1]); axs[0].set_yticklabels(list(lab.values()), fontsize=7); axs[0].legend(fontsize=6, frameon=False, loc="lower right")
    fig.suptitle(f"E30b / E10: share of log-loss variance per uncertain rate, exact 5-coat recipe, {E['N']} draws (bias-corrected, 95% CI; orange = distinguishable from 0)",
                 x=0.01, ha="left", fontsize=9)
    plt.tight_layout(); plt.savefig(O + "e30_sobol.png", dpi=120); plt.close()

# 4. eater map: which fresh eaters pass, sequential
import robust as RB
test = RB.sample_cfgs(256, 2027)
vg = np.array([c.speeds[1] for c in test]) * np.exp(0.1 * np.random.default_rng(2055).standard_normal(256))
lm = np.array([c.lam for c in test]) * np.exp(0.1 * np.random.default_rng(2056).standard_normal(256))
F = json.load(open("runs/v2/e30/eaters/fresh/seq.json"))
show = [n for n in ("recipe K5 (nominal)", "E9 lossrobust", "E13 B3", "E13 B3x2") if n in F]
fig, axs = plt.subplots(1, len(show), figsize=(3.4 * len(show), 3.4), sharey=True)
for a, n in zip(np.atleast_1d(axs), show):
    p = np.array([min(F[n][0]["f2_all"][str(j)]) >= 50 for j in range(256)])
    a.scatter(vg[~p], lm[~p], s=10, color="#bdbdbd", label="fails")
    a.scatter(vg[p], lm[p], s=14, color="#c2410c", label="passes")
    a.set_xscale("log"); a.set_yscale("log"); a.set_title(f"{n} (seed {F[n][0]['seed']}): {100 * p.mean():.0f}%", loc="left", fontsize=8)
    a.set_xlabel("measured gelatin speed (mm/s)", fontsize=8); a.tick_params(labelsize=7)
np.atleast_1d(axs)[0].set_ylabel("measured clearance (1/s)", fontsize=8); np.atleast_1d(axs)[0].legend(fontsize=7, frameon=False)
fig.suptitle("E30b, sequential: which of the 256 fresh eaters pass f2 (exact solver)", x=0.01, ha="left", fontsize=10)
plt.tight_layout(); plt.savefig(O + "e30_eatermap.png", dpi=120); plt.close()
print("ok")

# 5. virtual lab (E11 redo): median loss at the hidden truth vs number of experiments
import glob
if glob.glob("runs/v2/e30/eaters/lab/*.json"):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for a, t3, tn in zip(axs, ("seq", "lav"), ("sequential", "lavender first")):
        for src, pat, ls in (("exact", f"runs/v2/e30/eaters/lab/{t3}_*.json", "-"), ("old solver (E11)", f"runs/v2/e11_{t3}_*.json", ":")):
            rows = [r for f in glob.glob(pat) for r in json.load(open(f))]
            if not rows: continue
            for pol, c in (("sensitivity", "#c2410c"), ("random", "#8f8f8f")):
                ks = [0, 1, 2, 4, 10]
                med = []
                for k in ks:
                    p = "none" if k == 0 else ("all" if k == 10 else pol)
                    v = [r["loss_at_truth"] for r in rows if r["policy"] == p and r["k"] == k]
                    med.append(np.median(v) if v else np.nan)
                a.plot(ks, med, ls, marker="o", color=c, label=f"{'top-k by sensitivity' if pol == 'sensitivity' else 'k random'}, {src}")
        a.set_xscale("symlog", linthresh=1); a.set_xticks([0, 1, 2, 4, 10]); a.set_xticklabels(["0", "1", "2", "4", "all 10"])
        a.set_xlabel("lab experiments (one rate each, 10% error)", fontsize=8); a.set_title(tn, loc="left", fontsize=9); a.tick_params(labelsize=7)
    axs[0].set_ylabel("median loss at the hidden truth (16 truths)", fontsize=8); axs[0].legend(fontsize=6, frameon=False)
    fig.suptitle("E30b / E11 virtual lab: measure, narrow, redesign, test at the truth", x=0.01, ha="left", fontsize=10)
    plt.tight_layout(); plt.savefig(O + "e30_lab.png", dpi=120); plt.close()
    print("lab fig")
