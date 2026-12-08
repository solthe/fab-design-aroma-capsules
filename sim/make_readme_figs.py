"""Summary figures for the repository README (from committed result files; no simulation).
  figs/readme_sizechart.png  E20: pass share and 90th-percentile loss on 256 fresh eaters, per product
  figs/readme_sensitivity.png  E10: bias-corrected first-order Sobol index of each uncertain rate
  figs/readme_burst_bound.png  E17: best achievable lime f2 vs. thinnest lime layer and clearance"""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = "runs/v2/figs/"; T = ["sequential", "lavender_first", "burst_then_sustain", "alternating"]
S = json.load(open("runs/v2/e20_fresh_summary.json"))
prods = [("recipe K5 (nominal)", "one 5-coat capsule"), ("E9 lossrobust", "one robust capsule"), ("E13 B3", "3 variants (gelatin)"),
         ("E13 B4", "4 variants (gelatin)"), ("E13 B3x2", "6 variants (gelatin x clearance)")]
cols = ["#bdbdbd", "#8f8f8f", "#f4a070", "#ee7d3b", "#c2410c"]
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for a, (key, lab, scale) in zip(axs, (("pass_all", "eaters passing f2 (%)", 100), ("p90", "90th-percentile loss (lower is better)", 1))):
    for j, ((pk, pl), c) in enumerate(zip(prods, cols)):
        xs, ys, lo, hi = [], [], [], []
        for i, tn in enumerate(T):
            p = S[tn]["products"].get(pk)
            if p is None: continue
            idx = {"p50": 0, "p90": 1, "pass_all": 2, "pass_fda": 3}[key]
            xs.append(i + (j - 2) * 0.16); ys.append(scale * p[key]); lo.append(scale * p["ci_lo"][idx]); hi.append(scale * p["ci_hi"][idx])
        ys, lo, hi = map(np.array, (ys, lo, hi))
        a.bar(xs, ys, 0.15, color=c, label=pl); a.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="none", ecolor="k", lw=0.7, capsize=2)
    a.set_xticks(range(4)); a.set_xticklabels([t.replace("_", " ") for t in T], fontsize=8); a.set_ylabel(lab, fontsize=9)
axs[0].legend(fontsize=7, frameon=False, ncol=2)
fig.suptitle("E20: 256 fresh eaters, calibration measured with 10% error (95% bootstrap CI)", x=0.01, ha="left", fontsize=10)
plt.tight_layout(); plt.savefig(O + "readme_sizechart.png", dpi=120); plt.close()

E = json.load(open("runs/v2/e10_ci.json"))
names = {"v_iso": "isomalt sucking speed", "v_gel": "gelatin sucking speed", "v_cb": "cocoa butter sucking speed", "c_iso": "isomalt chew factor",
         "c_gel": "gelatin chew factor", "c_cb": "cocoa butter chew factor", "k_lime": "fat retention, lime", "k_lav": "fat retention, lavender",
         "lam": "mouth clearance", "t_bite": "time of first bite"}
fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
for a, tn in zip(axs, T):
    ks = list(names); v = [E[tn][k]["S_bc"] for k in ks]; ci = np.array([E[tn][k]["ci"] for k in ks])
    col = ["#c2410c" if E[tn][k]["distinguishable"] else "#bdbdbd" for k in ks]
    y = np.arange(len(ks))[::-1]
    a.barh(y, v, color=col); a.errorbar(v, y, xerr=[np.clip(np.array(v) - ci[:, 0], 0, None), np.clip(ci[:, 1] - np.array(v), 0, None)], fmt="none", ecolor="k", lw=0.6)
    a.set_title(tn.replace("_", " "), loc="left", fontsize=9); a.axvline(0, color="k", lw=0.5); a.tick_params(labelsize=7)
axs[0].set_yticks(np.arange(len(names))[::-1]); axs[0].set_yticklabels(list(names.values()), fontsize=7)
fig.suptitle("E10: share of the log-loss variance explained by each uncertain rate (bias-corrected; orange = distinguishable from 0)", x=0.01, ha="left", fontsize=10)
plt.tight_layout(); plt.savefig(O + "readme_sensitivity.png", dpi=120); plt.close()

B = json.load(open("runs/v2/e17_bound.json"))
l = [b["ell_mm"] for b in B]
fig, a = plt.subplots(figsize=(6, 3.6))
a.plot(l, [b["f2_nominal"] for b in B], "o-", color="#c2410c", label="nominal clearance 0.2 /s")
for i, (lam, c) in enumerate(zip((0.1, 0.3, 0.5), ("#7f7f7f", "#f4a070", "#9a3412"))):
    a.plot(l, [b["f2_lam"][i] for b in B], "--", color=c, label=f"clearance {lam} /s")
a.axhline(50, color="k", lw=0.8); a.text(0.6, 51, "pass (f2 = 50)", fontsize=8)
a.axvline(0.3, color="0.5", ls=":"); a.text(0.31, 20, "dip coating\n0.3 mm", fontsize=7, color="0.4")
a.set_xlabel("thinnest lime layer (mm of gelatin)"); a.set_ylabel("best possible lime f2"); a.legend(fontsize=7, frameon=False)
a.set_title("E17: the burst target is limited by physics, not design", loc="left", fontsize=10)
plt.tight_layout(); plt.savefig(O + "readme_burst_bound.png", dpi=120)
print("ok")
