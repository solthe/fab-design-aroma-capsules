"""Figures from runs/baselines.json: loss bars + target-vs-design curves + topology-optimized capsule maps."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as _fm
for _w in ("Regular", "Medium", "Bold"):
    try:
        _fm.fontManager.addfont("/Users/solc/Library/Unity/cache/packages/packages.unity.com/com.unity.searcher@4.9.2/Editor/Resources/FlatSkin/Font/Roboto-%s.ttf" % _w)
    except OSError:
        pass
plt.rcParams["font.family"] = "Roboto"
import aroma_sim as A
import optimize as O

R = json.load(open("runs/baselines.json"))
names = list(R)
methods = ["A mixed matrix", "B coated particles", "C random x20", "D Bayesian opt x60", "E topology opt"]
cols = ["#bbbbbb", "#9ecae1", "#6baed6", "#3182bd", "#d94801"]

# 1. loss bars
fig, ax = plt.subplots(figsize=(7, 3.4))
w = 0.16
for j, m in enumerate(methods):
    ax.bar(np.arange(len(names)) + (j - 2) * w, [R[n][m]["loss"] for n in names], w, label=m, color=cols[j])
ax.set_xticks(range(len(names)), [n.replace("_", " ") for n in names])
ax.set_yscale("log"); ax.set_ylabel("curve loss (lower is better, log)")
ax.legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.savefig("runs/fig_loss.png", dpi=150); plt.close()

# 2. target vs best layered (D) vs topology (E), one row per target
fig, ax = plt.subplots(len(names), 3, figsize=(11, 2.6 * len(names)))
cfg = O.fast_config(filter_radius=0.45)
sim, g = A.make_simulator(cfg)
mask = np.asarray(g["phi0"]) > 0.5
ext = [0, float(g["R"].max()), float(g["Z"].min()), float(g["Z"].max())]
for i, n in enumerate(names):
    t, Ct = np.array(R[n]["t"]), np.array(R[n]["target"])
    for k, (c, lab) in enumerate((("tab:green", "lime"), ("tab:purple", "lavender"))):
        ax[i, 0].plot(t, Ct[:, k], "--", c=c, lw=1.2)
        ax[i, 0].plot(t, np.array(R[n]["E topology opt"]["C"])[:, k], c=c, label=lab + " (topology opt)")
        ax[i, 1].plot(t, Ct[:, k], "--", c=c, lw=1.2)
        ax[i, 1].plot(t, np.array(R[n]["D Bayesian opt x60"]["C"])[:, k], c=c, label=lab + " (Bayesian, layered)")
    ax[i, 0].set_ylabel(n.replace("_", " "))
    p = dict(np.load("runs/baseline_E_%s.npz" % n))
    aro = np.argmax(p["aroma_logits"], 0)
    ax[i, 2].imshow(np.where(mask, aro, np.nan).T, origin="lower", extent=ext,
                    cmap=matplotlib.colors.ListedColormap(["#dddddd", "#4caf50", "#9c27b0"]), vmin=0, vmax=2)
    ax[i, 2].set_xlabel("r (mm)")
ax[0, 0].set_title("topology optimization (solid) vs target (dashed)", fontsize=9)
ax[0, 1].set_title("best layered (Bayesian opt)", fontsize=9)
ax[0, 2].set_title("topology design: lime green, lavender purple", fontsize=9)
for a in ax[:, :2].ravel():
    a.set_xlabel("t (s)")
plt.tight_layout(); plt.savefig("runs/fig_compare.png", dpi=130); plt.close()
print("ok")
