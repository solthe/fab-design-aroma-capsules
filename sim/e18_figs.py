"""Figures for E18 (EVPPI vs Sobol) and E19 (calibration probes). Usage: python e18_figs.py"""
import glob, json, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PN = dict(v_iso="isomalt speed", v_gel="gelatin speed", v_cb="cocoa-butter speed", c_iso="isomalt chew",
          c_gel="gelatin chew", c_cb="cocoa-butter chew", k_lime="fat retention lime", k_lav="fat retention lavender",
          lam="mouth clearance", t_bite="first bite")
OURS, GRAY, INK = "#d9480f", "#9a9a9a", "#14161a"


def fig_e18():
    fs = [f for f in (f"runs/v2/e18_evppi_{t}.json" for t in ("seq", "lav", "alt")) if os.path.exists(f)]
    if not fs:
        return
    fig, axs = plt.subplots(1, len(fs), figsize=(4.6 * len(fs), 4.2), sharey=False)
    axs = np.atleast_1d(axs)
    for ax, f in zip(axs, fs):
        R = json.load(open(f)); ks = R["rank_evppi"][::-1]
        y = np.arange(len(ks))
        ev = np.array([R["single"][k][0] for k in ks]); se = np.array([R["single"][k][1] for k in ks])
        es = np.array([R["single_noisy"][k][0] for k in ks])
        ax.barh(y + 0.2, ev, 0.38, xerr=1.96 * se, color=OURS, label="EVPPI (exact rate)", error_kw=dict(lw=0.8))
        ax.barh(y - 0.2, es, 0.38, color=GRAY, label="EVSI (10% error)")
        ax.set_yticks(y); ax.set_yticklabels([PN[k] for k in ks], fontsize=8)
        ax.axvline(0, color=INK, lw=0.6)
        ax2 = ax.twiny(); ax2.plot([R["sobol"][k] for k in ks], y, "o", color=INK, ms=4, label="Sobol S1 (E10)")
        ax2.set_xlabel("first-order Sobol index (dots)", fontsize=8); ax2.tick_params(labelsize=7)
        ax.set_xlabel("loss reduction from knowing the rate", fontsize=8); ax.tick_params(labelsize=7)
        ax.set_title(R["target"].replace("_", " "), fontsize=10, loc="left", pad=28)
        if ax is axs[0]:
            ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("E18: value of measuring each rate (bars, 95% CI) vs its Sobol index (dots)", x=0.01, ha="left", fontsize=10)
    plt.tight_layout(); plt.savefig("runs/v2/figs/e18_evppi.png", dpi=120); plt.close(fig)


def fig_e19():
    fs = sorted(glob.glob("runs/v2/e19_rescore_b*.json"))
    if not fs:
        return
    R = json.load(open(fs[-1])); names = list(R["probes"])
    rng = np.random.default_rng(6160)                     # truths of e19_probe.ProbeModel(seed=0)
    import e18_evppi as E18, e19_probe as P
    TR = E18.theta_draws(P.N_TRUE, 6160).astype(np.float32)
    cols = {"isomalt": "#a9cdf5", "gelatin": "#f6cf73", "cocoa_butter": "#8d5b3a"}
    fig, axs = plt.subplots(3, len(names), figsize=(3.2 * len(names), 9.2), squeeze=False)
    for j, n in enumerate(names):
        p = R["probes"][n]; ax = axs[0, j]
        for row in p["desc"][::-1]:                       # draw core first
            r_out = 6.0 - row["depth_mm"][0]
            ax.add_patch(plt.Circle((0, 0), r_out, color=cols[row["material"]], ec="white", lw=0.8))
            lbl = ("L" if row["lime_mass"] > 0.05 else "") + ("V" if row["lavender_mass"] > 0.05 else "")
            if lbl:
                ax.text(0, r_out - min(row["thickness_mm"], 6.0) / 2, lbl, ha="center", va="center", fontsize=7)
        ax.set_xlim(-6.3, 6.3); ax.set_ylim(-6.3, 6.3); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"{n}\nSD v_gel {100 * p['v_gel_sd']:.0f}%, lam {100 * p['lam_sd']:.0f}%", fontsize=9)
        for i, (k, key) in enumerate(((P.IV, "v_gel"), (P.IL, "lam"))):
            ax = axs[1 + i, j]
            ax.plot(np.exp(TR[:, k]), np.exp(p[key + "_postmean"]), ".", ms=3, color=OURS)
            lo, hi = np.exp(TR[:, k].min()), np.exp(TR[:, k].max())
            ax.plot([lo, hi], [lo, hi], color=INK, lw=0.6); ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlabel(f"true {key}", fontsize=8); ax.set_ylabel("posterior mean", fontsize=8); ax.tick_params(labelsize=7)
    fig.suptitle("E19: calibration probes (L lime, V lavender; colours = material) and what one tasting reveals",
                 x=0.01, ha="left", fontsize=10)
    plt.tight_layout(); plt.savefig("runs/v2/figs/e19_probes.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    fig_e18(); fig_e19()
