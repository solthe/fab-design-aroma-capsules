"""Draft figures for round 2 (course style: white background, blue = our designs, grey = bounds / rest, black
accents). Model-only results; every figure says so.
Input: runs/v2/novelty/{n1_nominal, r2_bnb_*, r2_verify, r2_map_*}.json
Output: runs/v2/novelty/fig_r2_certificate.png, fig_r2_timing_map.png"""
import json, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
BLUE, GREY, BLACK = "#1f5fbf", "#9a9a9a", "#000000"
D = "runs/v2/novelty"
TG = [("sequential", "seq", "Sequential"), ("lavender_first", "lav", "Lavender first"),
      ("burst_then_sustain", "bur", "Burst then sustain"), ("alternating", "alt", "Alternating")]

# ---------------------------------------------------------------- certificate
n1 = json.load(open(f"{D}/n1_nominal.json"))["nominal"]
ver = json.load(open(f"{D}/r2_verify.json"))
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for i, (tn, t3, lab) in enumerate(TG):
    bb = json.load(open(f"{D}/r2_bnb_{t3}.json"))
    best = min([bb["UB_known"]] + [v["loss_shell_exact"] for k, v in ver.items() if k.startswith(t3)])
    lb1 = n1[tn]["speed_h0.3"]["lb"]; lb2 = bb["global_LB"]; clr = n1[tn]["clearance_only"]["lb"]
    y = len(TG) - 1 - i
    ax.plot([lb2, best], [y, y], color=BLACK, lw=1)
    ax.plot(clr, y, "|", color=GREY, ms=12, mew=2)
    ax.plot(lb1, y, "o", mfc="white", mec=GREY, ms=7, mew=1.5)
    ax.plot(lb2, y, "o", color=BLACK, ms=7)
    ax.plot(best, y, "D", color=BLUE, ms=7)
    ax.text(best * 1.02, y + 0.18, f"x{best / lb2:.3f}", fontsize=9, color=BLACK)
ax.set_yticks(range(len(TG))); ax.set_yticklabels([t[2] for t in TG][::-1])
ax.set_xscale("log"); ax.set_xlabel("loss at the typical eater (log scale, lower is better)")
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="D", color=BLUE, ls="", label="best capsule found"),
     Line2D([], [], marker="o", color=BLACK, ls="", label="certified bound, branch and bound"),
     Line2D([], [], marker="o", mfc="white", mec=GREY, ls="", label="certified bound, round 1"),
     Line2D([], [], marker="|", color=GREY, ls="", ms=10, mew=2, label="bound for any release mechanism")]
ax.legend(handles=h, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.06), ncol=2)
ax.text(0.0, -0.42, "Model-only (exact concentric solver, literature rates).\nNo capsule with coats >= 0.3 mm can score below the black dot.",
        transform=ax.transAxes, fontsize=7, color=GREY)
fig.tight_layout(); fig.savefig(f"{D}/fig_r2_certificate.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- timing map
rows = sum([json.load(open(f)) for f in sorted(glob.glob(f"{D}/r2_map_*.json"))], [])
if rows:
    g = [r for r in rows if r["kind"] == "grid"]
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for r in g:
        x, y = r["tL"], r["delay"]
        if r["certified_impossible"]:
            ax.plot(x, y, "s", color=GREY, ms=9, alpha=0.8)
        elif r["achieved_pass"]:
            ax.plot(x, y, "s", color=BLUE, ms=9)
        else:
            ax.plot(x, y, "s", mfc="white", mec=BLACK, ms=8, mew=0.8)
    for r in rows:
        if r["kind"] != "grid":
            ax.plot(r["tL"], r["delay"], "*", color=BLACK, ms=14, mfc="white" if not r["achieved_pass"] else BLACK)
            ax.annotate("proposal target" if r["kind"] == "proposal" else "project target", (r["tL"], r["delay"]),
                        xytext=(6, 6), textcoords="offset points", fontsize=8)
    ax.set_xlabel("lime peak time (s)"); ax.set_ylabel("lavender peak delay after lime (s)")
    h = [Line2D([], [], marker="s", color=BLUE, ls="", label="a 5-coat capsule passes f2 (found)"),
         Line2D([], [], marker="s", mfc="white", mec=BLACK, ls="", label="open: no pass found, not ruled out"),
         Line2D([], [], marker="s", color=GREY, ls="", label="certified impossible (any concentric capsule)")]
    ax.legend(handles=h, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=1)
    ax.text(0.0, -0.18, "Model-only. Typical eater; f2 >= 50 for both aromas; coats >= 0.3 mm.", transform=ax.transAxes,
            fontsize=7, color=GREY)
    fig.tight_layout(); fig.savefig(f"{D}/fig_r2_timing_map.png", dpi=200); plt.close(fig)
print("ok")
