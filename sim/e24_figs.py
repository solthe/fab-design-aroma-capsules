"""E24 figures: validation, fracture curves (2D vs 3D), and x-z slices of a 3D capsule over time.

usage: python e24_figs.py   (needs runs/v2/e24/validate.json and fracture.json)
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

import common as Cm

FIG = "runs/v2/figs"
COL = dict(target="#888888", d2="#1f77b4", intact="#222222", half="#d62728", quarter="#ff7f0e",
           octant="#9467bd", offcentre="#2ca02c")
TN = dict(sequential="sequential", lavender_first="lavender first", burst_then_sustain="burst",
          alternating="alternating")


def fig_validation(V):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    # (a) analytic errors
    for case, mk in (("gelatin_nobite", "o"), ("gelatin_bite", "s"), ("gelatin_over_cocoa_bite", "^")):
        r = [x for x in V["analytic"] if x["case"] == case]
        ax[0].loglog([x["dx"] for x in r], [x["max_err"] for x in r], mk + "-", label=f"3D sphere: {case}")
    for solver, mk, c in (("3D", "D", "k"), ("2D aroma_sim", "v", COL["d2"])):
        r = [x for x in V["buried"] if x["solver"] == solver]
        ax[0].loglog([x["dx"] for x in r], [x["max_err"] for x in r], mk + "--", color=c,
                     label=f"{solver}: buried layer")
    ax[0].set_xlabel("cell size dx (mm)"); ax[0].set_ylabel("max |released fraction - exact|")
    ax[0].set_title("(a) analytic solutions"); ax[0].legend(fontsize=7)
    # (b) buried-layer t10 error
    for solver, mk, c in (("3D", "D", "k"), ("2D aroma_sim", "v", COL["d2"])):
        r = [x for x in V["buried"] if x["solver"] == solver]
        ax[1].semilogx([x["dx"] for x in r], [x["t10"] - x["t10_exact"] for x in r], mk + "-", color=c, label=solver)
    ax[1].axhline(0, color="0.6", lw=0.8)
    ax[1].set_xlabel("cell size dx (mm)"); ax[1].set_ylabel("t10 error of a buried layer (s)")
    ax[1].set_title("(b) onset of a layer 1.25 mm deep"); ax[1].legend(fontsize=8)
    from matplotlib.ticker import NullFormatter
    for a_ in ax[:2]:
        a_.set_xticks([0.0125, 0.025, 0.05, 0.1, 0.2]); a_.set_xticklabels(["0.0125", "0.025", "0.05", "0.1", "0.2"])
        a_.xaxis.set_minor_formatter(NullFormatter())
    # (c) loss: 3D finest vs 2D at each dx
    names = [d["name"] for d in V["designs"]]
    fin3 = min(V["dx3"])
    l3 = np.array([V["res3d"][f"{n}@{fin3}"]["loss"] for n in names])
    for dx in V["dx2"]:
        l2 = np.array([V["res2d"][f"{n}@{dx}"]["loss"] for n in names])
        ax[2].plot(l3, l2, "o", ms=4, label=f"2D aroma_sim dx {dx}")
    ek = [k for k in V["resek"] if k.endswith("@0.05")]
    if ek:
        ax[2].plot(l3, [V["resek"][f"{n}@0.05"]["loss"] for n in names], "x", color="k", label="2D eikonal h 0.05")
    lim = [0, max(0.06, l3.max() * 1.1)]
    ax[2].plot(lim, lim, color="0.6", lw=0.8); ax[2].set_xlim(lim); ax[2].set_ylim(lim)
    ax[2].set_xlabel(f"3D loss (dx {fin3} mm)"); ax[2].set_ylabel("2D loss")
    ax[2].set_title("(c) same concentric designs: 2D vs 3D"); ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{FIG}/e24_validation.png", dpi=150); plt.close(fig)


def fig_fracture(F):
    t = np.asarray(F["t"])
    rows = [r for r in F["rows"] if r["design"] == "recipe_K5"]
    fig, ax = plt.subplots(2, 4, figsize=(16, 6.5), sharex=True)
    for j, r in enumerate(rows):
        Ct = np.asarray(F["Ct"][r["target"]])
        for i, aro in enumerate(("lime", "lavender")):
            a = ax[i, j]
            a.fill_between(t, Ct[:, i], color=COL["target"], alpha=0.25, label="target")
            a.plot(t, np.asarray(r["C2d"])[:, i], color=COL["d2"], lw=1.5, ls="--", label="2D aroma_sim (dx 0.15)")
            for sc in ("intact", "half", "octant", "offcentre"):
                a.plot(t, np.asarray(r[sc]["C"])[:, i], color=COL[sc], lw=1.4,
                       label=f"3D {sc}" + ("" if sc == "intact" else " fracture"))
            a.axvline(3.0, color="0.5", lw=0.6, ls=":")
            a.set_title(f"{TN[r['target']]}: {aro}\nloss intact {r['intact']['loss']:.3f}, half {r['half']['loss']:.3f}, "
                        f"octant {r['octant']['loss']:.3f}", fontsize=8)
            if j == 0:
                a.set_ylabel("mouth-air concentration")
            if i == 1:
                a.set_xlabel("time (s)")
    ax[0, 0].legend(fontsize=7)
    fig.suptitle("5-coat recipes: the bite as a speed-up (2D, 3D intact) vs. the bite as a fracture at 3 s (3D)", fontsize=11)
    fig.tight_layout(); fig.savefig(f"{FIG}/e24_fracture_curves.png", dpi=150); plt.close(fig)


def fig_slices(target="sequential", dx=0.05, times=(0.0, 3.5, 8.0, 15.0, 30.0)):
    import jax
    import aroma3d as A3
    cfgL = Cm.lit_fast()
    rec = json.load(open(f"runs/v2/recipes/{target}_K5.json"))
    cmap = ListedColormap(["#e8d9a8", "#f2a6a6", "#7b4a2a"])   # isomalt, gelatin, cocoa butter
    scen = [("intact", (True, True, True), ()), ("half fracture", (True, True, True), ((2, 0.0, 3.0),)),
            ("octant fracture", (True, True, True), ((2, 0.0, 3.0), (0, 0.0, 3.0), (1, 0.0, 3.0)))]
    fig, ax = plt.subplots(len(scen), len(times), figsize=(2.6 * len(times), 2.7 * len(scen)))
    for i, (nm, sym, planes) in enumerate(scen):
        cfg = A3.Config3D.from_2d(cfgL, dx=dx, sym=sym)
        sim, g = A3.make_simulator(cfg)
        mat, load = A3.shells_fields(rec["design"], g)
        o = sim(mat, load, planes=planes)
        jy = int(round(1.0 / dx - 0.5))                  # section at y = 1 mm (off the y = 0 crack face)
        T = np.asarray(o["T"])[:, jy, :]
        M = mat[:, jy, :].astype(float); aro = load[:, :, jy, :]
        solid = g["phi0"][:, jy, :] > 0
        # mirror the octant to the full x-z slice
        full = lambda A: np.concatenate([np.concatenate([A[::-1, ::-1], A[::-1]], 1),
                                         np.concatenate([A[:, ::-1], A], 1)], 0)
        T, M, solid = full(T), full(M), full(solid)
        aro = [full(aro[k]) for k in range(2)]
        ext = [-g["axes"][2][-1], g["axes"][2][-1], -g["axes"][0][-1], g["axes"][0][-1]]
        for j, tt in enumerate(times):
            a = ax[i, j]
            left = solid & (T > tt)
            a.imshow(np.where(left, M, np.nan), cmap=cmap, vmin=-0.5, vmax=2.5, extent=ext, origin="lower",
                     interpolation="nearest")
            for k, c in enumerate(("#3cb043", "#8a5cf6")):
                a.contourf(np.linspace(ext[0], ext[1], M.shape[1]), np.linspace(ext[2], ext[3], M.shape[0]),
                           np.where(left & (aro[k] > 0), 1.0, np.nan), levels=[0.5, 1.5], colors=[c], alpha=0.65)
            a.set_xticks([]); a.set_yticks([])
            if i == 0:
                a.set_title(f"t = {tt:g} s", fontsize=9)
            if j == 0:
                a.set_ylabel(nm, fontsize=9)
    fig.suptitle(f"{TN[target]} 5-coat recipe, section at y = 1 mm of the 3D simulation; cracks open at 3 s (beige isomalt, pink gelatin, "
                 f"brown cocoa butter; green lime, violet lavender)", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{FIG}/e24_slices.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    import os, sys
    if os.path.exists("runs/v2/e24/validate.json"):
        fig_validation(json.load(open("runs/v2/e24/validate.json")))
    if os.path.exists("runs/v2/e24/fracture.json"):
        fig_fracture(json.load(open("runs/v2/e24/fracture.json")))
    if "--no-slices" not in sys.argv:
        fig_slices()
