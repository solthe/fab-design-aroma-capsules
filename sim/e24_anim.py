"""E24 animation: a 3D capsule's x-z section eroding over time, side by side with the mouth-air curves
filling in against the target. Intact (bite = speed-up, as in 2D) vs. fractured along one plane at 3 s.

usage: python e24_anim.py [--target sequential] [--dx 0.05]  -> runs/v2/anim/e24_<target>.gif
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap

import common as Cm
import aroma3d as A3

MCOL = ["#e8d9a8", "#f2a6a6", "#7b4a2a"]          # isomalt, gelatin, cocoa butter
ACOL = ["#2e9e3e", "#7a4fd6"]                     # lime, lavender


def full(A):
    return np.concatenate([np.concatenate([A[::-1, ::-1], A[::-1]], 1), np.concatenate([A[:, ::-1], A], 1)], 0)


def section(o, g, mat, load):
    T = full(np.asarray(o["T"])[:, 0, :])
    M = full(mat[:, 0, :].astype(float))
    solid = full(g["phi0"][:, 0, :] > 0)
    aro = [full(load[k][:, 0, :] > 0) for k in range(2)]
    return T, M, solid, aro


def rgb(T, M, solid, aro, t):
    img = np.ones(T.shape + (3,))
    left = solid & (T > t)
    for m, c in enumerate(MCOL):
        img[left & (M == m)] = matplotlib.colors.to_rgb(c)
    for k, c in enumerate(ACOL):
        sel = left & aro[k]
        img[sel] = 0.35 * img[sel] + 0.65 * np.array(matplotlib.colors.to_rgb(c))
    return img


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="sequential")
    ap.add_argument("--dx", type=float, default=0.05)
    ap.add_argument("--fps", type=int, default=10)
    a = ap.parse_args()
    os.makedirs("runs/v2/anim", exist_ok=True)
    cfgL = Cm.lit_fast()
    pr = Cm.Problem(a.target)
    rec = json.load(open(f"runs/v2/recipes/{a.target}_K5.json"))
    cfg = A3.Config3D.from_2d(cfgL, dx=a.dx, n_out=240)            # 0.25 s frames
    sim, g = A3.make_simulator(cfg)
    mat, load = A3.shells_fields(rec["design"], g)
    runs = {}
    for nm, planes in (("intact (bite = speed-up, as 2D)", ()), ("fractured at 3 s (one plane)", ((2, 0.0, 3.0),))):
        o = sim(mat, load, planes=planes)
        runs[nm] = (section(o, g, mat, load), np.asarray(o["C"]))
    t = np.arange(1, cfg.n_out + 1) * cfg.T / cfg.n_out
    Ct = np.asarray(pr.Ct); tt = pr.t
    ext = [-g["axes"][2][-1], g["axes"][2][-1], -g["axes"][0][-1], g["axes"][0][-1]]
    names = list(runs)
    fig = plt.figure(figsize=(12, 6.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.6])
    ims, lines = [], []
    for i, nm in enumerate(names):
        ax = fig.add_subplot(gs[i, 0])
        (T, M, solid, aro), _ = runs[nm]
        ims.append(ax.imshow(rgb(T, M, solid, aro, 0.0), extent=ext, origin="lower", interpolation="nearest"))
        ax.set_title(nm, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    axc = [fig.add_subplot(gs[0, 1:]), fig.add_subplot(gs[1, 1:])]
    for k, aro in enumerate(("lime", "lavender")):
        axc[k].fill_between(tt, Ct[:, k], color="0.6", alpha=0.3, label="target")
        axc[k].set_xlim(0, 60); axc[k].set_ylim(0, 1.15 * max(Ct[:, k].max(), max(r[1][:, k].max() for r in runs.values())))
        axc[k].set_ylabel(f"{aro} in mouth air"); axc[k].axvline(3.0, color="0.5", ls=":", lw=0.8)
        l1, = axc[k].plot([], [], color="k", lw=2, label=names[0])
        l2, = axc[k].plot([], [], color="#d62728", lw=2, label=names[1])
        lines.append((l1, l2))
    axc[0].legend(fontsize=8, loc="upper right"); axc[1].set_xlabel("time (s)")
    title = fig.suptitle("", fontsize=11)
    fig.text(0.01, 0.01, "section x-z; beige isomalt, pink gelatin, brown cocoa butter; green tint lime, violet tint "
             "lavender; white = dissolved", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    frames = list(range(0, cfg.n_out, 2))

    def upd(f):
        tf = t[f]
        for i, nm in enumerate(names):
            (T, M, solid, aro), C = runs[nm]
            ims[i].set_data(rgb(T, M, solid, aro, tf))
            for k in range(2):
                lines[k][i].set_data(t[:f + 1], C[:f + 1, k])
        title.set_text(f"{a.target.replace('_', ' ')} 5-coat recipe, 3D simulation, t = {tf:4.1f} s")
        return ims + [l for p in lines for l in p] + [title]

    anim = FuncAnimation(fig, upd, frames=frames, blit=False)
    fn = f"runs/v2/anim/e24_{a.target}.gif"
    anim.save(fn, writer=PillowWriter(fps=a.fps), dpi=80)
    print("wrote", fn)
