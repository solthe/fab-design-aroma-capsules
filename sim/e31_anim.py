"""E31 animations.

--mode robust : the exact concentric optimum vs. the fracture-robust design, both cracked by the SAME held-out
                scenario at the bite; sections through the capsule (two orthogonal planes) eroding over time, next to
                the mouth-air curves (cracked: solid; no crack: thin dashed) against the target.
--mode 3d     : the best E31b 3D design (coats + pockets + channels) eroding (two sections), with its curves
                vs. the concentric start and the target.
usage: python e31_anim.py --mode robust --target burst_then_sustain [--scen 5]
       python e31_anim.py --mode 3d --design runs/v2/e31/b/<f>.json
"""
import argparse, glob, json, os
import numpy as np
import jax, jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

import common as Cm, shell_exact as SE
import e31_core as E
import e31a_robust as RA
import e31b_3d as B3

MCOL = np.array([matplotlib.colors.to_rgb(c) for c in ("#e8d9a8", "#f2a6a6", "#7b4a2a")])


def section_rgb(T, mat, reg, dose, t, ax_i, idx):
    """Section of the field at index idx along axis ax_i; colour = material, tinted by the region's dominant aroma."""
    sl = [slice(None)] * 3; sl[ax_i] = idx; sl = tuple(sl)
    Tm, M, Rg = T[sl], mat[sl], reg[sl]
    img = np.ones(Tm.shape + (3,))
    left = (Tm > t) & (Tm < 0.5 * E.BIG)
    img[left] = MCOL[M[left]]
    d = dose[Rg]                                        # (.., 2) region doses
    lime = left & (d[..., 0] > 0.05) & (d[..., 0] >= d[..., 1]); lav = left & (d[..., 1] > 0.05) & (d[..., 1] > d[..., 0])
    img[lime] = 0.35 * img[lime] + 0.65 * np.array(matplotlib.colors.to_rgb("#2e9e3e"))
    img[lav] = 0.35 * img[lav] + 0.65 * np.array(matplotlib.colors.to_rgb("#7a4fd6"))
    return img


def full_oct(A):
    """Mirror an octant field (x, y, z >= 0) to the full cube."""
    for ax in range(3):
        A = np.concatenate([np.flip(A, ax), A], ax)
    return A


def run(panels, curves, Ct, t_out, title, fn, fps=10, dx=0.1):
    """panels: list of (label, T, mat, reg, dose, [(axis, idx), ...]); curves: list of (label, C, style, color)."""
    n = len(panels)
    fig = plt.figure(figsize=(13, 3.2 * n + 0.6))
    gs = fig.add_gridspec(n, 4, width_ratios=[1, 1, 1.4, 1.4])
    ims = []
    for i, (lab, T, mat, reg, dose, cuts) in enumerate(panels):
        for j, (axi, idx) in enumerate(cuts):
            a = fig.add_subplot(gs[i, j])
            ext = T.shape[axi] * dx / 2
            ims.append((a.imshow(section_rgb(T, mat, reg, dose, 0.0, axi, idx), extent=[-ext, ext, -ext, ext],
                                 origin="lower", interpolation="nearest"), i, axi, idx))
            a.set_xticks([]); a.set_yticks([])
            a.set_title(f"{lab}\nsection {'xyz'[axi]} = {(idx - T.shape[axi] / 2 + 0.5) * dx:.1f} mm", fontsize=8)
    axc = [fig.add_subplot(gs[:, 2]), fig.add_subplot(gs[:, 3])]
    lines = []
    for k, aro in enumerate(("lime", "lavender")):
        axc[k].fill_between(t_out, Ct[:, k], color="0.6", alpha=0.3, label="target")
        top = max(Ct[:, k].max(), max(np.asarray(c[1])[:, k].max() for c in curves))
        axc[k].set_xlim(0, 60); axc[k].set_ylim(0, 1.12 * top); axc[k].set_title(f"{aro} in mouth air", fontsize=9)
        axc[k].axvline(3.0, color="0.5", ls=":", lw=0.8); axc[k].set_xlabel("time (s)")
        for lab, C, ls, c in curves:
            l, = axc[k].plot([], [], ls, color=c, lw=1.8 if ls == "-" else 1.0, label=lab)
            lines.append((l, np.asarray(C)[:, k]))
    axc[0].legend(fontsize=7, loc="upper right")
    ttl = fig.suptitle("", fontsize=10)
    fig.text(0.01, 0.005, "beige isomalt, pink gelatin, brown cocoa butter; green / violet tint: lime / lavender-dosed region; "
             "white: dissolved; dotted line: the bite (cracks open)", fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    tf = np.arange(0, 60.01, 0.5)

    def upd(f):
        tt = tf[f]
        for im, i, axi, idx in ims:
            lab, T, mat, reg, dose, cuts = panels[i]
            im.set_data(section_rgb(T, mat, reg, dose, tt, axi, idx))
        k = int(np.searchsorted(t_out, tt, side="right"))
        for l, y in lines:
            l.set_data(t_out[:k], y[:k])
        ttl.set_text(f"{title}   t = {tt:4.1f} s")
        return []
    FuncAnimation(fig, upd, frames=len(tf)).save(fn, writer=PillowWriter(fps=fps), dpi=72)
    plt.close(fig)
    print("wrote", fn)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="robust"); ap.add_argument("--target", default="burst_then_sustain")
    ap.add_argument("--scen", type=int, default=5); ap.add_argument("--design", default=None)
    ap.add_argument("--dx", type=float, default=0.1)
    a = ap.parse_args()
    os.makedirs("runs/v2/anim", exist_ok=True)
    if a.mode == "robust":
        tn = a.target; pr = Cm.Problem(tn); rates = E.rates_of(pr.cfg)
        sc, w, ns = E.scenario_set(RA.HELD["per_n"], RA.HELD["seed"])
        one = {k: v[a.scen] for k, v in sc.items()}
        two = E.stack_scen([E.nominal_scenario(), one])
        ev = json.load(open(f"runs/v2/e31/a_eval_{tn}.json"))
        rob = min([n for n in ev["designs"] if n.startswith("robust") and not n.endswith("brittle")],
                  key=lambda n: ev["designs"][n]["held"]["expected"])
        panels, curves = [], []
        for name, col in (("exact", "#222222"), (rob, "#d62728")):
            d = ev["designs"][name]["design"]
            th, mats, dose = np.asarray(d["th"], np.float32), np.asarray(d["mats"]), np.asarray(d["doses"], np.float32)
            S = E.Solver(E.Geom(dx=a.dx), n_reg=len(th))
            mat, reg = E.coat_fields(th, mats, S.depth)
            G, _ = S.responses(mat, reg, two, rates)
            C = np.asarray(jnp.einsum("srta,ra->sta", G, jnp.asarray(dose)))
            T = np.asarray(S.arrival_field(mat, one, rates))
            mid = T.shape[0] // 2
            lab = "exact concentric optimum" if name == "exact" else f"fracture-robust ({name})"
            panels.append((lab, T, np.asarray(mat), np.asarray(reg), dose, [(1, mid), (2, mid)]))
            curves += [(f"{lab}, cracked", C[1], "-", col), (f"{lab}, no crack", C[0], "--", col)]
        desc = E.describe_scen(sc, a.scen)
        run(panels, curves, np.asarray(pr.Ct), pr.t,
            f"{tn.replace('_', ' ')}: {int(np.sum(desc['active']))} crack(s) at the bite (held-out scenario {a.scen})",
            f"runs/v2/anim/e31_robust_{tn}.gif", dx=a.dx)
    else:
        d = json.load(open(a.design)); tn = d["target"]; pr = Cm.Problem(tn); rates = E.rates_of(pr.cfg); K = d["K"]
        S = E.Solver(E.Geom(dx=a.dx, sym=(True, True, True)), n_reg=K + 2)
        x = jnp.asarray(d["x"], jnp.float32)
        mat, reg, th, mats, f = B3.fields(x, K, S)
        nom = E.stack_scen([E.nominal_scenario()])
        G, _ = S.responses(mat, reg, nom, rates)
        m, _ = E.place_aroma_multi(G, jnp.ones(1), pr.Ct, pr.dt, jnp.asarray(pr.cfg.amounts))
        C = np.asarray(jnp.einsum("rta,ra->ta", G[0], m))
        T = full_oct(np.asarray(S.arrival_field(mat, {k: v[0] for k, v in nom.items()}, rates)))
        M, Rg = full_oct(np.asarray(mat)), full_oct(np.asarray(reg))
        mid = T.shape[0] // 2
        # concentric start for comparison (exact solver)
        base = json.load(open(d["baseline_file"]))
        th0, mats0, d0 = SE.from_desc(base["design"])
        C0 = np.asarray(SE.curves(th0, mats0, d0, pr.cfg))
        panels = [(f"3D design ({B3.COUNTS[int(f['i_p'])]} pockets, {B3.COUNTS[int(f['i_c'])]} channels)",
                   T, M, Rg, np.asarray(m), [(2, mid), (2, mid + int(round(1.0 / a.dx)))])]
        curves = [("3D design", C, "-", "#d62728"), ("concentric K5 (exact)", C0, "--", "#222222")]
        run(panels, curves, np.asarray(pr.Ct), pr.t, f"{tn.replace('_', ' ')}: 3D design eroding",
            f"runs/v2/anim/e31_3d_{tn}.gif", dx=a.dx)
