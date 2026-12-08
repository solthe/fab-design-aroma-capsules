"""E32 animation: a capsule with an AERATED-GELATIN coat (or any palette design) dissolving, exact solver.

Input -> output: two designs from runs/v2/e32/pal (e.g. the best base-palette and best aerated-gelatin burst designs)
-> per-coat rates for the nominal eater (aerated gelatin: v_gel / (1 - E)) -> exact front depth d(t) and exact
mouth-air curves (e32_lib.resp + dose) -> frames: both cross-sections side by side (coats coloured by material,
aroma-loaded coats tinted, dissolved part blank) and the lime / lavender curves filling in against the target.
usage: python e32_anim.py bur base foam0.67 -> runs/v2/anim/e32_burst_aerated.gif"""
import json, sys, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Wedge, Circle
import jax.numpy as jnp
import e32_lib as L

MAT_COL = {"isomalt": "#cfe3ef", "gelatin": "#f2c27b", "cocoa_butter": "#7b4a2e", "iso_gel_blend": "#9dc8f7"}
LIME, LAV = "#6aa318", "#8a63c7"


def best(t3, pal):
    rs = [json.load(open(f)) for f in glob.glob(f"runs/v2/e32/pal/{t3}_{pal}_s*.json")]
    return min(rs, key=lambda r: r["loss"])


def rates(desc):
    er = L.eater_rates(L.BASE)
    v, c, k = [], [], []
    for d in desc:
        m = d["material"]
        if m.startswith("aerated"):
            eps = float(m.split("_")[-1]); v.append(er["v"][1] / (1 - eps)); c.append(er["c"][1]); k.append(er["kap"][1])
        elif m == "iso_gel_blend":
            p = d["blend_gelatin_fraction"]
            v.append(np.exp((1 - p) * np.log(er["v"][0]) + p * np.log(er["v"][1])))
            c.append(np.exp((1 - p) * np.log(er["c"][0]) + p * np.log(er["c"][1]))); k.append([1.0, 1.0])
        else:
            i = ("isomalt", "gelatin", "cocoa_butter").index(m); v.append(er["v"][i]); c.append(er["c"][i]); k.append(er["kap"][i])
    return np.array(v), np.array(c), np.array(k), er


def front(desc, t):
    v, c, _, er = rates(desc)
    th = np.array([d["thickness_mm"] for d in desc]); D = np.concatenate([[0], np.cumsum(th)]); D[-1] = L.BASE.R_cap
    W = lambda tt, cc: np.asarray(L._W(jnp.asarray(tt), cc, er["tb"], L.BASE.chew_width))
    tgrid = np.linspace(0, 60, 24001); d = np.zeros_like(tgrid); Tin = 0.0
    for k in range(len(th)):
        prog = v[k] * (W(tgrid, c[k]) - W(Tin, c[k]))
        dk = np.clip(D[k] + np.where(tgrid > Tin, prog, 0), D[k], D[k + 1])
        d = np.where(tgrid > Tin, np.maximum(d, dk), d)
        reach = np.nonzero(dk >= D[k + 1] - 1e-12)[0]
        if len(reach) == 0:
            break
        Tin = tgrid[reach[0]]
    return np.interp(t, tgrid, d)


def curves(desc):
    v, c, k, er = rates(desc)
    th = jnp.asarray([d["thickness_mm"] for d in desc])
    G = np.asarray(L.resp(th, jnp.asarray(v), jnp.asarray(c), jnp.asarray(k), er["lam"], er["tb"], L.BASE.R_cap))
    m = np.array([[d["lime_mass"], d["lavender_mass"]] for d in desc])
    return np.einsum("kta,ka->ta", G, m / m.sum(0))


def main(t3, pa, pb, out, la=None, lb=None):
    """pa / pb: palette names (best seed in runs/v2/e32/pal) or paths to design JSON files (key 'design')."""
    tn = [k for k, v in L.SHORT.items() if v == t3][0]
    ra = json.load(open(pa)) if pa.endswith(".json") else best(t3, pa)
    rb = json.load(open(pb)) if pb.endswith(".json") else best(t3, pb)
    designs = [ra["design"], rb["design"]]
    Ct = L.Ct_of(tn); tt = L.T_AX
    Cs = [curves(d) for d in designs]
    f2s = [L.f2_np(C, Ct) for C in Cs]
    frames = np.linspace(0.5, 40, 80)
    deps = [front(d, frames) for d in designs]          # exact front depth at every frame, computed once
    fig = plt.figure(figsize=(10, 4.2))
    axc = [fig.add_axes([0.01, 0.12, 0.22, 0.75]), fig.add_axes([0.24, 0.12, 0.22, 0.75])]
    axl = fig.add_axes([0.53, 0.56, 0.45, 0.36]); axv = fig.add_axes([0.53, 0.12, 0.45, 0.36])
    la = la or "3 materials (E30)"; lb = lb or "with aerated gelatin"
    labels = [f"{la}: f2 {f2s[0][0]:.0f} / {f2s[0][1]:.0f}", f"{lb}: f2 {f2s[1][0]:.0f} / {f2s[1][1]:.0f}"]

    def draw(i):
        t = frames[i]
        for j, (ax, desc) in enumerate(zip(axc, designs)):
            ax.clear(); ax.set_xlim(-6.3, 6.3); ax.set_ylim(-6.3, 6.3); ax.set_aspect("equal"); ax.axis("off")
            dep = float(deps[j][i])
            for d in desc:
                a, b = d["depth_mm"]; ro, ri = 6 - a, max(6 - b, 0)
                if ro <= 6 - dep - 1e-9 or True:
                    ro_v = min(ro, 6 - dep)
                    if ro_v > ri:
                        m = d["material"]; col = "#fbd38a" if m.startswith("aerated") else MAT_COL.get(m, "#ccc")
                        ax.add_patch(Wedge((0, 0), ro_v, 0, 360, width=ro_v - ri, facecolor=col, edgecolor="white", lw=0.6,
                                           hatch="..." if m.startswith("aerated") else None))
                        if d["lime_mass"] > 0.02:
                            ax.add_patch(Wedge((0, 0), ro_v, 0, 360, width=ro_v - ri, facecolor=LIME, alpha=0.35, lw=0))
                        if d["lavender_mass"] > 0.02:
                            ax.add_patch(Wedge((0, 0), ro_v, 0, 360, width=ro_v - ri, facecolor=LAV, alpha=0.2 + 0.4 * d["lavender_mass"], lw=0))
            ax.add_patch(Circle((0, 0), 6, fill=False, ls=":", color="#999", lw=0.8))
            ax.set_title(labels[j], fontsize=8)
        for ax, a, name, col in ((axl, 0, "lime", LIME), (axv, 1, "lavender", LAV)):
            ax.clear(); ax.plot(tt, Ct[:, a], "--", color="#666", lw=1.2, label="target")
            n = int(np.searchsorted(tt, t))
            ax.plot(tt[:n], Cs[0][:n, a], color="#9c9c9c", lw=2, label=la)
            ax.plot(tt[:n], Cs[1][:n, a], color=col, lw=2, label=lb)
            ax.set_xlim(0, 40); ax.set_ylim(0, 1.15 * max(Ct[:, a].max(), Cs[0][:, a].max(), Cs[1][:, a].max()))
            ax.set_ylabel(f"{name} in mouth air", fontsize=8); ax.tick_params(labelsize=7)
            if a == 0:
                ax.legend(fontsize=7, frameon=False, loc="upper right")
            else:
                ax.set_xlabel("time (s)", fontsize=8)
            ax.axvline(t, color="#ccc", lw=0.8)
        fig.suptitle(f"{tn.replace('_', ' ')}, typical eater, t = {t:4.1f} s  (yellow gelatin, dotted = aerated gelatin, "
                     f"blue isomalt, brown cocoa butter; green tint lime, purple tint lavender)", fontsize=8)
    anim = FuncAnimation(fig, draw, frames=len(frames))
    anim.save(out, writer=PillowWriter(fps=10)); print("wrote", out)


if __name__ == "__main__":
    a = sys.argv + [None] * 3
    main(a[1], a[2], a[3], a[4] or "runs/v2/anim/e32_burst_aerated.gif", a[5], a[6])
