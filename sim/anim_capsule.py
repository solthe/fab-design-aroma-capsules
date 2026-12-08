"""Animations of candidate deliverables: a capsule eroding in the mouth, and the aroma it releases.

Input -> output, end to end:
  design (coats from the surface inwards: thickness, material, lime / lavender dose; e.g. runs/v2/recipes/*.json)
  + eater rates (sucking speeds, chew factors after the bite at t_bite, fat retention, clearance lambda)
  -> aroma_sim: the solid front moves inwards at each material's speed (level set, axisymmetric r-z slice);
     cells that dissolve release their aroma; mouth air is one well-mixed volume, dC/dt = release - lambda C
  -> per frame: the cross-section (mirrored to a full slice), the mouth-air curves C(t) so far, and the
     cumulative share released against the target (the quantity f2 scores).

Usage:
  python anim_capsule.py recipe sequential            # the 5-coat dip-coating recipe, typical eater
  python anim_capsule.py eaters sequential            # the same recipe for a slow / typical / fast eater
Writes runs/v2/anim/<name>.gif (Pillow; no ffmpeg needed)."""
import dataclasses, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import to_rgb
import common as Cm, robust as RB
from e15_design_space import desc_to_params

MAT_COL = {"isomalt": "#cfe3ef", "gelatin": "#f2c27b", "cocoa_butter": "#7b4a2e"}
LIME, LAV = "#6aa318", "#8a63c7"
os.makedirs("runs/v2/anim", exist_ok=True)


def setup(tn, cfg):
    cfg = dataclasses.replace(cfg, dx=0.1, n_out=120, filter_radius=0.0)
    pr = Cm.Problem(tn, cfg)
    return pr


def layer_image(desc, grid, R=6.0):
    """RGB image of the design (mirrored r-z slice) and per-cell aroma tint."""
    rho = np.asarray(grid["rho"]); depth = R - rho; K = len(desc)
    img = np.ones(rho.shape + (3,))
    for k, row in enumerate(desc):
        a, b = row["depth_mm"]
        sel = (depth >= (a if k > 0 else -1e9)) & ((depth < b) if k < K - 1 else True) & (rho <= R)
        c = np.array(to_rgb(MAT_COL[row["material"]]))
        lm, lv = row.get("lime_mass", 0.0), row.get("lavender_mass", 0.0)
        if lm + lv > 0:   # tint the coat by the aroma it carries (stronger tint = larger dose share)
            w = min(1.0, 0.25 + 0.5 * max(lm, lv) / max(1e-9, max(r.get("lime_mass", 0) + r.get("lavender_mass", 0) for r in desc)))
            tint = (lm * np.array(to_rgb(LIME)) + lv * np.array(to_rgb(LAV))) / (lm + lv)
            c = (1 - w) * c + w * tint
        img[sel] = c
    return img


def mirror(a):   # (nr, nz, ...) -> (nz, 2 nr, ...) full slice, r horizontal
    a = np.swapaxes(a, 0, 1)
    return np.concatenate([a[:, ::-1], a], 1)


EXACT = True   # E29/E30: exact concentric-coat solver (no front diffusion); False = old aroma_sim


def simulate(pr, desc):
    if not EXACT:
        p = desc_to_params(desc, pr.grid); out = pr.sim_j(p)
        return {k: np.asarray(v) for k, v in out.items() if k in ("t", "C", "phi")}
    import shell_exact as SE, exact_bl as EB
    C = EB.exact_curves(desc, pr.cfg)
    th = np.array([r["thickness_mm"] for r in desc], np.float32); mats = np.array([SE.MATS.index(r["material"]) for r in desc])
    d = np.asarray(SE.front_depth(th, mats, SE.rates_of(pr.cfg), pr.cfg))
    depth = pr.cfg.R_cap - np.asarray(pr.grid["rho"])                     # cell depth below the surface
    h = pr.cfg.dx
    phi = np.clip((depth[None] - d[:, None, None]) / h + 0.5, 0, 1) * (depth[None] >= -0.5 * h)
    return dict(t=np.asarray(pr.t), C=C, phi=phi)


def cumshare(C, dt):
    c = np.cumsum(C, 0) * dt
    return c


def animate(name, tn, runs, title, fps=12):
    """runs: list of (label, pr, desc, out). One row per run: slice | C(t) | cumulative %."""
    n = len(runs)
    fig, axs = plt.subplots(n, 3, figsize=(12, 3.3 * n), gridspec_kw=dict(width_ratios=[1, 1.5, 1.5]), squeeze=False)
    arts = []
    for i, (label, pr, desc, out) in enumerate(runs):
        t, C, phi = out["t"], out["C"], out["phi"]; Ct = np.asarray(pr.Ct); dt = float(t[1] - t[0])
        base = mirror(layer_image(desc, pr.grid))
        ax = axs[i, 0]; im = ax.imshow(base, origin="lower", interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(label, loc="left", fontsize=9)
        from matplotlib.patches import Patch
        if i == n - 1:
            ax.legend(handles=[Patch(color=MAT_COL[m], label=m.replace("_", " ")) for m in MAT_COL] +
                      [Patch(color=LIME, label="lime coat"), Patch(color=LAV, label="lavender coat")],
                      fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3)
        txt = ax.text(0.02, 0.96, "", transform=ax.transAxes, va="top", fontsize=9, family="monospace")
        a1 = axs[i, 1]; sc = Ct.max()
        for j, col, nm in ((0, LIME, "lime"), (1, LAV, "lavender")):
            a1.plot(pr.t, Ct[:, j] / sc, "--", color=col, lw=1, alpha=0.8)
        l_lime, = a1.plot([], [], color=LIME, lw=2, label="lime"); l_lav, = a1.plot([], [], color=LAV, lw=2, label="lavender")
        a1.axvline(pr.cfg.t_bite, color="0.6", lw=0.8, ls=":"); a1.text(pr.cfg.t_bite + 0.5, 1.02, "bite", fontsize=7, color="0.4")
        a1.set_xlim(0, 60); a1.set_ylim(0, max(1.15, C.max() / sc * 1.1)); a1.set_ylabel("mouth-air conc. (rel.)", fontsize=8)
        a1.tick_params(labelsize=7)
        if i == 0: a1.legend(fontsize=7, frameon=False, loc="upper right", title="solid = capsule, dashed = target", title_fontsize=7)
        a2 = axs[i, 2]; cum, cumt = cumshare(C, dt), cumshare(Ct, float(pr.t[1] - pr.t[0]))
        tot = cumt[-1]
        for j, col in ((0, LIME), (1, LAV)):
            a2.plot(pr.t, 100 * cumt[:, j] / tot[j], "--", color=col, lw=1, alpha=0.8)
        c_lime, = a2.plot([], [], color=LIME, lw=2); c_lav, = a2.plot([], [], color=LAV, lw=2)
        a2.set_xlim(0, 60); a2.set_ylim(0, 110); a2.set_ylabel("cumulative exposure (% of target)", fontsize=8); a2.tick_params(labelsize=7)
        f2 = RB.f2_of(C, Ct, pr.t, dt)
        a2.set_title(f"f2 lime {f2[0]:.0f}, lavender {f2[1]:.0f}  (pass >= 50)", loc="left", fontsize=8)
        if i == n - 1: a1.set_xlabel("time in mouth (s)", fontsize=8); a2.set_xlabel("time in mouth (s)", fontsize=8)
        arts.append((im, base, phi, txt, l_lime, l_lav, c_lime, c_lav, t, C, cum, tot, sc))
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.95))

    def frame(k):
        out = []
        for im, base, phi, txt, l_lime, l_lav, c_lime, c_lav, t, C, cum, tot, sc in arts:
            solid = mirror(np.clip(phi[k], 0, 1))[..., None]
            im.set_data(np.clip(solid * base + (1 - solid) * np.array([0.93, 0.95, 1.0]), 0, 1))   # dissolved -> saliva
            txt.set_text(f"t = {t[k]:4.1f} s")
            l_lime.set_data(t[:k + 1], C[:k + 1, 0] / sc); l_lav.set_data(t[:k + 1], C[:k + 1, 1] / sc)
            c_lime.set_data(t[:k + 1], 100 * cum[:k + 1, 0] / tot[0]); c_lav.set_data(t[:k + 1], 100 * cum[:k + 1, 1] / tot[1])
            out += [im, txt, l_lime, l_lav, c_lime, c_lav]
        return out

    anim = FuncAnimation(fig, frame, frames=len(arts[0][8]), blit=False)
    path = f"runs/v2/anim/{name}.gif"
    anim.save(path, writer=PillowWriter(fps=fps), dpi=80)
    frame(len(arts[0][8]) - 1); fig.savefig(f"runs/v2/anim/{name}_last.png", dpi=110)
    print("wrote", path)


if __name__ == "__main__":
    mode, tn = sys.argv[1], sys.argv[2]
    src = sys.argv[3] if len(sys.argv) > 3 else f"runs/v2/recipes/{tn}_K5.json"     # e.g. runs/v2/recipes_exact/...
    desc = json.load(open(src))["design"]
    tag = "_exact" if EXACT else ""
    base = Cm.lit_fast()
    if mode == "recipe":
        pr = setup(tn, base)
        animate(f"recipe_{tn}{tag}", tn, [("5-coat recipe, typical eater", pr, desc, simulate(pr, desc))],
                f"Candidate deliverable: 5-coat dip-coated capsule, target '{tn}'")
    elif mode == "eaters":
        runs = []
        for f, lab in ((0.7, "slow gelatin eater (x0.7)"), (1.0, "typical eater"), (1.4, "fast gelatin eater (x1.4)")):
            pr = setup(tn, dataclasses.replace(base, speeds=(base.speeds[0], base.speeds[1] * f, base.speeds[2])))
            runs.append((lab, pr, desc, simulate(pr, desc)))
        animate(f"eaters_{tn}{tag}", tn, runs, "One capsule, three eaters: why a size chart is needed")
