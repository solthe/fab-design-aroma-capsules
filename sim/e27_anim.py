"""Animation for E27/E28: capsule cross-section dissolving over time (material colours, solid fraction as
opacity) with the mouth-air curves filling in, for two (design, eater) cases side by side.
Usage (python API): make_gif(target, [(title, desc, theta), (title, desc, theta)], out_path)"""
import numpy as np
import common as Cm, e27_sim as ES
from e15_design_space import desc_to_params, MATS

MCOL = dict(isomalt=(0.95, 0.85, 0.35), gelatin=(0.85, 0.45, 0.45), cocoa_butter=(0.45, 0.30, 0.20))


def run_case(tn, desc, th):
    pr = Cm.Problem(tn, ES.cfg_of(th))
    p = desc_to_params(desc, pr.grid)
    out = pr.sim_j(p)
    phi = np.asarray(out["phi"]); C = np.asarray(out["C"]); Ct = np.asarray(pr.Ct)
    depth = 6.0 - np.asarray(pr.grid["rho"])
    rgb = np.ones(depth.shape + (3,))
    for k, row in enumerate(desc):
        a, b = row["depth_mm"]
        sel = (depth >= a) & ((depth < b) | (k == len(desc) - 1))
        rgb[sel] = MCOL[row["material"]]
    from e20_fresh import f2_both
    fa, _ = f2_both(C, Ct, pr.t, pr.dt)
    import optimize as O, jax.numpy as jnp
    L = float(O.curve_loss(jnp.asarray(C), pr.Ct, pr.dt))
    return dict(phi=phi, C=C, Ct=Ct, t=pr.t, rgb=rgb, f2=fa, L=L, tb=th[9])


def make_gif(tn, cases, path, fps=8):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    R = [run_case(tn, d, th) for _, d, th in cases]
    n = len(cases)
    fig, axs = plt.subplots(2, n, figsize=(4.6 * n, 6.4), gridspec_kw=dict(height_ratios=[1.1, 1]))
    axs = np.asarray(axs).reshape(2, n)
    ims, lines = [], []
    for c, (r, (title, _, _)) in enumerate(zip(R, cases)):
        ax = axs[0, c]
        full = np.concatenate([r["rgb"][::-1], r["rgb"]], 0)              # mirror r -> full disc section
        im = ax.imshow(np.ones(full.shape[:2] + (4,)), origin="lower"); ims.append((im, full))
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{title}\nbite at {r['tb']:.1f} s; loss {r['L']:.3f}; f2 {r['f2'].min():.0f}", fontsize=8)
        a2 = axs[1, c]
        a2.plot(r["t"], r["Ct"][:, 0], color="g", lw=3, alpha=0.25); a2.plot(r["t"], r["Ct"][:, 1], color="m", lw=3, alpha=0.25)
        l0, = a2.plot([], [], "g-", label="lime"); l1, = a2.plot([], [], "m-", label="lavender")
        vl = a2.axvline(r["tb"], color="k", ls=":", lw=1)
        a2.set_xlim(0, r["t"][-1]); a2.set_ylim(0, 1.15 * max(r["C"].max(), r["Ct"].max()))
        a2.set_xlabel("time (s)"); a2.set_ylabel("mouth air (pale: target)"); a2.legend(fontsize=7)
        lines.append((l0, l1))
    txt = fig.suptitle("", fontsize=10)

    def upd(k):
        for (im, full), r, (l0, l1) in zip(ims, R, lines):
            ph = np.concatenate([r["phi"][k][::-1], r["phi"][k]], 0)
            im.set_data(np.concatenate([full * ph[..., None] + (1 - ph[..., None]), ph[..., None]], -1).transpose(1, 0, 2))
            l0.set_data(r["t"][:k + 1], r["C"][:k + 1, 0]); l1.set_data(r["t"][:k + 1], r["C"][:k + 1, 1])
        txt.set_text(f"{tn}: t = {R[0]['t'][k]:.0f} s   (isomalt yellow, gelatin red, cocoa butter brown)")
        return []
    anim = FuncAnimation(fig, upd, frames=len(R[0]["t"]), blit=False)
    fig.tight_layout(); anim.save(path, writer=PillowWriter(fps=fps)); plt.close(fig)
