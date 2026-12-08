"""E27 figure: the QbD pass map of E15 (gelatin speed x clearance, other rates nominal) for one capsule,
with its fixed nominal bite (3 s) and with the personalised bite (best of the E27a grid at that eater;
on the map the nominal model IS the eater, so the plug-in policy equals the oracle; no execution error).
Plus mouth-air curves of a fast, a typical and a slow eater with and without their bite cue.
Usage: python e27_map.py TARGET [design json path] [label]  -> runs/v2/e27/map_TAR_label.json and figs/e27_map_TAR_label.png"""
import json, sys
import numpy as np, jax.numpy as jnp
import robust as RB, e27_sim as ES
from e15_design_space import desc_to_params
from e27a_bite import GRID, batched

N = 20

if __name__ == "__main__":
    tn = sys.argv[1]
    path = sys.argv[2] if len(sys.argv) > 2 else f"runs/v2/e13_{tn[:3]}_B1_s0.json"
    label = sys.argv[3] if len(sys.argv) > 3 else "e13B1s0"
    d = json.load(open(path))
    desc = d["design"] if "design" in d else d["designs"][0]["design"]
    ps = ES.PSim(tn); p = desc_to_params(desc, ps.grid)
    VG = np.exp(np.linspace(*np.log(RB.RANGES["v_gel"]), N)); LAM = np.exp(np.linspace(*np.log(RB.RANGES["lam"]), N))
    TH = []
    for l in LAM:
        for v in VG:
            for tb in GRID:
                th = ES.NOM.copy(); th[1], th[8], th[9] = v, l, tb; TH.append(th)
    TH = np.array(TH)
    L, F, _ = batched(ps.scoreN, p, TH)
    L = L.reshape(N, N, len(GRID)); P = (F.min(-1) >= 50).reshape(N, N, len(GRID))
    own = L[..., 1], P[..., 1]                                       # 3 s = nominal bite
    b = np.argmin(L, -1); pol = np.take_along_axis(L, b[..., None], -1)[..., 0], np.take_along_axis(P, b[..., None], -1)[..., 0]
    out = dict(target=tn, design=path, v_gel=VG.tolist(), lam=LAM.tolist(), grid=GRID.tolist(), L=L.tolist(), passed=P.tolist(),
               pass_own=float(own[1].mean()), pass_pol=float(pol[1].mean()), best_bite=GRID[b].tolist())
    json.dump(out, open(f"runs/v2/e27/map_{tn[:3]}_{label}.json", "w"))
    print(tn, label, "map pass share: bite 3 s", round(out["pass_own"], 3), "personal bite", round(out["pass_pol"], 3))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.9), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.3]))
    ext = [np.log(VG[0]), np.log(VG[-1]), np.log(LAM[0]), np.log(LAM[-1])]
    for ax, (Lm, Pm), ttl in ((axs[0], own, f"bite at 3 s: {100*own[1].mean():.0f}% pass"), (axs[1], pol, f"personal bite: {100*pol[1].mean():.0f}% pass")):
        ax.imshow(np.log10(Lm), origin="lower", extent=ext, aspect="auto", cmap="viridis_r", vmin=-2.2, vmax=-0.5)
        ax.contour(np.log(VG), np.log(LAM), Pm.astype(float), levels=[0.5], colors="w", linewidths=1.5)
        ax.set_title(ttl, fontsize=9)
    im = axs[2].imshow(GRID[b], origin="lower", extent=ext, aspect="auto", cmap="magma"); plt.colorbar(im, ax=axs[2], label="best bite (s)")
    axs[2].set_title("bite cue chosen", fontsize=9)
    for ax in axs[:3]:
        ax.set_xticks(np.log([0.05, 0.08, 0.15])); ax.set_xticklabels(["0.05", "0.08", "0.15"])
        ax.set_yticks(np.log([0.1, 0.2, 0.5])); ax.set_yticklabels(["0.1", "0.2", "0.5"])
        ax.set_xlabel("gelatin speed v_gel (mm/s)")
    axs[0].set_ylabel("clearance lam (1/s)")
    # curves: fast / slow gelatin eater (nominal clearance), both aromas, usual vs personal bite
    for (v, name), c in zip(((0.13, "fast"), (0.055, "slow")), ("#d62728", "#1f77b4")):
        th = ES.NOM.copy(); th[1] = v
        Ls = [float(ps.score1(p, jnp.asarray(np.r_[th[:9], tb], jnp.float32))[0]) for tb in GRID]
        tb = GRID[int(np.argmin(Ls))]
        for t_, ls in ((3.0, ":"), (tb, "-")):
            C = np.asarray(ps.score1(p, jnp.asarray(np.r_[th[:9], t_], jnp.float32))[2])
            for i, mk in ((0, ""), (1, "")):
                axs[3].plot(ps.t, C[:, i] + (0 if i == 0 else 0), ls, color=c, lw=1.6 if i else 0.8,
                            label=f"{name} eater, bite {t_:g} s" if i == 1 else None)
    Ctg = np.asarray(ps.Ct1) / ES.NOM[8]
    axs[3].plot(ps.t, Ctg[:, 0], "-", color="g", lw=3, alpha=0.3, label="target lime")
    axs[3].plot(ps.t, Ctg[:, 1], "-", color="m", lw=3, alpha=0.3, label="target lavender")
    axs[3].set_xlim(0, 40); axs[3].set_xlabel("time (s)"); axs[3].set_ylabel("mouth air (thin: lime, thick: lavender)"); axs[3].legend(fontsize=6)
    axs[3].set_title("dotted = bite at 3 s, solid = personal bite", fontsize=9)
    fig.suptitle(f"E27: pass map of one capsule ({label}, {tn}); white contour = f2 pass region; colour = log10 loss (yellow = low)", fontsize=10)
    fig.tight_layout(); fig.savefig(f"runs/v2/figs/e27_map_{tn[:3]}_{label}.png", dpi=140)
