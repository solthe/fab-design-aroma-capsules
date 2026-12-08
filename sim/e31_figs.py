"""E31 figures: robust coat design (E31a), 3D designs (E31b), fabrication (E31c).

usage: python e31_figs.py  -> runs/v2/figs/e31_*.png
"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as Cm

FIG = "runs/v2/figs"
TN = dict(sequential="sequential", lavender_first="lavender first", burst_then_sustain="burst", alternating="alternating")
ORDER = ["burst_then_sustain", "alternating", "sequential", "lavender_first"]
DCOL = dict(exact="#222222", exact_redosed="#1f77b4", robust="#d62728", robust_brittle="#ff7f0e")


def kind(name):
    return "robust_brittle" if name.endswith("brittle") else ("robust" if name.startswith("robust") else name)


def fig_robust():
    ev = {tn: json.load(open(f"runs/v2/e31/a_eval_{tn}.json")) for tn in ORDER if os.path.exists(f"runs/v2/e31/a_eval_{tn}.json")}
    if not ev:
        return
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    # (a) nominal vs expected held-out loss
    xs = 0
    ticks, labs = [], []
    for tn, R in ev.items():
        names = list(R["designs"])
        for j, n in enumerate(names):
            d = R["designs"][n]
            c = DCOL[kind(n)]
            ax[0].bar(xs + j * 0.18, d["held"]["expected"], 0.16, color=c, alpha=0.85)
            ax[0].plot(xs + j * 0.18, d["held"]["nominal"], "o", color="w", mec="k", ms=5)
            ax[0].plot(xs + j * 0.18, d["held_brittle"]["expected"], "_", color="k", ms=12, mew=2)
        ticks.append(xs + 0.18 * (len(names) - 1) / 2); labs.append(TN[tn]); xs += 1
    ax[0].set_xticks(ticks); ax[0].set_xticklabels(labs)
    ax[0].set_ylabel("loss"); ax[0].set_title("(a) bars: expected loss, held-out cracks; o nominal; - brittle-only cracks", fontsize=9)
    from matplotlib.patches import Patch
    ax[0].legend(handles=[Patch(color=c, label=k) for k, c in DCOL.items()], fontsize=7)
    # (b) mean loss per crack count
    for tn, R in ev.items():
        for n, d in R["designs"].items():
            if kind(n) not in ("exact", "robust"):
                continue
            y = [d["held"]["nominal"]] + [d["held"][f"mean_n{k}"] for k in (1, 2, 3)]
            ax[1].plot([0, 1, 2, 3], y, "-o", ms=3, color=DCOL[kind(n)], alpha=0.8,
                       ls="-" if tn.startswith("b") else ("--" if tn.startswith("a") else ":"))
    ax[1].set_xticks([0, 1, 2, 3]); ax[1].set_xlabel("number of cracks at the bite"); ax[1].set_ylabel("mean held-out loss")
    ax[1].set_title("(b) per crack count (solid burst, dashed alternating, dotted others)", fontsize=9)
    # (c) eaters
    pos, data, cols, labs2 = [], [], [], []
    p = 0
    for tn, R in ev.items():
        for n, d in R["designs"].items():
            if "eaters" not in d or kind(n) not in ("exact", "exact_redosed", "robust"):
                continue
            data.append(d["eaters"]["expected"]); pos.append(p); cols.append(DCOL[kind(n)]); p += 1
        labs2.append((p - 1.5, TN[tn])); p += 1
    if data:
        bp = ax[2].boxplot(data, positions=pos, widths=0.7, showfliers=False, patch_artist=True)
        for b, c in zip(bp["boxes"], cols):
            b.set_facecolor(c); b.set_alpha(0.6)
        ax[2].set_xticks([q for q, _ in labs2]); ax[2].set_xticklabels([l for _, l in labs2])
        ax[2].set_ylabel("per-eater expected loss"); ax[2].set_yscale("log")
        ax[2].set_title("(c) 64 fresh eaters x (nominal + 12 held-out crack scenarios)", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{FIG}/e31_robust.png", dpi=150); plt.close(fig)


IDX = (0, 1, 17, 29)            # first scenario of each stratum in the held-out set (0, 1, 2, 3 cracks)


def held_curves(tn, R, names, idx, dx=0.1):
    import jax.numpy as jnp
    import e31_core as E, e31a_robust as RA
    pr = Cm.Problem(tn); rates = E.rates_of(pr.cfg)
    sc, w, ns = E.scenario_set(RA.HELD["per_n"], RA.HELD["seed"])
    sub = {k: v[list(idx)] for k, v in sc.items()}
    out = {}
    for n in names:
        d = R["designs"][n]["design"]
        th, mats, dose = np.asarray(d["th"], np.float32), np.asarray(d["mats"]), np.asarray(d["doses"], np.float32)
        S = E.Solver(E.Geom(dx=dx), n_reg=len(th))
        mat, reg = E.coat_fields(th, mats, S.depth)
        G, _ = S.responses(mat, reg, sub, rates)
        out[n] = np.asarray(jnp.einsum("srta,ra->sta", G, jnp.asarray(dose)))
    return out


def fig_robust_curves():
    tns = [tn for tn in ("burst_then_sustain", "alternating") if os.path.exists(f"runs/v2/e31/a_eval_{tn}.json")]
    if not tns:
        return
    fig, ax = plt.subplots(len(tns), 4, figsize=(16, 3.4 * len(tns)), squeeze=False)
    for i, tn in enumerate(tns):
        R = json.load(open(f"runs/v2/e31/a_eval_{tn}.json")); pr = Cm.Problem(tn); t = pr.t; Ct = np.asarray(pr.Ct)
        rob = [n for n in R["designs"] if kind(n) == "robust"]
        best = min(rob, key=lambda n: R["designs"][n]["held"]["expected"]) if rob else None
        Cs = held_curves(tn, R, ["exact", best], IDX)
        for j, (s, lab) in enumerate(zip(IDX, ("no crack", "1 crack (held-out #1)", "2 cracks (held-out #17)", "3 cracks (held-out #29)"))):
            a = ax[i, j]
            for k, c in enumerate(("#2e9e3e", "#7a4fd6")):
                a.fill_between(t, Ct[:, k], color=c, alpha=0.12)
                for n, ls in (("exact", "--"), (best, "-")):
                    a.plot(t, Cs[n][j][:, k], ls, color=c, lw=1.4)
            Le = R["designs"]["exact"]["held"]["losses"][s]
            Lr = R["designs"][best]["held"]["losses"][s] if best else np.nan
            a.set_title(f"{TN[tn]}, {lab}\nloss exact {Le:.3f} (dashed) vs robust {Lr:.3f} (solid)", fontsize=8)
            a.axvline(3, color="0.5", ls=":", lw=0.7)
            if i == len(tns) - 1:
                a.set_xlabel("time (s)")
        ax[i, 0].set_ylabel("mouth air (green lime, violet lavender)")
    fig.tight_layout(); fig.savefig(f"{FIG}/e31_robust_curves.png", dpi=150); plt.close(fig)


BOUND = {0.0: 56.2, 0.1: 55.2, 0.2: 51.5, 0.3: 47.4, 0.4: 43.6, 0.8: 33.3}


def fig_3d():
    fs = sorted(glob.glob("runs/v2/e31/b/*.json"))
    if not fs:
        return
    rs = [json.load(open(f)) for f in fs]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for i, tn in enumerate(ORDER):
        R = [r for r in rs if r["target"] == tn and not r["robust"]]
        if not R:
            continue
        ax[0].plot([i] * len(R), [r["start_loss"] for r in R], "s", color="k", ms=6, label="concentric K5 (3D, re-dosed)" if i == 0 else None)
        ax[0].plot([i + 0.15] * len(R), [r["loss"] for r in R], "o", color="#d62728", label="3D: coats + pockets + channels" if i == 0 else None)
        ex = json.load(open("runs/v2/e31/b_baselines.json"))[tn] if os.path.exists("runs/v2/e31/b_baselines.json") else None
        if ex:
            ax[0].plot([i - 0.15], [ex["K8"]], "D", color="#1f77b4", label="exact concentric K <= 8" if i == 0 else None)
    first = dict(c=True, f=True, k=True)
    for f in glob.glob("runs/v2/e31/p/*.json"):
        r = json.load(open(f)); i = ORDER.index(r["target"])
        if r["features"]:
            ax[0].plot([i + 0.3], [r["loss"]], "^", color="#ff7f0e", ms=7, label="3D, optimised as printed (0.4 x 0.3 mm)" if first["f"] else None); first["f"] = False
        elif r["K"] == 5:
            ax[0].plot([i + 0.3], [r["loss"]], "v", color="#7f7f7f", ms=7, label="concentric K5, optimised as printed" if first["c"] else None); first["c"] = False
        else:
            ax[0].plot([i + 0.3], [r["loss"]], "v", color="#1f77b4", mfc="none", ms=7, label=f"concentric K8, optimised as printed" if first["k"] else None); first["k"] = False
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels([TN[t] for t in ORDER]); ax[0].set_ylabel("nominal loss")
    ax[0].legend(fontsize=8); ax[0].set_title("(a) does 3D geometry beat concentric coats? (t_min 0.3 mm)", fontsize=9)
    import robust as RB
    pr = Cm.Problem("burst_then_sustain")
    for r in rs:
        if r["target"] == "burst_then_sustain":
            f2 = RB.f2_of(np.asarray(r["C"]), np.asarray(pr.Ct), pr.t, pr.dt)
            ax[1].plot([0.3], [f2[0]], "o", color="#d62728" if not r["robust"] else "#ff7f0e")
    ls = sorted(BOUND)
    ax[1].plot(ls, [BOUND[l] for l in ls], "k-", label="E17 bound (best lime f2 for shortest feature l)")
    ax[1].axhline(50, color="0.6", ls=":", label="pass line")
    ax[1].set_xlabel("shortest feature l (mm)"); ax[1].set_ylabel("lime f2 (burst)"); ax[1].legend(fontsize=8)
    ax[1].set_title("(b) sanity: 3D burst designs vs the E17 physical bound", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{FIG}/e31_3d.png", dpi=150); plt.close(fig)


def fig_fab(adir):
    """Printed layers (tool per region) of an exported design and designed vs as-built curves."""
    r = json.load(open(f"{adir}/as_built.json"))
    sl = np.load(f"{adir}/slices.npz"); keys = sorted(sl.files, key=lambda k: int(k.split("_")[1]))
    pick = [keys[i] for i in np.linspace(0, len(keys) - 1, 5).astype(int)]
    tn = r["target"]; pr = Cm.Problem(tn)
    fig = plt.figure(figsize=(16, 3.8))
    gs = fig.add_gridspec(1, 7, width_ratios=[1] * 5 + [1.6, 1.6])
    inks = {i["region"]: i for i in r["inks"]}
    cmap = plt.get_cmap("tab10")
    for j, k in enumerate(pick):
        a = fig.add_subplot(gs[0, j]); A = sl[k].astype(float); A[A < 0] = np.nan
        a.imshow(A, cmap=cmap, vmin=-0.5, vmax=9.5, interpolation="nearest")
        a.set_title(f"layer {int(k.split('_')[1]) + 1} (z {(int(k.split('_')[1]) + 0.5) * r['layer_mm']:.2f} mm)", fontsize=8)
        a.set_xticks([]); a.set_yticks([])
    t = pr.t; Ct = np.asarray(pr.Ct)
    for k, aro in enumerate(("lime", "lavender")):
        a = fig.add_subplot(gs[0, 5 + k])
        a.fill_between(t, Ct[:, k], color="0.6", alpha=0.3, label="target")
        a.plot(t, np.asarray(r["C_designed"])[:, k], "k-", label=f"designed (loss {r['designed_loss']:.4f})")
        a.plot(t, np.asarray(r["C_as_built"])[:, k], "r--", label=f"as printed (loss {r['as_built_loss']:.4f})")
        a.set_title(aro, fontsize=9); a.set_xlabel("time (s)")
        if k == 0:
            a.legend(fontsize=7)
    fig.suptitle(f"{tn}: printed layers of one hemisphere (colour = ink: region "
                 + ", ".join(f"{q}={inks[q]['material'][:3]}" for q in sorted(inks)) + f"); raster {r['raster_mm']} x {r['layer_mm']} mm; "
                 f"{r['gcode_stats']['inks']} inks, {r['gcode_stats']['print_min_per_hemisphere']} min per hemisphere", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{FIG}/e31_fab_{os.path.basename(adir)}.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    import sys
    fig_robust(); fig_3d()
    for d in ("runs/v2/e31/c/alternating_s1_w0.4_z0.3_f1_w0.4_z0.3", "runs/v2/e31/c/burst_then_sustain_s0_w0.4_z0.3_f1_w0.4_z0.3",
              "runs/v2/e31/c/alternating_s1_w0.4_z0.3"):
        if os.path.exists(f"{d}/as_built.json"):
            fig_fab(d)
    if "--curves" in sys.argv:
        fig_robust_curves()
    print("done")
