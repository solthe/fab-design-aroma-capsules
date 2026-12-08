"""E32 analysis: tables (runs/v2/e32/summary.json, tables.md) and figures runs/v2/figs/e32_*.png.
usage: python e32_analyse.py [gap|tol|pal|bigS|all]"""
import json, glob, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "runs/v2/e32/"; FIG = "runs/v2/figs/"
T4 = ["sequential", "lavender_first", "burst_then_sustain", "alternating"]
SH = dict(sequential="seq", lavender_first="lav", burst_then_sustain="bur", alternating="alt")
NICE = dict(sequential="sequential", lavender_first="lavender first", burst_then_sustain="burst then sustain",
            alternating="alternating")
C1, C2, C3, C4, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False})
OUT = json.load(open(D + "summary.json")) if os.path.exists(D + "summary.json") else {}
MD = []


def boot_mean(x, n=2000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x, float)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def paired(a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed); a, b = np.asarray(a, float), np.asarray(b, float); N = len(a)
    d = [(a[j] - b[j]).mean() for j in (rng.integers(0, N, N) for _ in range(n))]
    return float((a - b).mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


# ------------------------------------------------------------------ E32a
def gap():
    res = {}
    MD.append("## E32a. Optimality gap of cmaes_bl (nominal eater, t_min 0.3, loss)\n")
    MD.append("| target | K | enumerated + gradient optimum | grid (K<=3) | cmaes best of 10 | gap | cmaes median | polished median | median gain from polish |")
    MD.append("|---|---|---|---|---|---|---|---|---|")
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.2), sharey=False)
    for ai, tn in enumerate(T4):
        Ks, en, cb, cm, pm = [], [], [], [], []
        for K in (2, 3, 4, 5, 6):
            f = f"{D}gap/{SH[tn]}_K{K}.json"
            if not os.path.exists(f):
                continue
            r = json.load(open(f)); s = r["summary"]
            g = 100 * (s["cmaes_best"] - s["enum_best"]) / s["enum_best"]
            pg = 100 * (s["cmaes_median"] - s["polished_median"]) / s["cmaes_median"]
            res[f"{SH[tn]}_K{K}"] = dict(s, gap_pct=g, polish_gain_pct=pg, wall_s=r["wall_s"],
                                         enum_mats=[d["material"] for d in r["enum_design"]],
                                         enum_th=[d["thickness_mm"] for d in r["enum_design"]],
                                         cmaes_mats_best=min(r["cmaes"], key=lambda b: b["rescored"])["mats"])
            gr = f"{s['grid_best']:.4f}" if s.get("grid_best") else "-"
            MD.append(f"| {tn} | {K} | {s['enum_best']:.4f} | {gr} | {s['cmaes_best']:.4f} | {g:+.1f}% | {s['cmaes_median']:.4f} | "
                      f"{s['polished_median']:.4f} | {pg:.1f}% |")
            Ks.append(K); en.append(s["enum_best"]); cb.append(s["cmaes_best"]); cm.append(s["cmaes_median"]); pm.append(s["polished_median"])
        ax = axs[ai]
        if Ks:
            ax.plot(Ks, cm, "o-", color=GREY, lw=2, ms=5, label="CMA-ES median of 10")
            ax.plot(Ks, cb, "o-", color=C2, lw=2, ms=5, label="CMA-ES best of 10")
            ax.plot(Ks, pm, "s--", color=C3, lw=2, ms=5, label="each run + gradient polish (median)")
            ax.plot(Ks, en, "D-", color=C1, lw=2, ms=5, label="all material sequences + gradient polish")
        ax.set_title(NICE[tn], color=INK); ax.set_xlabel("number of coats K"); ax.set_yscale("log")
        if ai == 0:
            ax.set_ylabel("loss at the nominal eater (log)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(FIG + "e32_gap.png", dpi=160); plt.close(fig)
    OUT["gap"] = res


# ------------------------------------------------------------------ E32b
def tol():
    ev = json.load(open(D + "tol_eval.json")); res = {}
    sigs = (0.0, 0.05, 0.1, 0.15, 0.2)
    MD.append("\n## E32b. Coat-thickness tolerance (nominal eater; mean loss over 4096 thickness draws; pass = P(f2 both >= 50))\n")
    MD.append("| target | design | loss s=0 | s=0.10 | s=0.15 (conc) | s=0.15 (mass) | s=0.20 | pass s=0 / 0.15 conc / 0.15 mass | 256 eaters: pass without -> with s=0.15 noise | mean loss without -> with | eaters pass, metered doses s=0.15 |")
    MD.append("|---|---|---|---|---|---|---|---|---|---|---|")
    fig, axs2 = plt.subplots(2, 4, figsize=(11, 5.2), sharex=True)
    for ai, tn in enumerate(T4):
        e = ev[tn]; res[tn] = {}
        # best seed by training objective for each pipeline
        picks = {"recipe_e30": "recipe_e30"}
        for sig in ("0.0", "0.15"):
            cands = [k for k in e if k.endswith(f"_sig{sig}")]
            if cands:
                objs = {k: json.load(open(f"{D}tol/{k}.json"))["train_obj"] for k in cands}
                picks["nominal pipeline" if sig == "0.0" else "tolerance-aware"] = min(objs, key=objs.get)
        ax = axs2[0, ai]; axp = axs2[1, ai]
        for (lab, key), col in zip(picks.items(), (GREY, C1, C2)):
            r = e[key]
            y = [r[f"conc_{s}"]["mean"] for s in sigs]
            lw, ms = (4, 0) if lab == "recipe_e30" else (2, 5)
            name = {"recipe_e30": "E30 recipe, aroma in dip bath", "nominal pipeline": "nominal design (dip bath)",
                    "tolerance-aware": "tolerance-aware design (dip bath)"}[lab]
            ax.plot(sigs, y, "o-", color=col, lw=lw, ms=ms, label=name, alpha=0.6 if lab == "recipe_e30" else 1)
            axp.plot(sigs, [100 * r[f"conc_{s}"]["pass_"] for s in sigs], "o-", color=col, lw=lw, ms=ms,
                     alpha=0.6 if lab == "recipe_e30" else 1)
            if lab == "recipe_e30":
                ax.plot(sigs[1:], [r[f"mass_{s}"]["mean"] for s in sigs[1:]], "o:", color=INK2, lw=1.5, ms=4,
                        label="E30 recipe, metered doses")
                axp.plot(sigs, [100 * r["conc_0.0"]["pass_"]] + [100 * r[f"mass_{s}"]["pass_"] for s in sigs[1:]], "o:",
                         color=INK2, lw=1.5, ms=4)
            dpass = paired(r["eaters_0.15"]["passed"], r["eaters_0.0"]["passed"])
            res[tn][lab] = dict(file=key, **{f"conc_{s}": r[f"conc_{s}"] for s in sigs},
                                **{f"mass_{s}": r[f"mass_{s}"] for s in sigs[1:]},
                                eaters_pass=[r["eaters_0.0"]["pass_"], r["eaters_0.15"]["pass_"]], eaters_dpass=dpass,
                                eaters_mean=[r["eaters_0.0"]["mean"], r["eaters_0.15"]["mean"]],
                                eaters_mass=r.get("eaters_mass_0.15", {}).get("pass_"),
                                eaters_dpass_mass=paired(r["eaters_mass_0.15"]["passed"], r["eaters_0.0"]["passed"]) if "eaters_mass_0.15" in r else None)
            MD.append(f"| {tn} | {lab} ({key}) | {r['conc_0.0']['mean']:.4f} | {r['conc_0.1']['mean']:.4f} | {r['conc_0.15']['mean']:.4f} | "
                      f"{r['mass_0.15']['mean']:.4f} | {r['conc_0.2']['mean']:.4f} | {100*r['conc_0.0']['pass_']:.0f}% / {100*r['conc_0.15']['pass_']:.0f}% / {100*r['mass_0.15']['pass_']:.0f}% | "
                      f"{100*r['eaters_0.0']['pass_']:.1f}% -> {100*r['eaters_0.15']['pass_']:.1f}% (diff {100*dpass[0]:+.1f} [{100*dpass[1]:+.1f}, {100*dpass[2]:+.1f}]) | "
                      f"{r['eaters_0.0']['mean']:.3f} -> {r['eaters_0.15']['mean']:.3f} | "
                      + (f"{100*r['eaters_mass_0.15']['pass_']:.1f}% |" if 'eaters_mass_0.15' in r else "- |"))
        ax.set_title(NICE[tn], color=INK); axp.set_xlabel("coat thickness error (CV)")
        if ai == 0:
            ax.set_ylabel("mean loss, nominal eater"); ax.legend(fontsize=6.5, loc="upper left")
            axp.set_ylabel("P(f2 >= 50, both aromas) (%)")
        ax.set_ylim(bottom=0); axp.set_ylim(-3, 103)
    fig.tight_layout(); fig.savefig(FIG + "e32_tolerance.png", dpi=160); plt.close(fig)
    OUT["tol"] = res


# ------------------------------------------------------------------ E32c
PALS = ["base", "foam0.33", "foam0.5", "foam0.67", "mix", "mixfoam"]
PNICE = {"base": "3 materials (E30)", "foam0.33": "+ aerated gelatin x1.5", "foam0.5": "+ aerated gelatin x2",
         "foam0.67": "+ aerated gelatin x3", "mix": "+ iso/gel blend (hyp.)", "mixfoam": "+ blend + aerated x2"}


def pal():
    res = {}
    MD.append("\n## E32c. Material palette (K 5, t_min 0.3; best of 5 seeds by nominal loss; seed range; 256 fresh eaters)\n")
    MD.append("| target | palette | nominal loss best (range) | f2 lime / lav of best | seeds passing at nominal | eaters pass of best | paired diff vs base best [95% CI] |")
    MD.append("|---|---|---|---|---|---|---|")
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.1))
    for ai, tn in enumerate(T4):
        res[tn] = {}; base_best = None
        for p in PALS:
            rs = [json.load(open(f)) for f in sorted(glob.glob(f"{D}pal/{SH[tn]}_{p}_s*.json"))]
            if not rs:
                continue
            b = min(rs, key=lambda r: r["loss"])
            if p == "base":
                base_best = b
            npass = sum(min(r["f2"]) >= 50 for r in rs)
            d = paired(b["eaters"]["passed"], base_best["eaters"]["passed"]) if base_best else (np.nan,) * 3
            res[tn][p] = dict(best_loss=b["loss"], losses=[r["loss"] for r in rs], f2=b["f2"], seeds_pass_nominal=npass,
                              n=len(rs), eaters_pass=b["eaters"]["pass_"], eaters_p50=b["eaters"]["p50"], dpass_vs_base=d,
                              design=b["design"], seed=b["seed"])
            MD.append(f"| {tn} | {PNICE[p]} | {b['loss']:.4f} ({min(r['loss'] for r in rs):.4f}-{max(r['loss'] for r in rs):.4f}) | "
                      f"{b['f2'][0]:.1f} / {b['f2'][1]:.1f} | {npass}/{len(rs)} | {100*b['eaters']['pass_']:.1f}% | "
                      f"{100*d[0]:+.1f} [{100*d[1]:+.1f}, {100*d[2]:+.1f}] |")
            ax = axs[ai]; i = PALS.index(p)
            ax.scatter([i] * len(rs), [r["loss"] for r in rs], s=14, color=GREY, zorder=2)
            ax.scatter([i], [b["loss"]], s=50, color=C3 if min(b["f2"]) >= 50 else C1, zorder=3, edgecolor="white", linewidth=1.5)
        ax = axs[ai]
        ax.set_xticks(range(len(PALS))); ax.set_xticklabels([PNICE[p] for p in PALS], rotation=60, ha="right", fontsize=7)
        allv = [l for v in res[tn].values() for l in v["losses"]]
        ax.set_title(NICE[tn], color=INK); ax.set_ylim(0, 1.12 * max(allv))
        if ai == 0:
            ax.set_ylabel("loss at the nominal eater")
    fig.text(0.01, 0.01, "grey: each seed; large dot: best seed (green = passes f2 for both aromas at the nominal eater)",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(FIG + "e32_palette.png", dpi=160); plt.close(fig)
    OUT["pal"] = res
    burst_fig(res)


def burst_fig(res):
    """burst: mouth-air curves of the best base vs best aerated design (nominal eater), and cross-sections."""
    import e32_lib as L
    tn = "burst_then_sustain"; Ct = L.Ct_of(tn)
    keys = [k for k in ("base", "foam0.5", "foam0.67") if k in res.get(tn, {})]
    if len(keys) < 2:
        return
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.2), gridspec_kw=dict(width_ratios=[2.2, 1]))
    ax = axs[0]; t = L.T_AX
    ax.plot(t, Ct[:, 0], color=C4, lw=1.5, ls="--", label="lime target")
    for k, col in zip(keys, (GREY, C1, C3)):
        r = json.load(open(f"runs/v2/e32/pal/bur_{k}_s{res[tn][k]['seed']}.json")); C = np.asarray(r["C"])
        ax.plot(t, C[:, 0], color=col, lw=2, label=f"lime, {PNICE[k]} (f2 {r['f2'][0]:.0f})")
    ax.set_xlabel("time (s)"); ax.set_ylabel("mouth-air concentration"); ax.set_xlim(0, 30); ax.legend(fontsize=7)
    ax = axs[1]
    colors = dict(isomalt="#cce3fd", gelatin="#f2a600", cocoa_butter="#8c5a3c", iso_gel_blend="#84b9f3")
    for row, k in enumerate(keys):
        for d in res[tn][k]["design"]:
            a, b = d["depth_mm"]; m = d["material"]
            col = "#fbd38a" if m.startswith("aerated") else colors.get(m, GREY)
            ax.barh(row, b - a, left=a, color=col, edgecolor="white", height=0.6,
                    hatch="..." if m.startswith("aerated") else None)
            if d["lime_mass"] > 0.05:
                ax.text((a + b) / 2, row + 0.38, "lime", ha="center", fontsize=6, color=INK)
    ax.set_yticks(range(len(keys))); ax.set_yticklabels([PNICE[k] for k in keys], fontsize=7)
    ax.set_xlabel("depth from surface (mm)"); ax.set_xlim(0, 3); ax.grid(False)
    ax.set_title("outer 3 mm: yellow gelatin, dotted aerated,\nblue isomalt, brown cocoa butter", fontsize=7, color=INK2)
    fig.tight_layout(); fig.savefig(FIG + "e32_burst_aerated.png", dpi=160); plt.close(fig)


# ------------------------------------------------------------------ E32d
E30REF = dict(sequential=dict(single=0.296, B3=0.355, B3x2=0.424), lavender_first=dict(single=0.272, B3=0.329, B3x2=0.413),
              alternating=dict(single=0.184, B3=0.223, B3x2=0.297))


def bigS():
    res = {}
    MD.append("\n## E32d. Robust single capsule vs number of training eaters (K 6; mean over seeds; pass share)\n")
    MD.append("| target | kind | S | train pass | test256 pass [seed range] | test2048 pass | train - test2048 | test256 median loss | nominal loss |")
    MD.append("|---|---|---|---|---|---|---|---|---|")
    T3 = ["sequential", "lavender_first", "alternating"]
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True)
    for ai, tn in enumerate(T3):
        res[tn] = {}; ax = axs[ai]
        for kind, col in (("lossrobust", C1), ("f2pass", C2)):
            xs, ytr, yte = [], [], []
            for S in (8, 64, 512):
                rs = [json.load(open(f)) for f in sorted(glob.glob(f"{D}bigS/{SH[tn]}_{kind}_S{S}_s*.json"))]
                if not rs:
                    continue
                tr = np.mean([r["train"]["pass_"] for r in rs]); t2 = [r["test256"]["pass_"] for r in rs]
                tb = np.mean([r["test2048"]["pass_"] for r in rs])
                res[tn][f"{kind}_S{S}"] = dict(n=len(rs), train=tr, test256=float(np.mean(t2)), test256_seeds=t2, test2048=tb,
                                               gap=tr - tb, p50=float(np.mean([r["test256"]["p50"] for r in rs])),
                                               nominal=float(np.mean([r["nominal"]["mean"] for r in rs])))
                MD.append(f"| {tn} | {kind} | {S} | {100*tr:.1f}% | {100*np.mean(t2):.1f}% [{100*min(t2):.1f}-{100*max(t2):.1f}] | {100*tb:.1f}% | "
                          f"{100*(tr-tb):+.1f} | {res[tn][f'{kind}_S{S}']['p50']:.3f} | {res[tn][f'{kind}_S{S}']['nominal']:.3f} |")
                xs.append(S); ytr.append(tr); yte.append(tb)
            if xs:
                ax.plot(xs, np.array(ytr) * 100, "o--", color=col, lw=1.5, ms=4, alpha=0.7, label=f"{kind}: training eaters")
                ax.plot(xs, np.array(yte) * 100, "o-", color=col, lw=2, ms=5, label=f"{kind}: 2048 fresh eaters")
        for k, ls in (("single", ":"), ("B3", "-."), ("B3x2", "--")):
            ax.axhline(100 * E30REF[tn][k], color=GREY, ls=ls, lw=1)
            ax.text(600, 100 * E30REF[tn][k], {"single": "best E30 single", "B3": "E30 3 variants", "B3x2": "E30 3x2 chart"}[k],
                    fontsize=6, color=INK2, va="center")
        ax.set_xscale("log"); ax.set_xticks([8, 64, 512]); ax.set_xticklabels(["8", "64", "512"]); ax.set_xlim(6, 1800)
        ax.set_title(NICE[tn], color=INK); ax.set_xlabel("training eaters S")
        if ai == 0:
            ax.set_ylabel("pass share (%)"); ax.legend(fontsize=6, loc="lower left")
    fig.tight_layout(); fig.savefig(FIG + "e32_bigS.png", dpi=160); plt.close(fig)
    OUT["bigS"] = res


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in (("gap", gap), ("tol", tol), ("pal", pal), ("bigS", bigS)):
        if what in (name, "all"):
            try:
                fn()
            except Exception as ex:          # partial results: keep going
                print(name, "skipped:", repr(ex))
    json.dump(OUT, open(D + "summary.json", "w"), indent=1, default=float)
    open(D + f"tables_{what}.md", "w").write("\n".join(MD) + "\n")
    print("\n".join(MD))
