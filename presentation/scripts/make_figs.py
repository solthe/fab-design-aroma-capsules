"""Figures for the final talk (mode 'slide', presentation/figures/) and report (mode 'report', report/figures/),
drawn from the project's data at the size they are shown. Blue = our method, grey = baselines, black = state of the
art / references / targets. Materials are drawn as greys (isomalt light, gelatin mid, cocoa butter dark); aroma
as blue hatching (lime: dense blue dots, lavender: light-blue diagonal lines).

    python make_figs.py slide|report [names...]
Data: sim/runs/v2/recipes_exact, e30/core, e30/checkup.json, e34/*.json, presentation/data/check_3d.json,
presentation/data/perfspace.json (made here on first use; 2,000 random 5-coat designs + QP doses)."""
import glob, json, os, sys
import numpy as np

FAB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODE = sys.argv[1] if len(sys.argv) > 1 else "slide"
ONLY = set(sys.argv[2:])
if MODE == "slide":
    sys.path.insert(0, f"{FAB}/.claude/skills/final-presentation/scripts")
    import slidefig as F
    OUT = f"{FAB}/presentation/figures"; FS = 20; FT = 18; LW = 3
else:
    sys.path.insert(0, f"{FAB}/.claude/skills/final-report/scripts")
    import reportfig as F
    OUT = f"{FAB}/report/figures"; FS = 9; FT = 8; LW = 1.4
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, Patch

C = F.COLORS; GR = F.GREYS


def sm(k):
    return FT if MODE == "slide" else FT - min(k, 1)   # slides: 18 pt floor for every label
MATC = {"isomalt": "#EDEDED", "gelatin": "#BDBDBD", "cocoa_butter": "#6E6E6E"}
MATN = {"isomalt": "isomalt", "gelatin": "gelatin", "cocoa_butter": "cocoa butter"}
LIME, LAV = C["ours"], C["ours2"]
TG = ["sequential", "lavender_first", "burst_then_sustain", "alternating"]
TN = {"sequential": "sequential", "lavender_first": "lavender first", "burst_then_sustain": "burst then sustain",
      "alternating": "alternating"}
AB = {"sequential": "seq", "lavender_first": "lav", "burst_then_sustain": "bur", "alternating": "alt"}
RUNS = f"{FAB}/sim/runs/v2"


def fig(slot, **kw):
    if MODE == "slide":
        return F.figure(slot, **kw)
    import matplotlib.pyplot as plt
    F.style()
    if isinstance(slot, str) and slot not in F.SIZES:
        slot = "half"
    if isinstance(slot, tuple):
        slot = "half"
    return plt.subplots(figsize=F.size(slot), **kw)


def save(f, name):
    F.save(f, f"{OUT}/{name}.png" if MODE == "slide" else f"{OUT}/{name}.pdf")


def recipe(t):
    return json.load(open(f"{RUNS}/recipes_exact/{t}_K5.json"))


def section(ax, desc, R=6.0, labels=False, lab_fs=None, theta=(0, 180)):
    """Half cross-section of a concentric capsule (surface -> core list of coats)."""
    lab_fs = lab_fs or FT
    r_out = R
    tot_l = sum(c.get("lime_mass", 0) for c in desc) or 1; tot_v = sum(c.get("lavender_mass", 0) for c in desc) or 1
    for k, c in enumerate(desc):
        h = c["thickness_mm"] if k < len(desc) - 1 else r_out
        r_in = max(0.0, r_out - h)
        ax.add_patch(Wedge((0, 0), r_out, *theta, width=r_out - r_in, facecolor=MATC[c["material"]], edgecolor="black", lw=0.8))
        fl, fv = c.get("lime_mass", 0) / tot_l, c.get("lavender_mass", 0) / tot_v
        if fl > 0.02:
            ax.add_patch(Wedge((0, 0), r_out, *theta, width=r_out - r_in, facecolor="none", edgecolor=LIME, hatch="...", lw=0))
        if fv > 0.02:
            ax.add_patch(Wedge((0, 0), r_out, *theta, width=r_out - r_in, facecolor="none", edgecolor=LAV, hatch="////", lw=0))
        c["_r"] = (r_in, r_out, fl, fv)
        r_out = r_in
    ax.set_xlim(-R * 1.02, R * 1.02); ax.set_ylim(-0.2, R * 1.04); ax.set_aspect("equal"); ax.axis("off")


def legend_handles():
    hs = [Patch(facecolor=MATC[m], edgecolor="black", label=MATN[m]) for m in MATC]
    hs += [Patch(facecolor="white", edgecolor=LIME, hatch="...", label="lime"),
           Patch(facecolor="white", edgecolor=LAV, hatch="////", label="lavender")]
    return hs


# ------------------------------------------------------------------------------------------------ figures
def f_title():
    f, ax = fig("title" if MODE == "slide" else "half")
    section(ax, recipe("sequential")["design"], theta=(0, 360)); ax.set_ylim(-6.1, 6.1)
    ax.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=sm(2),
              handlelength=1.0, handletextpad=0.4, columnspacing=0.6)
    save(f, "title_capsule")


def target_curves(t):
    sys.path.insert(0, f"{FAB}/sim")
    import common as Cm
    pr = Cm.Problem(t); return pr.t, np.asarray(pr.Ct)


def f_motivation():
    """Target timeline with the capsule itself in the empty half of the plot (render: presentation/figures/
    capsule3d_render.png, made by presentation/scripts/render_capsule3d.py from the print kit's web model)."""
    tt, Ct = target_curves("sequential")
    f, ax = fig("right")
    ax.plot(tt, Ct[:, 0] / Ct[:, 0].max(), color=LIME, lw=LW)
    ax.plot(tt, Ct[:, 1] / Ct[:, 1].max(), color=LAV, lw=LW, ls="--")
    ax.annotate("lime first", (5, 1.0), (8, 1.12), fontsize=FS, arrowprops=dict(arrowstyle="->", color="black"))
    ax.annotate("lavender\n~11 s later", (23, 0.75), (25, 0.30), fontsize=FS, arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_xlabel("time in the mouth (s)"); ax.set_ylabel("aroma in mouth air\n(target, normalised)")
    ax.set_xlim(0, 60); ax.set_ylim(0, 1.25)
    img = plt.imread(f"{OUT}/capsule3d_render.png")
    al = img[..., 3] > 0.02; ys, xs = np.where(al); img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    ins = ax.inset_axes([0.67, 0.30, 0.35, 0.70]); ins.imshow(img); ins.axis("off")
    ins.text(0.5, -0.02, "12 mm capsule", transform=ins.transAxes, ha="center", va="top", fontsize=FT)
    save(f, "motivation_target")


def f_representation():
    d = recipe("sequential")["design"]
    if MODE == "slide":
        f, ax = fig("right")
    else:   # drawn at its printed size (the report includes it unscaled), so the 8 pt labels stay 8 pt
        F.style(); f, ax = plt.subplots(figsize=(4.3, 2.2))
    section(ax, d, theta=(0, 90))
    ax.set_xlim(-0.4, 15.2); ax.set_ylim(-1.0, 6.4)
    ys = np.linspace(6.0, 0.6, len(d)); angs = np.radians(np.linspace(75, 15, len(d)))
    for k, (c, y, a) in enumerate(zip(d, ys, angs)):
        r_in, r_out, fl, fv = c["_r"]; rm = 0.5 * (r_in + r_out)
        aro = ("lime" if fl > 0.02 else "") + (f"lavender {fv:.0%}" if fv > 0.02 else "")
        h = f"h{k+1} = {c['thickness_mm']:.2f} mm" if k < len(d) - 1 else "core"
        txt = f"{h}\n{MATN[c['material']]}" + (f", {aro}" if aro else "") if MODE == "slide" else \
            f"{h}\n{MATN[c['material']]}" + (f", {aro}" if aro else "")
        ax.plot([rm * np.cos(a), 6.7], [rm * np.sin(a), y], color=GR[1], lw=0.8)
        ax.plot(rm * np.cos(a), rm * np.sin(a), "o", color="black", ms=3)
        ax.text(6.8, y, txt, fontsize=FT, va="center", linespacing=0.95)
    ax.annotate("", (0, -0.5), (6, -0.5), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(3, -0.6, "R = 6 mm", ha="center", va="top", fontsize=sm(2))
    save(f, "representation")


def f_io():
    """Input and output slide: the input (two target curves), the output recipe (half section) and its predicted
    curves against the target, for the sequential target (recipes_exact/sequential_K5.json, exact solver)."""
    if MODE != "slide":
        return
    r = recipe("sequential"); tt, Ct = target_curves("sequential")
    sys.path.insert(0, f"{FAB}/sim")
    import common as Cm, exact_bl as EB
    pr = Cm.Problem("sequential"); Cc = np.asarray(EB.exact_curves(r["design"], pr.cfg))
    f, (a, b, c) = fig((12.13, 3.18), ncols=3, gridspec_kw=dict(width_ratios=[1.1, 1.0, 1.1], wspace=0.3))
    for k, col, ls in ((0, LIME, "-"), (1, LAV, "--")):
        a.plot(tt, Ct[:, k] / Ct[:, k].max(), color=col, lw=LW, ls=ls)
    a.text(6, 1.08, "lime", fontsize=FT); a.text(24, 0.8, "lavender", fontsize=FT)
    a.set_title("input: target curves", fontsize=FS); a.set_xlim(0, 45); a.set_ylim(0, 1.25); a.set_xlabel("time (s)")
    section(b, r["design"]); b.set_title("output: 5-coat recipe", fontsize=FS)
    for k, col in ((0, LIME), (1, LAV)):
        c.plot(tt, Ct[:, k] / Ct[:, k].max(), color="black", lw=LW * 0.5, ls="--")
        c.plot(tt, Cc[:, k] / Ct[:, k].max(), color=col, lw=LW)
    c.text(26, 1.0, "target (dashed)", fontsize=FT)
    c.set_title("output: predicted curves", fontsize=FS); c.set_xlim(0, 45); c.set_ylim(0, 1.25); c.set_xlabel("time (s)")
    save(f, "io_example")

def random_designs(n, seed=0):
    sys.path.insert(0, f"{FAB}/sim")
    import common as Cm, exact_bl as EB
    pr = Cm.Problem("sequential"); ev = EB.Ev(pr.cfg, pr.Ct, pr.dt, 5, 0.3)
    X = np.random.default_rng(seed).random((n, ev.d))
    return [ev.describe(x) for x in X], ev, X, pr


def f_design_space():
    D, *_ = random_designs(12, seed=3)
    f, axs = fig((12.13, 2.9), nrows=2, ncols=6) if MODE == "slide" else fig("wide", nrows=3, ncols=4)
    for ax, d in zip(axs.ravel(), D):
        section(ax, d)
    save(f, "design_space")


def f_mapping():
    d = json.load(open(f"{FAB}/presentation/data/check_3d.json"))
    r = d["sequential"]; t = np.asarray(r["t"]); Cx = np.asarray(r["exact"]["C"]); Cv = np.asarray(r["vox"]["0.1"]["C"])
    sz = (9.25, 4.25) if MODE == "slide" else "full"
    f, (a, b) = fig(sz, ncols=2, gridspec_kw=dict(width_ratios=[1.6, 1]))
    m = Cx.max()
    a.plot(t, Cx[:, 0] / m, color=LIME, lw=LW, label="exact, lime"); a.plot(t, Cx[:, 1] / m, color=LAV, lw=LW, label="exact, lavender")
    a.plot(t, Cv[:, 0] / m, color="black", lw=LW * 0.5, ls="--", label="3D voxels")
    a.plot(t, Cv[:, 1] / m, color="black", lw=LW * 0.5, ls="--")
    a.set_xlabel("time (s)"); a.set_ylabel("mouth air (rel.)"); a.set_xlim(0, 40); a.legend(fontsize=sm(2), loc="upper right")
    for k, tg in enumerate(TG):
        dx = [0.2, 0.15, 0.1]; e = [d[tg]["vox"][str(x)]["maxdiff_rel"] * 100 for x in dx]
        b.loglog(dx, e, marker="o", color=[C["ours"], GR[1], GR[0], GR[2]][k], lw=LW * 0.6)
    b.loglog([0.1, 0.2], [4, 8], color="black", ls=":", lw=LW * 0.5)
    if MODE == "slide":   # end labels (sequential and alternating end within 6% of each other: one label)
        for y, lab in ((9.4, "seq., alt."), (7.0, "slope 1 (dotted)"), (5.1, "lav. first"), (3.6, "burst")):
            b.text(0.21, y, lab, fontsize=FT, va="center")
        b.set_xlim(0.09, 0.5)
    else:
        b.text(0.105, 1.3, "dotted: slope 1", fontsize=sm(4))
    b.set_xlabel("voxel size (mm)"); b.set_ylabel("max diff. (% of peak)")
    b.set_xticks([0.1, 0.2] if MODE == "slide" else [0.1, 0.15, 0.2]); b.set_xticklabels(["0.1", "0.2"] if MODE == "slide" else ["0.1", "0.15", "0.2"]); b.minorticks_off()
    b.set_yticks([1, 3, 10]); b.set_yticklabels(["1", "3", "10"])
    save(f, "mapping_check")


def perfspace():
    p = f"{FAB}/presentation/data/perfspace.json"
    if os.path.exists(p):
        return json.load(open(p))
    sys.path.insert(0, f"{FAB}/sim")
    import exact_bl as EB, robust as RB, optimize as O, jax.numpy as jnp
    D, ev, X, pr = random_designs(2000, seed=11)
    import shell_exact as SE
    curves, _ = SE.make(pr.cfg)
    L = ev(X); out = dict(loss=L.tolist(), f2=[])
    for d in D:
        th, mats, doses = SE.from_desc(d)
        Cc = np.asarray(curves(th, mats, doses)); out["f2"].append([float(v) for v in RB.f2_of(Cc, np.asarray(pr.Ct), pr.t, pr.dt)])
    json.dump(out, open(p, "w")); return out


def f_objectives():
    ps = perfspace(); f2 = np.asarray(ps["f2"]); ck = json.load(open(f"{RUNS}/e30/checkup.json"))["compare"]
    f, ax = fig((8.6, 4.4) if MODE == "slide" else "full")
    ax.axvspan(50, 100, ymin=0, ymax=1, color=C["ours"], alpha=0.0)
    ax.fill_between([50, 100], 50, 100, color=C["ours2"], alpha=0.25, lw=0)
    ax.text(75, 93, "both f2 ≥ 50", ha="center", fontsize=sm(2))
    ax.scatter(f2[:, 0], f2[:, 1], s=8 if MODE == "slide" else 2, color=GR[0], alpha=0.5, lw=0, label="random (QP doses)")
    for k, mk in (("(a) mixed matrix", "s"), ("(b) coated particle", "^")):
        v = ck[k]["f2"]; ax.scatter(*v, marker=mk, s=120 if MODE == "slide" else 20, color="black", zorder=5,
                                    label=k[4:])
    r = recipe("sequential")["f2"]
    ax.scatter(*r, marker="*", s=400 if MODE == "slide" else 60, color=C["ours"], zorder=6, label="our design")
    ax.set_xlabel("f2, lime"); ax.set_ylabel("f2, lavender"); ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    lg = ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=sm(2) if MODE == "slide" else sm(1), borderaxespad=0.2, handletextpad=0.2)
    lg.legend_handles[0].set_sizes([80 if MODE == "slide" else 12]); lg.legend_handles[0].set_alpha(1)
    ax.annotate("better", (92, 70), (62, 58), fontsize=sm(2), arrowprops=dict(arrowstyle="->", color="black", lw=1.5))
    save(f, "objectives_space")


def load_e34(m, t):
    return [json.load(open(p)) for p in sorted(glob.glob(f"{RUNS}/e34/{m}_{t}_s*.json"))]


def load_ours(t, n=1):
    return [json.load(open(p)) for p in sorted(glob.glob(f"{RUNS}/e30/core/{AB[t]}_K5_t0.3_n{n}_s*.json"))]


def curve_ours(t):
    R = load_ours(t); x = np.arange(len(R[0]["trace"])) * 50 + 1
    return x, np.asarray([r["trace"] for r in R])


def curve_e34(m, t, grid):
    R = load_e34(m, t); out = []
    for r in R:
        xi = np.asarray(r["trace_idx"]) + (1 if m != "pillcode" else 0); y = np.asarray(r["trace"])
        out.append(np.interp(grid, xi, y, left=np.nan))
    return np.asarray(out)


METH = [("random_bl", "random + QP", GR[0], "-"), ("sobol_bl", "Sobol + QP", GR[2], "-"),
        ("cmaes_full", "CMA-ES, no QP", GR[1], "--"), ("pillcode", "gradient density\n(PILL-CoDe-style)", "black", ":")]


def f_convergence(t="sequential", name="convergence"):
    f, ax = fig((5.92, 5.0) if MODE == "slide" else "half")
    x, Y = curve_ours(t); grid = x
    for m, lab, col, ls in METH:
        if not load_e34(m, t):
            continue
        Z = curve_e34(m, t, grid)
        F.band(ax, grid, Z, col, lab, lo=0, hi=100, ls=ls, lw=LW * 0.8, alpha=0.12)
    F.band(ax, grid, Y, C["ours"], "ours: CMA-ES + QP", lo=0, hi=100, lw=LW)
    ck = json.load(open(f"{RUNS}/e30/checkup.json"))["compare"]
    if t == "sequential":
        ax.axhline(ck["(b) coated particle"]["loss"], color="black", ls="--", lw=LW * 0.5)
        ax.text(grid[-1], ck["(b) coated particle"]["loss"] * 0.88, "coated particle", ha="right", va="top", fontsize=sm(2))
    ax.set_yscale("log"); ax.set_xlabel("designs evaluated"); ax.set_ylabel("best loss so far")
    ax.set_xlim(0, 3500); ax.legend(fontsize=sm(4) if MODE == "slide" else sm(1), loc="upper right", labelspacing=0.25, handlelength=1.6, borderaxespad=0.1)
    save(f, name)


def summary_table():
    rows = {}
    for t in TG:
        rows[(t, "ours")] = [r["loss"] for r in load_ours(t)]
        rows[(t, "ours_n4")] = [r["loss"] for r in load_ours(t, 4)]
        for m, *_ in METH:
            rows[(t, m)] = [r["loss"] for r in load_e34(m, t)]
    return rows


def f_comparison():
    rows = summary_table()
    f, ax = fig("full" if MODE == "slide" else "full")
    meths = [("ours_n4", "ours, 4 doses per coat", C["ours2"], "o"), ("ours", "ours, 1 dose per coat", C["ours"], "o")] + \
        [(m, l, c, mk) for (m, l, c, _), mk in zip(METH, ["s", "D", "v", "^"])]
    for i, t in enumerate(TG):
        for j, (m, lab, col, mk) in enumerate(meths):
            v = np.asarray(rows[(t, m)])
            if not len(v):
                continue
            y = i + (j - 2.5) * 0.14
            ax.plot([v.min(), v.max()], [y, y], color=col, lw=LW * 0.6)
            ax.plot(np.median(v), y, marker=mk, color=col, ms=10 if MODE == "slide" else 4, ls="none",
                    label=lab.replace("\n", " ") if i == 0 else None)
    ax.set_yticks(range(4)); ax.set_yticklabels([TN[t].replace(" then ", "\nthen ").replace("lavender ", "lavender\n") for t in TG])
    ax.invert_yaxis(); ax.set_xscale("log"); ax.set_xlabel("final loss, median and range of 10 seeds (lower is better)")
    ax.legend(fontsize=FT if MODE == "slide" else sm(1), loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(f, "comparison_targets")


def f_results():
    r = recipe("sequential"); tt, Ct = target_curves("sequential")
    sys.path.insert(0, f"{FAB}/sim")
    import common as Cm, exact_bl as EB
    pr = Cm.Problem("sequential"); Cc = np.asarray(EB.exact_curves(r["design"], pr.cfg))
    f, ax = fig((5.92, 5.0) if MODE == "slide" else "half")
    for a, col, ls, lab in ((0, LIME, "-", "lime"), (1, LAV, "-", "lavender")):
        ax.plot(tt, Cc[:, a] / Ct[:, a].max(), color=col, lw=LW)
        ax.plot(tt, Ct[:, a] / Ct[:, a].max(), color="black", lw=LW * 0.5, ls="--")
    for a, col in ((0, LIME), (1, LAV)):
        ax.axvline(r["onset"][a], color=col, lw=LW * 0.4, ls=":")
    ax.text(r["onset"][1] + 0.7, 0.05, f"onset {r['onset'][1]:.1f} s", fontsize=sm(2))
    ax.text(r["onset"][0] + 0.7, 1.15, f"onset {r['onset'][0]:.1f} s", fontsize=sm(2))
    ax.set_xlim(0, 45); ax.set_ylim(0, 1.25); ax.set_xlabel("time (s)"); ax.set_ylabel("mouth air (rel. to target peak)")
    ax.text(6.5, 0.62, "lime", color="black", fontsize=FT); ax.text(26, 0.62, "lavender", fontsize=FT)
    ax.text(27, 0.95, "target (dashed)", fontsize=sm(2))
    save(f, "results_sequential")


def f_recipes():
    if MODE != "slide":
        f, axs = fig("full", ncols=4)
        for ax, t in zip(axs, TG):
            r = recipe(t); section(ax, r["design"]); ax.set_title(f"{TN[t]}\nloss {r['loss']:.4f}", fontsize=sm(2))
        save(f, "recipes_all")
        return
    # slide: each recipe's half section above its predicted curves (exact solver) against the dashed target
    sys.path.insert(0, f"{FAB}/sim")
    import common as Cm, exact_bl as EB
    f, axs = fig("full", nrows=2, ncols=4, gridspec_kw=dict(height_ratios=[1, 1.3]))
    for k, t in enumerate(TG):
        r = recipe(t); section(axs[0, k], r["design"]); axs[0, k].set_title(f"{TN[t]}\nloss {r['loss']:.4f}", fontsize=sm(2))
        tt, Ct = target_curves(t); Cc = np.asarray(EB.exact_curves(r["design"], Cm.Problem(t).cfg)); a = axs[1, k]
        for j, col in ((0, LIME), (1, LAV)):
            a.plot(tt, Cc[:, j] / Ct[:, j].max(), color=col, lw=LW * 0.8)
            a.plot(tt, Ct[:, j] / Ct[:, j].max(), color="black", lw=LW * 0.4, ls="--")
        a.set_xlim(0, 45); a.set_ylim(0, 1.25); a.set_xticks([0, 20, 40]); a.set_xlabel("time (s)")
        a.set_yticks([0, 1] if k == 0 else []); a.spines[["top", "right"]].set_visible(False)
    axs[1, 0].set_ylabel("mouth air")
    save(f, "recipes_all")


def f_eaters(slot="right", name="backup_eaters"):
    # E30b on the exact solver, 256 fresh eaters (sim/EXPERIMENTS.md, E30b table and text)
    f, ax = fig(slot)
    names = ["sequential", "lavender\nfirst", "alternating"]; one = [30, 27, 18]; chart = [42, 41, 30]
    x = np.arange(3); w = 0.36
    b1 = ax.bar(x - w / 2 - 0.01, one, w, color=GR[0]); b2 = ax.bar(x + w / 2 + 0.01, chart, w, color=C["ours"])
    for xi, v in zip(x - w / 2, one): ax.text(xi, v + 1, f"{v}%", ha="center", fontsize=FT)
    for xi, v in zip(x + w / 2, chart): ax.text(xi, v + 1, f"{v}%", ha="center", fontsize=FT)
    b1.set_label("one capsule"); b2.set_label("3x2 size chart"); ax.legend(loc="upper right")
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 55); ax.grid(axis="x", visible=False)
    ax.set_ylabel("simulated eaters who pass (%)" if slot == "right" else "eaters who pass (%)")
    save(f, name)


def f_future_eaters():
    """Future work slide: the same E30b data, drawn for the space under the flow diagram."""
    if MODE == "slide":
        f_eaters((8.0, 4.25), "future_eaters")


def f_dosing():
    # E32b: pass probability at the typical eater under 15% coat-thickness variation, range over targets
    f, ax = fig("right")
    labs = ["dose by bath\nconcentration", "dose by\nmetered mass"]; lo, hi = [8, 82], [25, 95]
    for i in range(2):
        ax.bar(i, hi[i] - lo[i], 0.5, bottom=lo[i], color=[GR[0], C["ours"]][i])
        ax.text(i, hi[i] + 2, f"{lo[i]}–{hi[i]}%", ha="center", fontsize=FS)
    ax.set_xticks([0, 1]); ax.set_xticklabels(labs); ax.set_ylim(0, 105); ax.set_xlim(-0.6, 1.6); ax.grid(axis="x", visible=False)
    ax.set_ylabel("pass probability (%)\nrange over the four targets")
    save(f, "backup_dosing")


def f_cracks():
    f, ax = fig("right")
    names = ["sequential", "lavender\nfirst", "alternating", "burst then\nsustain"]
    intact = [0.0140, 0.0093, 0.0200, 0.0210]; cracked = [0.0166, 0.0432, 0.0720, 0.0721]; robust = [0.0153, 0.0152, 0.0415, 0.0491]
    x = np.arange(4); w = 0.27
    ax.bar(x - w, intact, w, color=C["ours2"], label="intact")
    ax.bar(x, cracked, w, color=GR[0], label="cracked, exact optimum")
    ax.bar(x + w, robust, w, color=C["ours"], label="cracked, robust design")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=sm(2)); ax.set_ylabel("expected loss"); ax.legend(fontsize=sm(2), loc="upper left")
    if MODE == "slide":
        ax.set_ylim(0, 0.105)
    save(f, "backup_cracks")


NOV = f"{RUNS}/novelty"
TG4 = [("sequential", "seq", "sequential"), ("lavender_first", "lav", "lavender\nfirst"),
       ("burst_then_sustain", "bur", "burst\nthen sustain"), ("alternating", "alt", "alternating")]


def certificate_data():
    """Per target: certified lower bound (branch and bound), best design found (any K), 5-coat recipe loss,
    and the bound for any release mechanism (clearance only). Source: E35, runs/v2/novelty."""
    n1 = json.load(open(f"{NOV}/n1_nominal.json"))["nominal"]; ver = json.load(open(f"{NOV}/r2_verify.json"))
    out = []
    for tn, t3, lab in TG4:
        bb = json.load(open(f"{NOV}/r2_bnb_{t3}.json"))
        best = min([bb["UB_known"]] + [v["loss_shell_exact"] for k, v in ver.items() if k.startswith(t3)])
        out.append(dict(target=tn, label=lab, lb=bb["global_LB"], best=best, k5=n1[tn]["recipe_K5_loss"],
                        any_mech=n1[tn]["clearance_only"]["lb"]))
    return out


def f_results_table():
    """Slide-only table of the final numbers of the four recipes (recipes_exact/*_K5.json). Burst fails lime f2, and
    the certified bound (E17) caps it at 47.4."""
    if MODE != "slide":
        return
    f, ax = fig((5.92, 5.0)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    xs = [0.0, 0.45, 0.72, 1.0]
    names = {"sequential": "sequential", "lavender_first": "lavender first", "burst_then_sustain": "burst",
             "alternating": "alternating"}
    for x, h, ha in zip(xs, ["target", "loss", "f2 lime/lav.", "pass"], ["left", "center", "center", "right"]):
        ax.text(x, 0.93, h, fontsize=FT, fontweight="bold", ha=ha, va="center")
    ax.plot([0, 1], [0.87, 0.87], color="black", lw=1.5)
    ys = [0.75, 0.58, 0.41, 0.24]
    for t, y in zip(TG, ys):
        r = recipe(t); ok = all(v >= 50 for v in r["f2"])
        cells = [names[t], f"{r['loss']:.4f}", f"{r['f2'][0]:.0f} / {r['f2'][1]:.0f}", "yes" if ok else "no*"]
        for x, c, ha in zip(xs, cells, ["left", "center", "center", "right"]):
            ax.text(x, y, c, fontsize=FT, ha=ha, va="center")
        ax.plot([0, 1], [y - 0.085, y - 0.085], color=GR[1], lw=0.8)
    ax.text(0, 0.05, "* no capsule can pass: lime f2 ≤ 47.4", fontsize=FT, ha="left", va="center", color="#444444")
    save(f, "results_table")


def f_certificate():
    if MODE == "slide":
        return f_certificate_slide()
    f, ax = fig("wide")
    d = certificate_data(); ms = 12 if MODE == "slide" else 6
    for i, r in enumerate(d):
        y = len(d) - 1 - i
        ax.plot([r["lb"], r["best"]], [y, y], color="black", lw=1.2)
        ax.plot(r["lb"], y, "o", color="black", ms=ms, zorder=4)
        ax.plot(r["k5"], y, "D", mfc="white", mec=C["ours"], mew=1.5, ms=ms * 0.85, zorder=4)
        ax.plot(r["best"], y, "D", color=C["ours"], ms=ms * 0.85, zorder=5)
        ax.text(r["best"] * 1.03, y + 0.22, f"×{r['best'] / r['lb']:.3f}", fontsize=sm(1), va="bottom")
    ax.set_yticks(range(len(d))); ax.set_yticklabels([r["label"] for r in d][::-1])
    ax.set_xscale("log"); ax.set_ylim(-0.6, len(d) - 0.3)
    ax.set_xlabel("loss at the typical eater (lower is better)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}" if round(v / 10 ** np.floor(np.log10(v))) in (2, 3, 5) else ""))
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", color="black", ls="", ms=ms * 0.8, label="proved lower bound"),
         Line2D([], [], marker="D", color=C["ours"], ls="", ms=ms * 0.7, label="best design found"),
         Line2D([], [], marker="D", mfc="white", mec=C["ours"], ls="", ms=ms * 0.7, label="5-coat recipe")]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(1.01, 0.0), frameon=False, fontsize=sm(1))
    save(f, "certificate")


def f_certificate_slide():
    f, ax = fig((5.92, 5.0))
    d = certificate_data(); ms = 12
    for i, r in enumerate(d):
        y = len(d) - 1 - i
        ax.plot([r["lb"], r["best"]], [y, y], color="black", lw=1.2)
        ax.plot(r["lb"], y, "o", color="black", ms=ms, zorder=4)
        ax.plot(r["k5"], y, "D", mfc="white", mec=C["ours"], mew=1.5, ms=ms * 0.85, zorder=4)
        ax.plot(r["best"], y, "D", color=C["ours"], ms=ms * 0.85, zorder=5)
        ax.text(r["best"] * 1.03, y + 0.2, f"×{r['best'] / r['lb']:.3f}", fontsize=FT, va="bottom")
    ax.set_yticks(range(len(d))); ax.set_yticklabels([r["label"] for r in d][::-1])
    ax.set_xscale("log"); ax.set_ylim(-0.6, len(d) + 1.5)
    ax.set_xlabel("loss (lower is better)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}" if round(v / 10 ** np.floor(np.log10(v))) in (2, 3, 5) else ""))
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", color="black", ls="", ms=ms * 0.8, label="proved bound"),
         Line2D([], [], marker="D", color=C["ours"], ls="", ms=ms * 0.7, label="best found"),
         Line2D([], [], marker="D", mfc="white", mec=C["ours"], ls="", ms=ms * 0.7, label="5-coat recipe")]
    ax.legend(handles=h, loc="upper left", ncol=1, frameon=False, fontsize=FT, borderaxespad=0.1, handletextpad=0.2)
    save(f, "certificate")


def f_timing_map():
    rows = sum([json.load(open(x)) for x in sorted(glob.glob(f"{NOV}/r2_map_*.json"))], [])
    g = [r for r in rows if r["kind"] == "grid"]
    f, ax = fig((8.6, 4.8) if MODE == "slide" else "wide")
    ms = 13 if MODE == "slide" else 6
    for r in g:
        if r["certified_impossible"]:
            ax.plot(r["tL"], r["delay"], "s", color="#BDBDBD", ms=ms, mec="none")
        elif r["achieved_pass"]:
            ax.plot(r["tL"], r["delay"], "s", color=C["ours"], ms=ms, mec="none")
        else:
            ax.plot(r["tL"], r["delay"], "s", mfc="white", mec="black", ms=ms * 0.9, mew=1)
    # the two named targets get their own markers, named in the legend, so no label covers a square
    MK = {"proposal": ("D", 1.1), "sequential": ("*", 1.6)}
    for r in rows:
        if r["kind"] != "grid":
            mk, s = MK["proposal" if r["kind"] == "proposal" else "sequential"]
            ax.plot(r["tL"], r["delay"], mk, color="black", mec="white", ms=ms * s, zorder=5)
    ax.set_xlabel("lime peak time (s)"); ax.set_ylabel("lavender delay (s)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="s", color=C["ours"], ls="", ms=ms * 0.7, label="a 5-coat capsule passes"),
         Line2D([], [], marker="s", color="#BDBDBD", ls="", ms=ms * 0.7, label="proved impossible"),
         Line2D([], [], marker="s", mfc="white", mec="black", ls="", ms=ms * 0.7, label="open"),
         Line2D([], [], marker="*", color="black", ls="", ms=ms * 1.1, label="sequential target"),
         Line2D([], [], marker="D", color="black", ls="", ms=ms * 0.7, label="proposal's target")]
    ax.legend(handles=h, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=sm(1))
    ax.grid(False)
    save(f, "timing_map")


def f_results_video():
    """Results slide video (slide mode only): the sequential capsule erodes (half cross-section, cut at the exact
    front depth) while its mouth-air curves draw in against the target. 0 to 45 s of mouth time in 12 s of video,
    then a 2.5 s hold on the finished figure (also the poster). Writes figures/results_sequential.mp4 + _poster.png."""
    if MODE != "slide":
        return
    import dataclasses, imageio_ffmpeg
    sys.path.insert(0, f"{FAB}/sim")
    import common as Cm, exact_bl as EB, shell_exact as SE
    r = recipe("sequential"); desc0 = r["design"]
    pr = Cm.Problem("sequential", dataclasses.replace(Cm.Problem("sequential").cfg, n_out=360)); cfg = pr.cfg
    tt = np.asarray(pr.t); Ct = np.asarray(pr.Ct); Cc = np.asarray(EB.exact_curves(desc0, cfg))
    th = np.array([c["thickness_mm"] for c in desc0], np.float32); mats = np.array([SE.MATS.index(c["material"]) for c in desc0])
    dep = np.asarray(SE.front_depth(th, mats, SE.rates_of(cfg), cfg)); R = cfg.R_cap
    nl, nv = Ct[:, 0].max(), Ct[:, 1].max()
    D = np.minimum(np.concatenate([[0], np.cumsum(th)]), R); D[-1] = R

    def left_desc(d):   # coats still there when the front is d mm deep (the core keeps its key 'thickness' = rest)
        out = []
        for k, c in enumerate(desc0):
            if D[k + 1] <= d and k < len(desc0) - 1:
                continue
            c2 = dict(c); c2["thickness_mm"] = D[k + 1] - max(d, D[k]); out.append(c2)
        return out

    fps, T_end, play, hold = 25, 45.0, 12.0, 2.5
    times = list(np.linspace(0, T_end, int(play * fps))) + [T_end] * int(hold * fps)
    F.style(); f = plt.figure(figsize=(5.92, 5.0))
    gs = f.add_gridspec(2, 1, height_ratios=[1.0, 1.45], hspace=0.12, left=0.15, right=0.97, top=0.98, bottom=0.14)
    axs, axc = f.add_subplot(gs[0]), f.add_subplot(gs[1])
    dpi = 200; W, H = int(5.92 * dpi) // 2 * 2, int(5.0 * dpi) // 2 * 2
    out = f"{OUT}/results_sequential.mp4"
    wr = imageio_ffmpeg.write_frames(out, (W, H), fps=fps, codec="libx264", pix_fmt_out="yuv420p", quality=8, macro_block_size=2,
                                     output_params=["-movflags", "+faststart"])
    wr.send(None)

    def draw(t):
        axs.clear(); axc.clear()
        d = float(np.interp(t, np.concatenate([[0], tt]), np.concatenate([[0], dep]))) if t > 0 else 0.0
        if d < R - 1e-3:
            section(axs, left_desc(d), R=R - d)
        axs.add_patch(Wedge((0, 0), R, 0, 180, width=0.0001, facecolor="none", edgecolor=GR[0] if isinstance(GR, list) else "#7F7F7F", lw=1.2, ls="--"))
        axs.set_xlim(-R * 1.02, R * 1.02); axs.set_ylim(-0.2, R * 1.08); axs.set_aspect("equal"); axs.axis("off")
        axs.text(-R * 1.6, R * 0.85, f"t = {t:4.1f} s", fontsize=FS, family="monospace" if False else None)
        m = tt <= t + 1e-9
        axc.plot(tt, Ct[:, 0] / nl, color="black", lw=LW * 0.5, ls="--"); axc.plot(tt, Ct[:, 1] / nv, color="black", lw=LW * 0.5, ls="--")
        axc.plot(tt[m], Cc[m, 0] / nl, color=LIME, lw=LW); axc.plot(tt[m], Cc[m, 1] / nv, color=LAV, lw=LW)
        axc.axvline(t, color="#B3B3B3", lw=1.2)
        axc.text(6.5, 0.62, "lime", fontsize=FT); axc.text(26, 0.62, "lavender", fontsize=FT); axc.text(27, 0.97, "target (dashed)", fontsize=sm(2))
        axc.set_xlim(0, T_end); axc.set_ylim(0, 1.25); axc.set_xlabel("time in mouth (s)", fontsize=FS); axc.set_ylabel("mouth air", fontsize=FS)
        axc.tick_params(labelsize=FT); axc.spines[["top", "right"]].set_visible(False)

    for i, t in enumerate(times):
        if i > 0 and t == times[i - 1]:
            wr.send(frame); continue
        draw(t); f.set_dpi(dpi); f.canvas.draw()
        frame = np.ascontiguousarray(np.asarray(f.canvas.buffer_rgba())[:H, :W, :3]); wr.send(frame)
    wr.close()
    f.savefig(f"{OUT}/results_sequential_poster.png", dpi=dpi); plt.close(f)
    print("saved", out, f"{os.path.getsize(out) / 1e6:.1f} MB, {len(times) / fps:.1f} s")


def f_final3d():
    """The 3D render of the final sequential capsule, cropped, for the conclusions slide (slide mode only)."""
    if MODE != "slide":
        return
    from PIL import Image
    im = Image.open(f"{OUT}/capsule3d_render.png"); bb = im.getchannel("A").point(lambda a: 255 if a > 5 else 0).getbbox()
    im = im.crop(bb); pad = 40; out = Image.new("RGBA", (im.width + 2 * pad, im.height + 2 * pad), (255, 255, 255, 0))
    out.paste(im, (pad, pad)); out.save(f"{OUT}/capsule3d_final.png", dpi=(200, 200)); print("saved", f"{OUT}/capsule3d_final.png")


ALL = dict(title=f_title, motivation=f_motivation, representation=f_representation, design_space=f_design_space,
           mapping=f_mapping, objectives=f_objectives, convergence=f_convergence, comparison=f_comparison,
           results=f_results, recipes=f_recipes, eaters=f_eaters, dosing=f_dosing, cracks=f_cracks,
           certificate=f_certificate, results_table=f_results_table, timing_map=f_timing_map, results_video=f_results_video, final3d=f_final3d, io=f_io, future_eaters=f_future_eaters)
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for k, fn in ALL.items():
        if not ONLY or k in ONLY:
            fn()
