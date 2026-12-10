"""E30 step 2 analysis: nominal-eater re-optimization on the exact solver (runs/v2/e30/core/*.json).
Re-tests H2 (loss roughly doubles per process step, E4) and H3 (knee at 4-5 coats, E6), reports the seed
spread (E6b question: does one cmaes_bl run find the best basin?), whether graded doses within a coat help
(nsub 4 vs 1), and writes the new recipes (best of 10 seeds, K = 5, t_min 0.3) to runs/v2/recipes_exact/.
Old numbers: runs/v2/e4_resolution_*.json and runs/v2/e6_pareto.json (old solver, 3 seeds, median),
re-scored here with the exact solver as well (old design, exact physics)."""
import glob, json, os, collections
import numpy as np
import common as Cm, exact_bl as EB, optimize as O, robust as RB, jax.numpy as jnp

T = ["sequential", "lavender_first", "burst_then_sustain", "alternating"]
R = collections.defaultdict(list)
for f in glob.glob("runs/v2/e30/core/*.json"):
    r = json.load(open(f)); R[(r["target"], r["K"], r["t_min"], r["nsub"])].append(r)


def stat(rs):
    L = np.array([r["loss"] for r in rs]); f2 = np.array([min(r["f2"]) for r in rs])
    return dict(n=len(rs), best=float(L.min()), median=float(np.median(L)), worst=float(L.max()),
                within2=float((L <= L.min() + 0.002).mean()), pass_best=bool(f2[np.argmin(L)] >= 50))


def old_rescored(rows, tn):
    """Old designs (old solver) scored with the exact solver at the nominal eater."""
    pr = Cm.Problem(tn); out = []
    for r in rows:
        C = EB.exact_curves(r["design"], pr.cfg); out.append(float(O.curve_loss(jnp.asarray(C), pr.Ct, pr.dt)))
    return out


old6 = json.load(open("runs/v2/e6_pareto.json"))
old4 = sum([json.load(open(f)) for f in glob.glob("runs/v2/e4_resolution_*.json")], [])
out = dict(E6={}, E4={}, graded={}, recipes={})
lines = ["## E6 on the exact solver: loss vs number of coats (t_min 0.3; best / median / worst of seeds; old = old solver median, old design re-scored exactly)", "",
         "| K | " + " | ".join(T) + " |", "|---|" + "---|" * len(T)]
for K in (2, 3, 4, 5, 6, 8):
    row = [str(K)]
    for tn in T:
        rs = R.get((tn, K, 0.3, 1), [])
        if not rs: row.append("pending"); continue
        s = stat(rs); o = [r for r in old6 if r["target"] == tn and r["K"] == K]
        ore = old_rescored(o, tn) if o else []
        s["old_median_oldsolver"] = float(np.median([r["loss"] for r in o])) if o else None
        s["old_median_exact"] = float(np.median(ore)) if ore else None
        out["E6"][f"{tn}|{K}"] = s
        row.append(f"{s['best']:.3f} / {s['median']:.3f} / {s['worst']:.3f} (n {s['n']}; old {s['old_median_oldsolver']:.3f} -> exact {s['old_median_exact']:.3f})" if o else f"{s['best']:.3f} / {s['median']:.3f}")
    lines.append("| " + " | ".join(row) + " |")
lines += ["", "## E4 on the exact solver: loss vs minimum coat thickness (K 8; 6 at 0.8 mm, 4 at 1.2 mm, as the old E4; best / median)", "",
          "| t_min (mm) | " + " | ".join(T) + " |", "|---|" + "---|" * len(T)]
for tm in (0.1, 0.2, 0.3, 0.5, 0.8, 1.2):
    row = [str(tm)]
    for tn in T:
        rs = R.get((tn, {0.8: 6, 1.2: 4}.get(tm, 8), tm, 1), [])  # K must fit: K * t_min <= R (as the old E4)
        if not rs: row.append("pending"); continue
        s = stat(rs); o = [r for r in old4 if r["target"] == tn and abs(r["t_min"] - tm) < 1e-9]
        s["old_median_oldsolver"] = float(np.median([r["loss"] for r in o])) if o else None
        out["E4"][f"{tn}|{tm}"] = s
        row.append(f"{s['best']:.3f} / {s['median']:.3f} (old {s['old_median_oldsolver']:.3f})" if o else f"{s['best']:.3f} / {s['median']:.3f}")
    lines.append("| " + " | ".join(row) + " |")
lines += ["", "## Graded doses within a coat (K 5, t_min 0.3): nsub 1 vs 4, best / median", ""]
os.makedirs("runs/v2/recipes_exact", exist_ok=True)
for tn in T:
    a, b = R.get((tn, 5, 0.3, 1), []), R.get((tn, 5, 0.3, 4), [])
    if a and b:
        sa, sb = stat(a), stat(b); out["graded"][tn] = dict(n1=sa, n4=sb)
        lines.append(f"- {tn}: uniform {sa['best']:.4f} / {sa['median']:.4f}, graded {sb['best']:.4f} / {sb['median']:.4f}")
    if a:
        best = min(a, key=lambda r: r["loss"])
        json.dump(dict(target=tn, source=f"e30 core, best of {len(a)} seeds (seed {best['seed']})", solver="shell_exact",
                       loss=best["loss"], f2=best["f2"], onset=best["onset"], peak=best["peak"], design=best["design"]),
                  open(f"runs/v2/recipes_exact/{tn}_K5.json", "w"), indent=1)
        out["recipes"][tn] = dict(seed=best["seed"], loss=best["loss"], f2=best["f2"], onset=best["onset"], peak=best["peak"], n=len(a))
        lines.append(f"  recipe ({len(a)} seeds): seed {best['seed']}, loss {best['loss']:.4f}, f2 {best['f2'][0]:.0f}/{best['f2'][1]:.0f}, onsets {best['onset'][0]:.1f}/{best['onset'][1]:.1f} s, peaks {best['peak'][0]:.0f}/{best['peak'][1]:.0f} s")
json.dump(out, open("runs/v2/e30/core_summary.json", "w"), indent=1)
open("runs/v2/e30/core_tables.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
cols = dict(zip(T, ("#c2410c", "#7c3aed", "#0f766e", "#2563eb")))
for tn in T:
    Ks = [K for K in (2, 3, 4, 5, 6, 8) if f"{tn}|{K}" in out["E6"]]
    if Ks:
        b = [out["E6"][f"{tn}|{K}"]["best"] for K in Ks]; m = [out["E6"][f"{tn}|{K}"]["median"] for K in Ks]
        axs[0].plot(Ks, b, "o-", color=cols[tn], label=tn.replace("_", " ")); axs[0].plot(Ks, m, ":", color=cols[tn])
    tms = [tm for tm in (0.1, 0.2, 0.3, 0.5, 0.8, 1.2) if f"{tn}|{tm}" in out["E4"]]
    if tms:
        axs[1].plot(tms, [out["E4"][f"{tn}|{tm}"]["best"] for tm in tms], "o-", color=cols[tn])  # K = 8, 6, 4
axs[0].set_xlabel("number of coats K (t_min 0.3 mm)"); axs[0].set_ylabel("loss, exact solver"); axs[0].legend(fontsize=7, frameon=False)
axs[0].set_title("E30/E6: solid = best of seeds, dotted = median", loc="left", fontsize=9)
axs[1].set_xlabel("minimum coat thickness (mm)"); axs[1].set_title("E30/E4: price of fabricability (K 8, best of seeds)", loc="left", fontsize=9)
for x, lab in ((0.15, "panning"), (0.3, "dip"), (0.8, "printing"), (1.2, "moulding")):
    axs[1].axvline(x, color="0.85", lw=0.8); axs[1].text(x, axs[1].get_ylim()[1] * 0.95, lab, fontsize=7, color="0.4", rotation=90, va="top")
plt.tight_layout(); plt.savefig("runs/v2/figs/e30_core.png", dpi=120)
