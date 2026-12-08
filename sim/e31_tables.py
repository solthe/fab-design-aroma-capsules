"""E31 tables -> runs/v2/e31/tables.md (from a_eval_*.json, b_eval.json, c/*/as_built.json)."""
import glob, json, os
import numpy as np
from scipy.stats import wilcoxon

L = []; p = L.append
ORDER = ["burst_then_sustain", "alternating", "sequential", "lavender_first"]

p("## E31a: held-out fracture sets (dx 0.1); expected = weighted over P(0..3 cracks) = .25/.35/.25/.15\n")
p("| target | design | nominal | train exp. | held-out exp. | n=1 | n=2 | n=3 | brittle-only exp. | pass share (exp.) |")
p("|---|---|---|---|---|---|---|---|---|---|")
H = {}
for tn in ORDER:
    f = f"runs/v2/e31/a_eval_{tn}.json"
    if not os.path.exists(f):
        continue
    R = json.load(open(f)); H[tn] = R
    for n, d in R["designs"].items():
        h = d["held"]
        p(f"| {tn} | {n} | {h['nominal']:.4f} | {d['train']['expected']:.4f} | {h['expected']:.4f} | {h['mean_n1']:.4f} | "
          f"{h['mean_n2']:.4f} | {h['mean_n3']:.4f} | {d['held_brittle']['expected']:.4f} | {h['pass_expected']:.2f} |")

p("\n## E31a hypotheses\n")
for tn, R in H.items():
    D = R["designs"]; ex = D["exact"]["held"]; rd = D["exact_redosed"]["held"]
    rob = {n: d for n, d in D.items() if n.startswith("robust") and not n.endswith("brittle")}
    p(f"- {tn}: H1 exact held-out expected / nominal = {ex['expected'] / ex['nominal']:.2f}x; "
      f"H2 re-dosing only: {100 * (1 - rd['expected'] / ex['expected']):+.0f}% expected loss")
    for n, d in rob.items():
        h = d["held"]
        p(f"  - {n}: H3 held-out expected {h['expected']:.4f} = {h['expected'] / ex['expected']:.2f}x exact; nominal "
          f"{h['nominal']:.4f} ({h['nominal'] - ex['nominal']:+.4f}); H4 held-out vs train {100 * (h['expected'] / d['train']['expected'] - 1):+.0f}%; "
          f"brittle-only {d['held_brittle']['expected'] / D['exact']['held_brittle']['expected']:.2f}x exact")
        if "eaters" in d and "eaters" in D["exact"]:
            a, b = np.asarray(D["exact"]["eaters"]["expected"]), np.asarray(d["eaters"]["expected"])
            st = wilcoxon(a, b)
            p(f"    H6 eaters: median expected {np.median(a):.4f} -> {np.median(b):.4f}; better for {np.mean(b < a) * 100:.0f}% of eaters; "
              f"Wilcoxon p = {st.pvalue:.1e}; pass share (exp.) {np.mean(D['exact']['eaters']['pass_expected']):.2f} -> "
              f"{np.mean(d['eaters']['pass_expected']):.2f}; nominal pass {np.mean(D['exact']['eaters']['pass_nominal']):.2f} -> "
              f"{np.mean(d['eaters']['pass_nominal']):.2f}")

p("\n## E31a designs (outside -> core; thickness mm, material, lime / lavender dose)\n")
for tn in ORDER:
    for f in sorted(glob.glob(f"runs/v2/e31/a/{tn}_s*.json")):
        r = json.load(open(f))
        p(f"- {os.path.basename(f)}: " + "; ".join(f"{c['thickness_mm']:.2f} {c['material']} {c['lime_mass']:.2f}/{c['lavender_mass']:.2f}"
                                                for c in r["design"]))
    if tn in H:
        b = json.load(open(H[tn]["baseline_file"]))
        p(f"- exact optimum ({os.path.basename(H[tn]['baseline_file'])}): " + "; ".join(
            f"{c['thickness_mm']:.2f} {c['material']} {c['lime_mass']:.2f}/{c['lavender_mass']:.2f}" for c in b["design"]))

if os.path.exists("runs/v2/e31/b_eval.json"):
    B = json.load(open("runs/v2/e31/b_eval.json"))
    p("\n## E31b: 3D designs (coats + pockets + channels), nominal loss; dx 0.05 re-evaluation with the designs' doses\n")
    p("| design | loss dx 0.1 | loss dx 0.05 | concentric start dx 0.05 | exact K5 | exact best K<=8 | f2 lime / lav | pockets | channels |")
    p("|---|---|---|---|---|---|---|---|---|")
    for f, r in B.items():
        fp, fc = r["features"]["pockets"], r["features"]["channels"]
        p(f"| {os.path.basename(f)} | {r['loss_dx01']:.4f} | {r['loss_dx005']:.4f} | {r['start_dx005']:.4f} | {r['exact_K5']:.4f} | "
          f"{r['exact_K8']:.4f} | {r['f2_dx005'][0]:.1f} / {r['f2_dx005'][1]:.1f} | {fp['n']} x r {fp['radius_mm']:.2f} @ {fp['depth_mm']:.2f} mm "
          f"{fp['material']} ({fp['lime_mass']:.2f}/{fp['lavender_mass']:.2f}) | {fc['n']} x r {fc['radius_mm']:.2f} to {fc['depth_mm']:.2f} mm "
          f"{fc['material']} ({fc['lime_mass']:.2f}/{fc['lavender_mass']:.2f}) |")
    rob = {f: r for f, r in B.items() if r["robust"] and "held" in r}
    if rob:
        p("\nRobust 3D designs on the held-out sets (dx 0.1):\n")
        for f, r in rob.items():
            p(f"- {os.path.basename(f)}: held-out expected {r['held']['expected']:.4f}, nominal {r['held']['nominal']:.4f}, "
              f"brittle-only {r['held_brittle']['expected']:.4f}")

for f in sorted(glob.glob("runs/v2/e31/c/*/as_built.json")):
    r = json.load(open(f))
    p(f"\n## E31c: {f}\n")
    p(f"designed {r['designed_loss']:.4f} -> as-built {r['as_built_loss']:.4f} (gap {r['gap']:+.4f}); f2 {np.round(r['f2_designed'], 1).tolist()} -> "
      f"{np.round(r['f2_as_built'], 1).tolist()}; aroma mass as built {np.round(r['aroma_mass_as_built_rel'], 3).tolist()}; "
      f"G-code {r['gcode_stats']}")
    p("inks: " + "; ".join(f"T{i['tool']} {i['material']} region {i['region']} lime {i['lime_mg_per_g']:.2f} / lav "
                           f"{i['lavender_mg_per_g']:.2f} mg/g" for i in r["inks"]))
open("runs/v2/e31/tables.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
