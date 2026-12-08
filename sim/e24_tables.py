"""E24: markdown tables from runs/v2/e24/validate.json and fracture.json -> runs/v2/e24/tables.md"""
import json, os
import numpy as np

V = json.load(open("runs/v2/e24/validate.json"))
L = []
p = L.append

p("## Analytic spheres (3D): max |released fraction - exact| over 0-60 s\n")
cases = ["gelatin_nobite", "gelatin_bite", "gelatin_over_cocoa_bite"]
dxs = sorted({r["dx"] for r in V["analytic"]}, reverse=True)
p("| case | " + " | ".join(f"dx {d}" for d in dxs) + " |")
p("|---" * (len(dxs) + 1) + "|")
for c in cases:
    p(f"| {c} | " + " | ".join(f"{r['max_err']:.4f}" for d in dxs for r in V["analytic"] if r["case"] == c and r["dx"] == d) + " |")
p(f"\nOctant vs full domain (dx 0.2): max relative curve difference {V['symmetry_rel_err']:.1e}.\n")
p("## Buried lime layer (1.25-1.75 mm deep, all gelatin, literature bite): t10 / t50 error (s) and max release error\n")
p("| solver | dx | t10 err (s) | t50 err (s) | max err |")
p("|---|---|---|---|---|")
for r in V["buried"]:
    p(f"| {r['solver']} | {r['dx']} | {r['t10'] - r['t10_exact']:+.2f} | {r['t50'] - r['t50_exact']:+.2f} | {r['max_err']:.3f} |")
p(f"\nExact: t10 = {V['buried'][0]['t10_exact']:.2f} s, t50 = {V['buried'][0]['t50_exact']:.2f} s.\n")

names = [d["name"] for d in V["designs"]]
recipes = [n for n in names if "recipe" in n]
p("## Grid convergence of 3D losses (5-coat recipes)\n")
p("| design | " + " | ".join(f"dx {d}" for d in V["dx3"]) + " | wall at finest (s) |")
p("|---" * (len(V["dx3"]) + 2) + "|")
for n in recipes:
    p(f"| {n} | " + " | ".join(f"{V['res3d'][f'{n}@{d}']['loss']:.4f}" for d in V["dx3"]) +
      f" | {V['res3d'][f'{n}@{min(V['dx3'])}']['wall_s']:.1f} |")
fin = min(V["dx3"])
p("\nMax |loss(dx) - loss(finest)| over all 24 designs, and runtime per forward run (octant, GPU shared with 14 BO jobs):\n")
p("| dx (mm) | voxels (octant) | max |dloss| | max |d onset| (s) | max |d f2| | median wall (s) |")
p("|---|---|---|---|---|---|")
for d in V["dx3"]:
    dl = [abs(V["res3d"][f"{n}@{d}"]["loss"] - V["res3d"][f"{n}@{fin}"]["loss"]) for n in names]
    do = [max(abs(a - b) for a, b in zip(V["res3d"][f"{n}@{d}"]["onset"], V["res3d"][f"{n}@{fin}"]["onset"])) for n in names]
    df = [max(abs(a - b) for a, b in zip(V["res3d"][f"{n}@{d}"]["f2"], V["res3d"][f"{n}@{fin}"]["f2"])) for n in names]
    w = np.median([V["res3d"][f"{n}@{d}"]["wall_s"] for n in names])
    p(f"| {d} | {V['res3d'][f'{names[0]}@{d}']['cells']:,} | {max(dl):.4f} | {max(do):.2f} | {max(df):.1f} | {w:.2f} |")

p("\n## 3D (finest) vs 2D on the same concentric designs: max / median |dloss| over 24 designs, max |d onset|, max |d f2|\n")
p("| 2D reference | max |dloss| | median |dloss| | max |d onset| (s) | max |d f2| |")
p("|---|---|---|---|---|")
refs = [(f"aroma_sim dx {d}", V["res2d"], d) for d in V["dx2"]] + \
       [(f"2D eikonal (indep) h {round(6.0 / nr, 3)}", V["resek"], 6.0 / nr) for nr in (60, 120)]
for lab, R, d in refs:
    dl = [abs(R[f"{n}@{d}"]["loss"] - V["res3d"][f"{n}@{fin}"]["loss"]) for n in names]
    do = [max(abs(a - b) for a, b in zip(R[f"{n}@{d}"]["onset"], V["res3d"][f"{n}@{fin}"]["onset"])) for n in names]
    df = [max(abs(a - b) for a, b in zip(R[f"{n}@{d}"]["f2"], V["res3d"][f"{n}@{fin}"]["f2"])) for n in names]
    p(f"| {lab} | {max(dl):.4f} | {np.median(dl):.4f} | {max(do):.2f} | {max(df):.1f} |")
p("\n3D resolution needed to agree with the converged references (independent 2D eikonal, h 0.05) within 0.003 loss:\n")
ek = V["resek"]
for d in V["dx3"]:
    dl = [abs(ek[f"{n}@0.05"]["loss"] - V["res3d"][f"{n}@{d}"]["loss"]) for n in names]
    p(f"- 3D dx {d}: max |dloss| vs eikonal h 0.05 = {max(dl):.4f}")

p("\n## Per design (loss / lime f2 / lavender f2 / onsets)\n")
p("| design | 2D aroma_sim dx 0.15 | 2D aroma_sim finest | 2D eikonal h 0.05 | 3D dx 0.1 | 3D finest |")
p("|---|---|---|---|---|---|")
f2d = min(V["dx2"])
fmt = lambda r: f"{r['loss']:.4f} / {r['f2'][0]:.0f} / {r['f2'][1]:.0f} / {r['onset'][0]:.1f}, {r['onset'][1]:.1f}"
for n in names:
    p(f"| {n} | {fmt(V['res2d'][f'{n}@0.15'])} | {fmt(V['res2d'][f'{n}@{f2d}'])} | {fmt(ek[f'{n}@0.05'])} | "
      f"{fmt(V['res3d'][f'{n}@0.1'])} | {fmt(V['res3d'][f'{n}@{fin}'])} |")

if os.path.exists("runs/v2/e24/fracture.json"):
    F = json.load(open("runs/v2/e24/fracture.json"))
    p(f"\n## Fracture demo (3D dx {F['dx']}): loss, f2 (lime/lav), onsets; re-dosed loss\n")
    p("| target | design | scenario | loss | f2 lime / lav | onset lime / lav (s) | max dev vs intact (lime / lav, at s) | re-dosed loss | re-dosed f2 |")
    p("|---|---|---|---|---|---|---|---|---|")
    for r in F["rows"]:
        for sc in ("intact", "half", "quarter", "octant", "offcentre"):
            x = r[sc]
            p(f"| {r['target']} | {r['design']} | {sc} | {x['loss']:.4f} | {x['f2'][0]:.0f} / {x['f2'][1]:.0f} | "
              f"{x['onset'][0]:.1f} / {x['onset'][1]:.1f} | {x['max_dev'][0]:.2f} / {x['max_dev'][1]:.2f} "
              f"(t {x['t_max_dev'][0]:.0f} / {x['t_max_dev'][1]:.0f}) | {x['redosed']['loss']:.4f} | "
              f"{x['redosed']['f2'][0]:.0f} / {x['redosed']['f2'][1]:.0f} |")
    p("\n2D aroma_sim (dx 0.15) on the same designs: " + "; ".join(
        f"{r['target']} {r['design']} {r['m2d']['loss']:.4f}" for r in F["rows"]))
open("runs/v2/e24/tables.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
