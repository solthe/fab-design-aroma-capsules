"""E34 analysis: final loss (median, min, max over 10 seeds) and both-f2>=50 count per method and target, with a
one-sided Mann-Whitney U test (ours lower) per baseline. Ours = E30 core cmaes_bl, K 5, t_min 0.3, 3500 designs.
Writes runs/v2/e34/summary.json and runs/v2/e34/table.md."""
import glob, json
import numpy as np
from scipy.stats import mannwhitneyu
AB = {"sequential": "seq", "lavender_first": "lav", "burst_then_sustain": "bur", "alternating": "alt"}
M = [("ours", "CMA-ES + exact dose QP (ours)"), ("ours_n4", "ours, graded doses (4 dose sub-shells per coat = 20 dose regions)"), ("random_bl", "random + QP"), ("sobol_bl", "Sobol + QP"),
     ("cmaes_full", "CMA-ES over doses too, no QP"), ("pillcode", "gradient density, PILL-CoDe-style (20 x 0.3 mm shells)")]
out = {}; lines = ["| method | " + " | ".join(AB) + " |", "|---|" + "---|" * 4]
for m, lab in M:
    row = [lab]
    for t, a in AB.items():
        fs = glob.glob(f"runs/v2/e30/core/{a}_K5_t0.3_n1_s*.json") if m == "ours" else glob.glob(f"runs/v2/e30/core/{a}_K5_t0.3_n4_s*.json") if m == "ours_n4" else glob.glob(f"runs/v2/e34/{m}_{t}_s*.json")
        R = [json.load(open(f)) for f in fs]; L = np.array([r["loss"] for r in R])
        f2 = [r.get("f2") for r in R]; npass = sum(1 for v in f2 if v and min(v) >= 50)
        d = dict(n=len(L), median=float(np.median(L)), min=float(L.min()), max=float(L.max()), losses=L.tolist(),
                 f2_pass=npass if all(f2) else None)
        out.setdefault(t, {})[m] = d
        row.append(f"{d['median']:.4f} [{d['min']:.4f}–{d['max']:.4f}]" + (f", pass {npass}/{len(L)}" if all(f2) else ""))
    lines.append("| " + " | ".join(row) + " |")
for t in AB:
    o = np.array(out[t]["ours"]["losses"])
    for m, _ in M[1:]:
        if m == "ours_n4": continue
        b = np.array(out[t][m]["losses"]); p = mannwhitneyu(o, b, alternative="less").pvalue
        out[t][m]["p_ours_lower"] = float(p); out[t][m]["median_ratio"] = float(np.median(b) / np.median(o))
lines.append(""); lines.append("Median ratio baseline/ours (one-sided Mann-Whitney p, ours lower):")
for t in AB:
    lines.append(f"- {t}: " + "; ".join(f"{m} ×{out[t][m]['median_ratio']:.2f} (p {out[t][m]['p_ours_lower']:.1g})" for m, _ in M[2:]))
lines.append(""); lines.append("Like-for-like representation (20 dose regions): ours graded vs PILL-CoDe-style, p one-sided:")
for t in AB:
    o = np.array(out[t]["ours_n4"]["losses"]); b = np.array(out[t]["pillcode"]["losses"])
    out[t]["pillcode"]["p_oursn4_lower"] = float(mannwhitneyu(o, b, alternative="less").pvalue)
    lines.append(f"- {t}: ours graded {np.median(o):.4f} vs {np.median(b):.4f} (p {out[t]['pillcode']['p_oursn4_lower']:.1g})")
json.dump(out, open("runs/v2/e34/summary.json", "w"), indent=1); open("runs/v2/e34/table.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
