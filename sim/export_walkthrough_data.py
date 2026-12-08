"""Data for the walkthrough page (walkthrough/data.json): target curves, exact recipes and their curves,
a sample of eaters (rates + their target curves), the E30 tables, the E31a fracture table, the print-kit
index. The page's interactive simulator (walkthrough/capsule-sim.js) recomputes curves from coats + rates."""
import json, glob, numpy as np
import common as Cm, exact_bl as EB, robust as RB, optimize as O, jax.numpy as jnp

T = ["sequential", "lavender_first", "burst_then_sustain", "alternating"]
M = ["isomalt", "gelatin", "cocoa_butter"]
coat = lambda r: dict(t=round(r["thickness_mm"], 4), m=M.index(r["material"]), lime=round(r["lime_mass"], 4), lav=round(r["lavender_mass"], 4))
out = dict(targets={}, eaters=[], tables={}, old_recipe={})
for tn in T:
    pr = Cm.Problem(tn); rec = json.load(open(f"runs/v2/recipes_exact/{tn}_K5.json"))
    C = EB.exact_curves(rec["design"], pr.cfg)
    out["targets"][tn] = dict(t=np.asarray(pr.t).round(3).tolist(), Ct=np.asarray(pr.Ct).round(6).tolist(),
                              coats=[coat(r) for r in rec["design"]], C=C.round(6).tolist(), loss=rec["loss"], f2=rec["f2"],
                              onset=rec["onset"], peak=rec["peak"], source=rec["source"])
    old = json.load(open(f"runs/v2/recipes/{tn}_K5.json"))["design"]
    Co = EB.exact_curves(old, pr.cfg)
    out["old_recipe"][tn] = dict(coats=[coat(r) for r in old], C=Co.round(6).tolist(),
                                 loss=float(O.curve_loss(jnp.asarray(Co), pr.Ct, pr.dt)),
                                 f2=[float(v) for v in RB.f2_of(Co, np.asarray(pr.Ct), pr.t, pr.dt)])
for c in RB.sample_cfgs(48, 2027):
    e = dict(speeds=[round(v, 5) for v in c.speeds], chew=[round(v, 4) for v in c.chew], kappa=[list(map(lambda v: round(v, 4), k)) for k in c.kappa],
             lam=round(c.lam, 4), tBite=round(c.t_bite, 3), Ct={})
    for tn in T:
        e["Ct"][tn] = np.asarray(Cm.Problem(tn, c).Ct).round(6).tolist()
    out["eaters"].append(e)
s = json.load(open("runs/v2/e30/core_summary.json"))
out["tables"]["E6"] = {k: dict(best=v["best"], median=v["median"], worst=v["worst"], old=v.get("old_median_oldsolver"), old_exact=v.get("old_median_exact")) for k, v in s["E6"].items()}
out["tables"]["E4"] = {k: dict(best=v["best"], median=v["median"], old=v.get("old_median_oldsolver")) for k, v in s["E4"].items()}
out["tables"]["graded"] = {k: dict(uniform=v["n1"]["best"], graded=v["n4"]["best"]) for k, v in s["graded"].items()}
try:
    out["checkup"] = json.load(open("runs/v2/e30/checkup.json"))["compare"]
    out["lab"] = json.load(open("runs/v2/e30/lab_predictions_exact.json"))
except Exception as ex:
    print("checkup missing", ex)
out["printkit"] = json.load(open("runs/v2/printkit/web/index.json"))
json.dump(out, open("../walkthrough/data.json", "w"), separators=(",", ":"))
print("wrote walkthrough/data.json", len(json.dumps(out)) // 1024, "KB")
