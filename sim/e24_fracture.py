"""E24 demonstration: the first bite FRACTURES the capsule (3D) instead of only speeding up erosion (2D model).

At t_bite = 3 s the capsule splits along one or more planes; the new faces are free surfaces from then on
(and every material keeps its literature chew factor). This exposes inner coats at once, which no
axisymmetric speed-up model can represent (except a single equatorial plane).

Scenarios (all at t_bite, worst case: a clean crack through every material)
  intact     no fracture (= the 2D model's assumption)
  half       one plane through the center (2 pieces)
  quarter    two orthogonal planes through the center (4 pieces)
  octant     three planes through the center (8 pieces)
  offcenter  one plane 2 mm off the center (a bite near the side)
For each scenario: loss, f2, onsets, max curve deviation from intact and when it occurs, and the loss
after RE-DOSING (exact convex aroma placement, coats fixed) for that fracture: can dosing repair it?

usage: python e24_fracture.py [--dx 0.05]  -> runs/v2/e24/fracture.json
"""
import argparse, dataclasses, json, os, time
import numpy as np
import jax, jax.numpy as jnp

import aroma_sim as A
import common as Cm
import bench as B
import bilevel as BL
import aroma3d as A3

OUT = "runs/v2/e24"
SCEN = {
    "intact": dict(sym=(True, True, True), planes=()),
    "half": dict(sym=(True, True, True), planes=((2, 0.0),)),
    "quarter": dict(sym=(True, True, True), planes=((2, 0.0), (0, 0.0))),
    "octant": dict(sym=(True, True, True), planes=((2, 0.0), (0, 0.0), (1, 0.0))),
    "offcentre": dict(sym=(True, True, False), planes=((2, 2.0),)),
}


def log(*a):
    print(*a, flush=True)


def designs():
    D = []
    for tn in Cm.TARGETS:
        r = json.load(open(f"runs/v2/recipes/{tn}_K5.json"))
        D.append(dict(name="recipe_K5", target=tn, design=r["design"]))
    best = {}
    for l in open("runs/v2/bench_fast6.jsonl"):
        r = json.loads(l)
        if r["method"] == "cmaes_bl" and (r["target"] not in best or r["loss"] < best[r["target"]]["loss"]):
            best[r["target"]] = r
    for tn in Cm.TARGETS:
        D.append(dict(name=f"cmaes_bl_s{best[tn]['seed']}", target=tn, design=best[tn]["design"]))
    return D


def shell_regions(design, g, R=6.0):
    d = np.maximum(g["depth"], 0.0)
    regs = []
    for row in design:
        a, b = row["depth_mm"]
        regs.append((d >= a) & ((d < b) if b < R - 1e-9 else (d <= R + 1.0)))
    return regs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=0.05)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    cfgL = Cm.lit_fast()
    probs = {tn: Cm.Problem(tn) for tn in Cm.TARGETS}
    D = designs()
    sims = {}
    for sc, spec in SCEN.items():
        cfg = A3.Config3D.from_2d(cfgL, dx=a.dx, sym=spec["sym"])
        sims[sc] = A3.make_simulator(cfg)
    # 2D reference as optimized (dx 0.15) for the curves figure
    cfg2 = dataclasses.replace(cfgL, filter_radius=0.0)
    sim2, grid2 = A.make_simulator(cfg2)
    sim2j = jax.jit(lambda p: sim2(p, 8.0)["C"])
    rows = []
    for d in D:
        pr = probs[d["target"]]
        p2 = A3.params2d_from_design(d["design"], cfg2, grid2)
        C2 = np.asarray(sim2j(p2))
        rec = dict(target=d["target"], design=d["name"], C2d=C2.tolist(),
                   m2d={k: v for k, v in B.metrics_from_out(pr, dict(C=jnp.asarray(C2))).items() if k != "C"})
        base = None
        for sc, spec in SCEN.items():
            sim, g = sims[sc]
            mat, load = A3.shells_fields(d["design"], g)
            planes = tuple((ax, c, cfgL.t_bite) for ax, c in spec["planes"])
            t0 = time.time()
            o = sim(mat, load, planes=planes); C = np.asarray(o["C"]); w = time.time() - t0
            m = B.metrics_from_out(pr, dict(C=jnp.asarray(C)))
            # exact re-dosing for this fracture (coats and materials fixed): unit responses per coat
            regs = shell_regions(d["design"], g)
            G = []
            for rg in regs:
                ld = np.zeros_like(load); ld[0][rg] = 1.0; ld[1][rg] = 1.0
                G.append(np.asarray(sim(mat, ld, planes=planes)["C"]))
            G = jnp.asarray(np.stack(G))                                   # (K, n_out, 2)
            mopt, lopt = BL.place_aroma(G, pr.Ct, pr.dt, jnp.asarray(cfgL.amounts))
            Copt = np.einsum("kta,ka->ta", np.asarray(G), np.asarray(mopt))
            mo = B.metrics_from_out(pr, dict(C=jnp.asarray(Copt)))
            r = dict(loss=m["loss"], f2=m["f2"], onset=m["onset"], released_air=m["released_air"], C=C.tolist(),
                     wall_s=w, iters=int(o["iters"]), redosed=dict(loss=mo["loss"], f2=mo["f2"], onset=mo["onset"],
                                                                     masses=np.asarray(mopt).tolist(), C=Copt.tolist()))
            if sc == "intact":
                base = C
            dev = np.abs(C - base) / (np.abs(base).max(0) + 1e-12)       # relative to intact peak
            r["max_dev"] = dev.max(0).tolist()
            r["t_max_dev"] = [float(pr.t[i]) for i in dev.argmax(0)]
            above = [pr.t[np.where(dev[:, k] > 0.1)[0]] for k in range(2)]
            r["window_dev10"] = [[float(x.min()), float(x.max())] if len(x) else None for x in above]
            rec[sc] = r
            log(d["target"], d["name"], sc, "loss %.4f f2 %s onset %s | redosed %.4f f2 %s | maxdev %s at %s  %.2fs"
                % (m["loss"], np.round(m["f2"], 1), np.round(m["onset"], 2), mo["loss"], np.round(mo["f2"], 1),
                   np.round(r["max_dev"], 2), r["t_max_dev"], w))
        rows.append(rec)
    json.dump(dict(dx=a.dx, scenarios={k: dict(sym=v["sym"], planes=v["planes"]) for k, v in SCEN.items()},
                   t=probs["sequential"].t.tolist(), Ct={tn: np.asarray(probs[tn].Ct).tolist() for tn in Cm.TARGETS},
                   rows=rows), open(f"{OUT}/fracture.json", "w"))
    log("wrote", f"{OUT}/fracture.json")
