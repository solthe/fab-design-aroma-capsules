"""E15: the QbD 'design space' of our capsules: for which eaters does each design pass?

Pharma Quality by Design reports the region of conditions in which a product meets its
specification. Here: a 20 x 20 map over the two parameters that matter most (E10): gelatin sucking
speed v_gel and mouth clearance lam (log grid over their literature ranges); all other parameters
nominal. Spec: f2 >= 50 for both aromas. Designs (sequential target, 0.3 mm coats):
  nominal   the 5-coat recipe (E6/E7), optimised at nominal parameters
  robust    mean loss over 8 draws (E9, seed 0)
  sizes3    the 3-variant size chart (E13 B = 3, seed 0): each eater gets the variant of their v_gel band
  sizes3x2  the 6-variant 2D chart (E13b: 3 gelatin-speed x 2 clearance bands), if it has been run
  sizes3a   the 3-variant chart with the typical eater anchored in every variant's draws (E15b)
"""
import dataclasses, json, sys
import numpy as np, jax.numpy as jnp
import common as Cm, robust as RB, bilevel as BL

MATS = ("isomalt", "gelatin", "cocoa_butter")
N = 20


def desc_to_params(desc, grid, R=6.0):
    depth = R - np.asarray(grid["rho"])
    K = len(desc); reg = np.zeros((K,) + depth.shape, np.float32); ml = np.zeros((3,) + depth.shape, np.float32)
    for k, row in enumerate(desc):
        a, b = row["depth_mm"]
        sel = (depth < b if k < K - 1 else np.ones_like(depth, bool)) & (depth >= a if k > 0 else True)
        reg[k][sel] = 1.0
        ml[MATS.index(row["material"])][sel] = 10.0
    m = np.array([[row.get("lime_mass", 0.0), row.get("lavender_mass", 0.0)] for row in desc], np.float32)
    al = BL.aroma_logits_from_masses(jnp.asarray(m), jnp.asarray(reg), grid)
    return dict(mat_logits=jnp.asarray(ml), aroma_logits=al)


def cfg_at(vg, lam):
    base = Cm.lit_fast()
    return dataclasses.replace(base, speeds=(base.speeds[0], float(vg), base.speeds[2]), lam=float(lam))


if __name__ == "__main__":
    tn = sys.argv[1] if len(sys.argv) > 1 else "sequential"
    t3 = tn[:3]
    pr = Cm.Problem(tn); grid = pr.grid
    VG = np.exp(np.linspace(*np.log(RB.RANGES["v_gel"]), N)); LAM = np.exp(np.linspace(*np.log(RB.RANGES["lam"]), N))
    cfgs = [cfg_at(v, l) for l in LAM for v in VG]                    # row = lam, column = v_gel
    designs = {"nominal": json.load(open(f"runs/v2/recipes/{tn}_K5.json"))["design"],
               "robust": json.load(open(f"runs/v2/e9t03_{t3}_lossrobust.json"))[0]["design"]}
    sizes = json.load(open(f"runs/v2/e13_{t3}_B3_s0.json"))["designs"]
    out = dict(target=tn, v_gel=VG.tolist(), lam=LAM.tolist(), nominal_point=[Cm.lit_fast().speeds[1], Cm.lit_fast().lam], maps={})
    for name, desc in designs.items():
        p = desc_to_params(desc, grid)
        L0, F0 = RB.evaluate([p], tn, [Cm.lit_fast()])
        L, F = RB.evaluate([p], tn, cfgs)
        out["maps"][name] = dict(loss=L[0].reshape(N, N).tolist(), passed=(F[0] >= 50).all(-1).reshape(N, N).tolist(),
                                 nominal_loss=float(L0[0, 0]))
        print(name, "nominal loss", round(float(L0[0, 0]), 4), "pass share on map", round(float((F[0] >= 50).all(-1).mean()), 3), flush=True)
    Ls, Ps = np.zeros(N * N), np.zeros(N * N, bool)
    for d in sizes:
        lo, hi = d["band"]
        idx = [i for i, c in enumerate(cfgs) if lo <= c.speeds[1] <= hi * (1 + 1e-9)]
        L, F = RB.evaluate([desc_to_params(d["design"], grid)], tn, [cfgs[i] for i in idx])
        Ls[idx] = L[0]; Ps[idx] = (F[0] >= 50).all(-1)
    out["maps"]["sizes3"] = dict(loss=Ls.reshape(N, N).tolist(), passed=Ps.reshape(N, N).tolist(),
                                 bands=[d["band"] for d in sizes])
    print("sizes3 pass share on map", round(float(Ps.mean()), 3))
    import os
    for tag, key in (("B3x2", "sizes3x2"), ("B3a", "sizes3a")):
      f2d = f"runs/v2/e13_{t3}_{tag}_s0.json"
      if os.path.exists(f2d):                                           # E13b: bands on v_gel AND clearance
        Ls, Ps = np.zeros(N * N), np.zeros(N * N, bool)
        for d in json.load(open(f2d))["designs"]:
            (lo, hi), (llo, lhi) = d["band"], d.get("lam_band", (0.0, 1e9))
            idx = [i for i, c in enumerate(cfgs) if lo <= c.speeds[1] <= hi * (1 + 1e-9) and llo <= c.lam <= lhi * (1 + 1e-9)]
            if not idx:
                continue
            L, F = RB.evaluate([desc_to_params(d["design"], grid)], tn, [cfgs[i] for i in idx])
            Ls[idx] = L[0]; Ps[idx] = (F[0] >= 50).all(-1)
        out["maps"][key] = dict(loss=Ls.reshape(N, N).tolist(), passed=Ps.reshape(N, N).tolist())
        print(key, "pass share on map", round(float(Ps.mean()), 3))
    json.dump(out, open(f"runs/v2/e15_design_space_{t3}.json", "w"))
