"""E8: re-simulate final shell designs with two independent solvers (no shared code with aroma_sim).

  main      aroma_sim (Godunov level-set time stepping), the simulator every optimiser used
  eikonal   indep/eikonal.py: the same physics solved as a static arrival-time (eikonal) problem
            with a 16-neighbour label-correcting solver, sharp bite at 3 s, h = 0.1 mm
  ca+diff   indep/hifi_ca.py: cellular-automaton erosion (explicit, dt 0.02 s) PLUS aroma diffusion
            inside hydrated gelatin (D = 5e-10 m^2/s) and leakage ahead of the front
If a design only works because of an artefact of the main simulator, it fails here.
Mouth air: eikonal/CA output I (rate-normalised) relates to aroma_sim's C by C = I / lam.
"""
import json, sys, glob
import numpy as np
import jax, jax.numpy as jnp

import common as Cm, optimize as O
from indep import eikonal as EK
from indep import hifi_ca as HF


def maps_from_design(design, grid, R=6.0):
    """Shell design (outside->core rows with depth_mm, material, masses or aroma) -> p_mat, p_aro."""
    MATS = ("isomalt", "gelatin", "cocoa_butter")
    d = grid.depth
    pm = np.zeros(d.shape + (3,)); pa = np.zeros(d.shape + (3,))
    vol = grid.vol
    for row in design:
        a, b = row["depth_mm"]
        sel = (d >= a) & (d < b if b < R - 1e-9 else d <= R)
        pm[sel, MATS.index(row["material"])] = 1.0
        if "lime_mass" in row:
            V = vol[sel].sum() + 1e-12
            pa[sel, 1] = row["lime_mass"] / V
            pa[sel, 2] = row["lavender_mass"] / V
        else:
            k = ("none", "lime", "lavender").index(row["aroma"])
            pa[sel, k] = 1.0
    s = pa[..., 1:].sum(-1).max()
    if "lime_mass" in design[0]:
        pa[..., 1:] /= s
    pa[..., 0] = np.clip(1 - pa[..., 1:].sum(-1), 0, 1)
    return jnp.asarray(pm), jnp.asarray(pa)


def losses(design, target):
    pr = Cm.Problem(target)
    p = EK.Params(nr=60); g = EK.Grid(p)
    pm, pa = maps_from_design(design, g)
    lam = pr.cfg.lam
    out = {}
    o = EK.simulate(pm, pa, g)
    Ie = np.asarray(o["I"]).T / lam                         # (nt, 2) at 0.25 s
    oh = HF.simulate_hifi(pm, pa, g, dt=0.025)
    Ih = np.asarray(oh["I"]).T / lam
    for name, I in (("eikonal", Ie), ("ca+diffusion", Ih)):
        te = np.arange(I.shape[0]) * p.dt_out
        C = np.stack([np.interp(pr.t, te, I[:, k]) for k in range(2)], 1)
        out[name] = float(O.curve_loss(jnp.asarray(C), pr.Ct, pr.dt))
        out[name + "_C"] = C.tolist()
    return out


if __name__ == "__main__":
    rows = []
    for f in sys.argv[1:]:
        for l in open(f):
            r = json.loads(l)
            if "design" not in r:
                continue
            o = losses(r["design"], r["target"])
            rec = dict(source=f, method=r.get("method"), target=r["target"], seed=r.get("seed"),
                       main=r["loss"], eikonal=o["eikonal"], ca_diffusion=o["ca+diffusion"])
            rows.append(rec)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    json.dump(rows, open("runs/v2/e8_independent.json", "w"), indent=1)
