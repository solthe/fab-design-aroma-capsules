"""Forward-model check for the talk/report: the 4 exact recipes simulated by the exact concentric solver
(shell_exact, closed form) and by the independent 3D voxel eikonal solver (e31_core, Godunov sweeps, octant
symmetry) at dx = 0.2, 0.15, 0.1 mm. Output: presentation/data/check_3d.json (curves, losses, max diffs, wall)."""
import json, sys, time
sys.path.insert(0, "/data/rbg/users/pblascof/compfab/fab/sim")
import numpy as np, jax.numpy as jnp
import common as Cm, shell_exact as SE, e31_core as E3, optimize as O, exact_bl as EB

out = {}
for tn in Cm.TARGETS:
    rec = json.load(open(f"/data/rbg/users/pblascof/compfab/fab/sim/runs/v2/recipes_exact/{tn}_K5.json"))
    pr = Cm.Problem(tn); cfg = pr.cfg; th, mats, doses = SE.from_desc(rec["design"])
    t0 = time.time(); Cx = np.asarray(EB.exact_curves(rec["design"], cfg)); tx = time.time() - t0
    m = doses / doses.sum(0, keepdims=True) * np.asarray(cfg.amounts)[None]
    r = dict(exact=dict(C=Cx.tolist(), loss=float(O.curve_loss(jnp.asarray(Cx), pr.Ct, pr.dt)), wall_s=tx),
             target=np.asarray(pr.Ct).tolist(), t=pr.t.tolist(), vox={})
    for dx in (0.2, 0.15, 0.1):
        g = E3.Geom(dx=dx, sym=(True, True, True))
        S = E3.Solver(g, len(th))
        mat, reg = E3.coat_fields(th, mats, S.depth)
        t0 = time.time()
        G, it = S.responses(mat, reg, E3.stack_scen([E3.nominal_scenario()]), E3.rates_of(cfg))
        G = np.asarray(G)[0]; tw = time.time() - t0
        C = np.einsum("kta,ka->ta", G, m)
        r["vox"][str(dx)] = dict(C=C.tolist(), loss=float(O.curve_loss(jnp.asarray(C), pr.Ct, pr.dt)),
                                 maxdiff_rel=float(np.abs(C - Cx).max() / Cx.max()), wall_s=tw)
        print(tn, dx, r["vox"][str(dx)]["loss"], r["exact"]["loss"], r["vox"][str(dx)]["maxdiff_rel"], round(tw, 1), flush=True)
    out[tn] = r
json.dump(out, open("/data/rbg/users/pblascof/compfab/fab/presentation/data/check_3d.json", "w"))
