"""E31b re-evaluation at finer resolution (dx 0.05, octant) with the designs' own doses (fixed), plus the
concentric start simulated the same way (same discretization bias), and robust 3D designs on the held-out
fracture sets (dx 0.1, full domain).

usage: python e31b_eval.py  -> runs/v2/e31/b_eval.json
"""
import glob, json
import numpy as np
import jax, jax.numpy as jnp

import common as Cm, optimize as O, robust as RB, shell_exact as SE
import e31_core as E
import e31a_robust as RA
import e31b_3d as B3
import e31a_eval as AE


def doses_of(r):
    m = [[c["lime_mass"], c["lavender_mass"]] for c in r["coats"]]
    m += [[r["features"][k]["lime_mass"], r["features"][k]["lavender_mass"]] for k in ("pockets", "channels")]
    return np.asarray(m, np.float32)


if __name__ == "__main__":
    out = {}
    base = json.load(open("runs/v2/e31/b_baselines.json"))
    nom = E.stack_scen([E.nominal_scenario()])
    S05 = E.Solver(E.Geom(dx=0.05, sym=(True, True, True)), n_reg=7)
    for f in sorted(glob.glob("runs/v2/e31/b/*.json")):
        r = json.load(open(f)); tn = r["target"]; pr = Cm.Problem(tn); rates = E.rates_of(pr.cfg)
        x = jnp.asarray(r["x"], jnp.float32); m = jnp.asarray(doses_of(r))
        mat, reg, *_ = B3.fields(x, r["K"], S05)
        G, _ = S05.responses(mat, reg, nom, rates)
        C = np.asarray(jnp.einsum("rta,ra->ta", G[0], m))
        L = float(O.curve_loss(jnp.asarray(C), pr.Ct, pr.dt))
        # concentric start (features off) at the same resolution, re-dosed exactly
        x0 = np.concatenate([RA.x_from_desc(json.load(open(r["baseline_file"]))["design"]), np.zeros(12, np.float32)])
        mat0, reg0, *_ = B3.fields(jnp.asarray(x0), r["K"], S05)
        G0, _ = S05.responses(mat0, reg0, nom, rates)
        m0, l0 = E.place_aroma_multi(G0, jnp.ones(1), pr.Ct, pr.dt, jnp.asarray(pr.cfg.amounts))
        rec = dict(target=tn, file=f, robust=r["robust"], loss_dx01=r["loss"], loss_dx005=L,
                   start_dx005=float(l0), exact_K5=base[tn]["K5"], exact_K8=base[tn]["K8"],
                   f2_dx005=RB.f2_of(C, np.asarray(pr.Ct), pr.t, pr.dt).tolist(), features=r["features"])
        if r["robust"]:
            S10 = E.Solver(E.Geom(dx=0.1), n_reg=7)
            matf, regf, *_ = B3.fields(x, r["K"], S10)
            for sname, br in (("held", False), ("held_brittle", True)):
                sc, w, ns = E.scenario_set(RA.HELD["per_n"], RA.HELD["seed"], brittle=br)
                Gs, _ = S10.responses(matf, regf, sc, rates)
                Ls, F, on, Cs = AE.metrics(Gs, m, pr.Ct, pr.t, pr.dt)
                rec[sname] = dict(AE.summary(Ls, F, w, ns), losses=Ls.tolist())
        out[f] = rec
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k not in ("features",)}), flush=True)
    json.dump(out, open("runs/v2/e31/b_eval.json", "w"), indent=1)
