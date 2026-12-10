"""E31b/c: print-aware 3D design: the AS-PRINTED voxels are simulated inside the optimizer.

Same design vector as e31b_3d (5 coats + octahedral pockets + radial channels), but every candidate is first
rasterized to the printer grid (raster width w x layer height lz, a print cell takes the design at its center),
the outer surface is the printed staircase (print cells whose center lies in the 12 mm sphere), and each fine
simulation voxel (dx, octant) takes the material and dose region of its print cell. The dose QP then gives the
mass per region, i.e. the ink concentration = mass / as-printed region volume. What is optimized is what the
printer builds. `--features 0` optimizes the printed concentric design (features off) for a fair comparison.

usage: python e31b_print.py TARGET SEED [--w 0.4 --lz 0.3 --dx 0.1 --budget 3000 --features 1]
"""
import argparse, json, os, time
import numpy as np
import jax, jax.numpy as jnp
from scipy import ndimage

import common as Cm, bench as Bn
import e31_core as E
import e31a_robust as RA
import e31b_3d as B3
import e31c_fab as FC


class EvPrint(B3.Ev3D):
    def __init__(self, target, K, dx, w, lz, features=True, t_min=0.3):
        self.pr = Cm.Problem(target); cfg = self.pr.cfg
        self.K, self.t_min, self.features = K, t_min, features
        S = E.Solver(E.Geom(dx=dx, sym=(True, True, True)), n_reg=K + 2)
        X, Y, Z, xc, zc = FC.print_grid(w, lz)
        self.P = FC.Pts(X, Y, Z)
        solid_p = np.sqrt(X ** 2 + Y ** 2 + Z ** 2) <= cfg.R_cap
        ix = np.minimum((np.asarray(S.X) / w).astype(int), X.shape[0] - 1)
        iy = np.minimum((np.asarray(S.Y) / w).astype(int), X.shape[1] - 1)
        iz = np.minimum((np.asarray(S.Z) / lz).astype(int), X.shape[2] - 1)
        self.idx = (jnp.asarray(ix), jnp.asarray(iy), jnp.asarray(iz))
        solid = solid_p[ix, iy, iz]
        pad = np.pad(solid, [(solid.shape[0], 0), (solid.shape[1], 0), (solid.shape[2], 0)], mode="reflect")
        dist = ndimage.distance_transform_edt(pad)[solid.shape[0]:, solid.shape[1]:, solid.shape[2]:] * dx
        S.phi0 = jnp.asarray(solid, jnp.float32)
        S.depth = jnp.asarray(np.where(solid, dist - 0.5 * dx, -1.0), jnp.float32)
        self.S = S
        nom = E.stack_scen([E.nominal_scenario()])
        self.scen = {k: jnp.asarray(v) for k, v in nom.items()}; self.w = jnp.ones(1)
        rates = E.rates_of(cfg); amounts = jnp.asarray(cfg.amounts); Ct = jnp.asarray(self.pr.Ct); dt = self.pr.dt
        nx = (K - 1) + 3 * K

        def f(x):
            if not features:
                x = x.at[nx].set(0.0).at[nx + 6].set(0.0)
            mat_p, reg_p, *_ = B3.fields(x, K, self.P, cfg.R_cap, t_min)
            mat, reg = mat_p[self.idx], reg_p[self.idx]
            G, _ = self.S._responses_batch(mat, reg, self.scen, rates)
            m, l = E.place_aroma_multi(G, self.w, Ct, dt, amounts, iters=300)
            return l, m, E.curve_losses(G, m, Ct, dt), G
        self.f = jax.jit(f)
        self.d, self.n, self.hist = nx + B3.NX, 0, []


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("target"); ap.add_argument("seed", type=int)
    ap.add_argument("--w", type=float, default=0.4); ap.add_argument("--lz", type=float, default=0.3)
    ap.add_argument("--dx", type=float, default=0.1); ap.add_argument("--budget", type=int, default=3000)
    ap.add_argument("--features", type=int, default=1); ap.add_argument("--K", type=int, default=5)
    a = ap.parse_args()
    os.makedirs("runs/v2/e31/p", exist_ok=True)
    base = RA.baseline(a.target, a.K)
    starts = [np.concatenate([RA.x_from_desc(base["design"]), np.array([0.0, 0.5, 0.2, 0, 1, 0, 0.0, 0.3, 0.2, 0, 1, 0], np.float32)])]
    bf = f"runs/v2/e31/b/{a.target}_s{a.seed}.json"
    if a.features and os.path.exists(bf):                     # also inject the fine-grid 3D design
        starts.append(np.asarray(json.load(open(bf))["x"], np.float32))
    ev = EvPrint(a.target, a.K, a.dx, a.w, a.lz, bool(a.features))
    t0 = time.time()
    l0 = ev(np.stack(starts))
    print(f"{a.target} s{a.seed} print-aware w{a.w} lz{a.lz} features {a.features}: starts as printed {np.round(l0, 4)}", flush=True)
    x = Bn.m_cmaes(ev, a.budget, a.seed, x0=starts)
    rows, feat, l, Ls, C = B3.describe(ev, x)
    if not a.features:
        feat["pockets"]["n"] = 0; feat["channels"]["n"] = 0
        x = np.asarray(x).copy(); nx = (a.K - 1) + 3 * a.K; x[nx] = 0.0; x[nx + 6] = 0.0
    out = dict(target=a.target, seed=a.seed, K=a.K, dx=a.dx, raster_mm=a.w, layer_mm=a.lz, features=bool(a.features),
               robust=False, budget=a.budget, baseline_file=base["file"], starts_as_printed=np.asarray(l0).tolist(),
               loss=l, coats=rows, features_desc=feat, x=np.asarray(x).tolist(), C=C[0].tolist(),
               trace=np.minimum.accumulate(ev.hist)[::25].tolist(), wall_s=time.time() - t0)
    fn = f"runs/v2/e31/p/{a.target}_s{a.seed}_w{a.w}_z{a.lz}_f{a.features}{'' if a.K == 5 else f'_K{a.K}'}.json"
    json.dump(out, open(fn, "w"), indent=1)
    print(f"{a.target} s{a.seed} print-aware f{a.features}: loss as printed {l:.4f}; pockets {feat['pockets']['n']} channels "
          f"{feat['channels']['n']} {time.time() - t0:.0f}s -> {fn}", flush=True)
