"""E31b: non-axisymmetric capsules that 3D enables and a printer can build.

Design = K concentric coats (the exact_bl vector) + two printable 3D feature sets with octahedral symmetry:
  pockets  : n_p spheres of radius a_p (>= t_min/2) centered at depth d_p along n_p directions, one material
  channels : n_c radial cylinders of radius a_c (>= t_min/2) from the surface down to depth L_c, one material
n_p, n_c in {0, 6, 8, 12, 14, 18, 20, 26} (axes / cube corners / edge midpoints and their unions), so the
design keeps mirror symmetry about x=0, y=0, z=0 and is simulated on an octant (exact).
Regions for the dose QP: K coats (outside the features) + pockets + channels: K + 2 doses per aroma.
Precedence: channels > pockets > coats. Every feature >= t_min (printer resolution).

x (K-1 + 3K + 12) -> fields (material, region) at dx -> e31_core unit responses (nominal; optional fracture
scenarios on the full domain) -> exact (expected-)loss dose QP -> loss. CMA-ES warm-started from the exact
concentric optimum with the features switched off (n = 0).

usage: python e31b_3d.py TARGET SEED [--budget 3000] [--dx 0.1] [--robust 0]
"""
import argparse, json, os, time
import numpy as np
import jax, jax.numpy as jnp

import common as Cm, shell_exact as SE, bench as Bn
import e31_core as E
import e31a_robust as RA

COUNTS = (0, 6, 8, 12, 14, 18, 20, 26)
AX = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float32)
CU = np.array([[a, b, c] for a in (1, -1) for b in (1, -1) for c in (1, -1)], np.float32) / np.sqrt(3)
ED = np.array([v for v in ([a, b, 0] for a in (1, -1) for b in (1, -1))] + [[a, 0, b] for a in (1, -1) for b in (1, -1)]
              + [[0, a, b] for a in (1, -1) for b in (1, -1)], np.float32) / np.sqrt(2)
DIRS = np.concatenate([AX, CU, ED])                                  # 26 directions
FAM = np.concatenate([np.zeros(6), np.ones(8), 2 * np.ones(12)]).astype(int)
MASKS = np.array([[False] * 26,
                  FAM == 0, FAM == 1, FAM == 2, (FAM == 0) | (FAM == 1), (FAM == 0) | (FAM == 2),
                  (FAM == 1) | (FAM == 2), [True] * 26])             # rows match COUNTS
NX = 12


def decode(x, K, R=6.0, t_min=0.3):
    th, mats = RA.design(x[:(K - 1) + 3 * K], K, R, t_min)
    y = x[(K - 1) + 3 * K:]
    i_p = jnp.clip((y[0] * 8).astype(jnp.int32), 0, 7)
    d_p = t_min + y[1] * (R - 2 * t_min)                              # pocket center depth
    a_p = 0.5 * t_min + y[2] * (1.5 - 0.5 * t_min)                    # pocket radius 0.15..1.5
    m_p = jnp.argmax(y[3:6])
    i_c = jnp.clip((y[6] * 8).astype(jnp.int32), 0, 7)
    L_c = t_min + y[7] * (R - t_min)                                  # channel depth from the surface
    a_c = 0.5 * t_min + y[8] * (1.0 - 0.5 * t_min)                    # channel radius 0.15..1.0
    m_c = jnp.argmax(y[9:12])
    return th, mats, dict(i_p=i_p, d_p=d_p, a_p=a_p, m_p=m_p, i_c=i_c, L_c=L_c, a_c=a_c, m_c=m_c)


def fields(x, K, S, R=6.0, t_min=0.3):
    th, mats, f = decode(x, K, R, t_min)
    mat, reg = E.coat_fields(th, mats, S.depth, R)
    P = jnp.stack([S.X, S.Y, S.Z], -1)                               # (..., 3)
    D = jnp.asarray(DIRS); M = jnp.asarray(MASKS)
    proj = jnp.einsum("...k,dk->...d", P, D)                          # (..., 26)
    r2 = jnp.sum(P * P, -1)[..., None]
    perp = jnp.sqrt(jnp.maximum(r2 - proj ** 2, 0.0))
    cp = R - f["d_p"]
    dist_p = jnp.sqrt(jnp.maximum(r2 - 2 * cp * proj + cp ** 2, 0.0))
    in_p = jnp.any((dist_p < f["a_p"]) & M[f["i_p"]], -1)
    in_c = jnp.any((perp < f["a_c"]) & (proj > R - f["L_c"]) & M[f["i_c"]], -1)
    mat = jnp.where(in_p, f["m_p"], mat); reg = jnp.where(in_p, K, reg)
    mat = jnp.where(in_c, f["m_c"], mat); reg = jnp.where(in_c, K + 1, reg)
    return mat, reg, th, mats, f


class Ev3D:
    def __init__(self, target, K, dx, scen, w, sym, t_min=0.3):
        self.pr = Cm.Problem(target); cfg = self.pr.cfg
        self.K, self.t_min = K, t_min
        self.S = E.Solver(E.Geom(dx=dx, sym=sym), n_reg=K + 2)
        self.scen = {k: jnp.asarray(v) for k, v in scen.items()}; self.w = jnp.asarray(w)
        rates = E.rates_of(cfg); amounts = jnp.asarray(cfg.amounts); Ct = jnp.asarray(self.pr.Ct); dt = self.pr.dt

        def f(x):
            mat, reg, th, mats, ff = fields(x, K, self.S, cfg.R_cap, t_min)
            G, _ = self.S._responses_batch(mat, reg, self.scen, rates)
            m, l = E.place_aroma_multi(G, self.w, Ct, dt, amounts, iters=300)
            return l / self.w.sum(), m, E.curve_losses(G, m, Ct, dt), G
        self.f = jax.jit(f)
        self.d, self.n, self.hist = (K - 1) + 3 * K + NX, 0, []

    def __call__(self, X):
        X = np.clip(np.atleast_2d(np.asarray(X, np.float32)), 0, 1)
        L = np.array([float(self.f(jnp.asarray(x))[0]) for x in X])
        self.n += len(X); self.hist += L.tolist()
        return L


def describe(ev, x):
    x = jnp.asarray(x, jnp.float32)
    th, mats, f = decode(x, ev.K, 6.0, ev.t_min)
    l, m, Ls, G = ev.f(x)
    m = np.asarray(m); th = np.asarray(th); mats = np.asarray(mats)
    rows, d0 = [], 0.0
    for k in range(ev.K):
        rows.append(dict(depth_mm=[round(d0, 4), round(d0 + float(th[k]), 4)], thickness_mm=round(float(th[k]), 4),
                         material=SE.MATS[int(mats[k])], lime_mass=float(m[k, 0]), lavender_mass=float(m[k, 1])))
        d0 += float(th[k])
    feat = dict(pockets=dict(n=COUNTS[int(f["i_p"])], depth_mm=float(f["d_p"]), radius_mm=float(f["a_p"]),
                             material=SE.MATS[int(f["m_p"])], lime_mass=float(m[ev.K, 0]), lavender_mass=float(m[ev.K, 1])),
                channels=dict(n=COUNTS[int(f["i_c"])], depth_mm=float(f["L_c"]), radius_mm=float(f["a_c"]),
                              material=SE.MATS[int(f["m_c"])], lime_mass=float(m[ev.K + 1, 0]), lavender_mass=float(m[ev.K + 1, 1])))
    C = np.asarray(jnp.einsum("srta,ra->sta", G, jnp.asarray(m)))
    return rows, feat, float(l), np.asarray(Ls).tolist(), C


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("target"); ap.add_argument("seed", type=int)
    ap.add_argument("--budget", type=int, default=3000)
    ap.add_argument("--dx", type=float, default=0.1)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--robust", type=int, default=0)
    a = ap.parse_args()
    os.makedirs("runs/v2/e31/b", exist_ok=True)
    if a.robust:
        scen, w, ns = E.scenario_set(RA.TRAIN["per_n"], RA.TRAIN["seed"]); sym = (False, False, False)
    else:
        sc = E.stack_scen([E.nominal_scenario()]); scen, w, ns = sc, np.ones(1, np.float32), np.zeros(1, int)
        sym = (True, True, True)
    base = RA.baseline(a.target, a.K)
    x0 = np.concatenate([RA.x_from_desc(base["design"]), np.array([0.0, 0.5, 0.2, 0, 1, 0, 0.0, 0.3, 0.2, 0, 1, 0], np.float32)])
    ev = Ev3D(a.target, a.K, a.dx, scen, w, sym)
    t0 = time.time()
    l0 = ev(x0[None])[0]
    print(f"{a.target} s{a.seed}: concentric start (exact optimum, 3D dx {a.dx}, re-dosed) loss {l0:.4f}", flush=True)
    x = Bn.m_cmaes(ev, a.budget, a.seed, x0=[x0])
    rows, feat, l, Ls, C = describe(ev, x)
    out = dict(target=a.target, seed=a.seed, K=a.K, dx=a.dx, robust=bool(a.robust), budget=a.budget,
               baseline_file=base["file"], start_loss=float(l0), loss=l, losses=Ls, coats=rows, features=feat,
               x=np.asarray(x).tolist(), C=C[0].tolist(), trace=np.minimum.accumulate(ev.hist)[::25].tolist(),
               wall_s=time.time() - t0)
    fn = f"runs/v2/e31/b/{a.target}_s{a.seed}{'_robust' if a.robust else ''}.json"
    json.dump(out, open(fn, "w"), indent=1)
    print(f"{a.target} s{a.seed}: 3D loss {l:.4f} (start {l0:.4f}); pockets {feat['pockets']['n']} channels "
          f"{feat['channels']['n']} {time.time() - t0:.0f}s -> {fn}", flush=True)
