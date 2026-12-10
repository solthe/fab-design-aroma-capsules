"""Baseline comparison on the SAME simulator and loss as the topology optimizer.

  A  mixed matrix      both aromas mixed uniformly in one material (best of 3 materials)
  B  coated particles  lavender core + lime shell, hand-picked thicknesses/materials (best of a small hand grid)
  C  trial and error   best of 20 random 4-layer designs (core lavender, barrier, lime layer, shell)
  D  Bayesian opt.     GP + expected improvement over the same 4-layer parameterization (60 evaluations)
  E  topology opt.     free-form per-voxel design, filtered (>= ~0.5 mm features), hard 0/1 result

All layered designs keep layers >= 0.5 mm and total radius = R_cap.
Run:  python baselines.py   ->  runs/baselines.json, runs/baselines.png
"""
import itertools
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import norm

import aroma_sim as A
import optimize as O

TARGETS = ["sequential", "lavender_first", "burst_then_sustain"]
MIN_T = 0.5   # mm


def radii_from_cuts(cuts, R):
    """3 cut points in [0,1] -> 4 radii, every layer >= MIN_T thick."""
    c = np.sort(np.clip(cuts, 0, 1))
    w = np.diff(np.concatenate([[0], c, [1]]))
    th = MIN_T + (R - 4 * MIN_T) * w
    return list(np.cumsum(th))


def layered(cfg, grid, radii, mats, aros):
    p = A.layered_params(cfg, radii, mats, aros, grid)
    return jax.tree_util.tree_map(lambda x: 10.0 * x, p)


def mixed(cfg, grid, mat):
    rho = grid["rho"]
    m = jnp.zeros((cfg.n_mat,) + rho.shape).at[mat].set(10.0)
    a = jnp.stack([jnp.full(rho.shape, -10.0), jnp.full(rho.shape, 10.0), jnp.full(rho.shape, 10.0)])
    return dict(mat_logits=m, aroma_logits=a)


class Evaluator:
    def __init__(self, spec, cfg):
        self.cfg = cfg
        sim, self.grid = A.make_simulator(cfg)
        self.sim = jax.jit(lambda p: sim(p, 8.0))
        self.t = np.arange(1, cfg.n_out + 1) * cfg.T / cfg.n_out
        self.dt = self.t[1] - self.t[0]
        self.Ct = jnp.asarray(O.target_curves(spec, cfg, self.t))
        self.n = 0

    def loss(self, p):
        self.n += 1
        return float(O.curve_loss(self.sim(p)["C"], self.Ct, self.dt))

    def metrics(self, p):
        out = self.sim(p)
        C, Ct = np.asarray(out["C"]), np.asarray(self.Ct)
        on = lambda X: [float(self.t[np.argmax(X[:, i] >= 0.1 * X[:, i].max())]) for i in range(2)]
        ot, od = on(Ct), on(C)
        return dict(onset_err_lime=abs(od[0] - ot[0]), onset_err_lav=abs(od[1] - ot[1]),
                    overlap=float(A.overlap(out)), C=C.tolist())


# ------------------------------------------------------------------ the baselines
def layered_from_x(ev, x):
    """x in [0,1]^8: 3 cut points + 4 material choices + which aroma is in the core (layers: core, barrier, aroma, shell)."""
    mats = [min(int(v * 3), 2) for v in x[3:7]]
    aros = [1, -1, 0, -1] if x[7] < 0.5 else [0, -1, 1, -1]
    return layered(ev.cfg, ev.grid, radii_from_cuts(x[:3], ev.cfg.R_cap), mats, aros)


def run_A(ev):
    best = min(((ev.loss(mixed(ev.cfg, ev.grid, m)), m) for m in range(3)), key=lambda z: z[0])
    return mixed(ev.cfg, ev.grid, best[1])


def run_B(ev):
    """Two-layer coated particle: lavender core, lime shell; thicknesses/materials from a small hand grid."""
    best = None
    for r_core, m_core, m_shell, aros in itertools.product([2.0, 3.0, 4.0, 5.0], range(3), range(3), [[1, 0], [0, 1]]):
        p = layered(ev.cfg, ev.grid, [r_core, ev.cfg.R_cap], [m_core, m_shell], aros)
        l = ev.loss(p)
        if best is None or l < best[0]:
            best = (l, p)
    return best[1]


def run_C(ev, seed=0, n=20):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n):
        p = layered_from_x(ev, rng.random(8))
        l = ev.loss(p)
        if best is None or l < best[0]:
            best = (l, p)
    return best[1]


def run_D(ev, seed=0, n_init=10, n_total=60):
    """Bayesian optimization: GP (RBF) + expected improvement, on the same 8-D space as C."""
    rng = np.random.default_rng(seed)
    X = [rng.random(8) for _ in range(n_init)]
    y = [ev.loss(layered_from_x(ev, x)) for x in X]
    ls, noise = 0.35, 1e-6
    k = lambda a, b: np.exp(-0.5 * ((a[:, None] - b[None]) ** 2).sum(-1) / ls**2)
    while len(X) < n_total:
        Xa, ya = np.array(X), np.log(np.array(y) + 1e-9)
        mu0, sd0 = ya.mean(), ya.std() + 1e-9
        z = (ya - mu0) / sd0
        K = k(Xa, Xa) + noise * np.eye(len(Xa))
        Kinv = np.linalg.inv(K)
        cand = rng.random((3000, 8))
        Ks = k(cand, Xa)
        mu = Ks @ Kinv @ z
        var = np.clip(1.0 - np.einsum("ij,jk,ik->i", Ks, Kinv, Ks), 1e-9, None)
        s = np.sqrt(var)
        imp = z.min() - mu
        ei = imp * norm.cdf(imp / s) + s * norm.pdf(imp / s)
        x = cand[np.argmax(ei)]
        X.append(x)
        y.append(ev.loss(layered_from_x(ev, x)))
    return layered_from_x(ev, X[int(np.argmin(y))])


def run_E(spec, cfg, steps=200, seeds=3):
    res = O.optimize(spec, cfg, steps=steps, seeds=range(seeds), init="layers", log=lambda *_: None)
    return res["params"], seeds * steps


# ------------------------------------------------------------------ driver
if __name__ == "__main__":
    os.makedirs("runs", exist_ok=True)
    BITE = float(os.environ.get("BITE", "1.0"))          # chew_boost; 1.0 = no bite
    SUF = "" if BITE == 1.0 else "_bite%g" % BITE
    results = {}
    for name in TARGETS:
        spec = json.load(open(f"targets/{name}.json"))
        cfg = O.fast_config(filter_radius=0.45, chew_boost=BITE)
        results[name] = {}
        designs = {}
        for key, fn in [("A mixed matrix", run_A), ("B coated particles", run_B),
                        ("C random x20", run_C), ("D Bayesian opt x60", run_D)]:
            ev = Evaluator(spec, cfg)
            t0 = time.time()
            p = fn(ev)
            ev2 = Evaluator(spec, cfg)
            results[name][key] = dict(loss=ev2.loss(p), evals=ev.n, secs=time.time() - t0, **ev2.metrics(p))
            designs[key] = p
            np.savez(f"runs/design_{name}_{key.split()[0]}{SUF}.npz", **{k: np.asarray(v) for k, v in p.items()})
        ev = Evaluator(spec, cfg)
        t0 = time.time()
        p, n_grad = run_E(spec, cfg)
        ev2 = Evaluator(spec, cfg)
        results[name]["E topology opt"] = dict(loss=ev2.loss(p), evals=n_grad, secs=time.time() - t0, **ev2.metrics(p))
        results[name]["target"] = np.asarray(ev.Ct).tolist()
        results[name]["t"] = ev.t.tolist()
        np.savez(f"runs/baseline_E_{name}{SUF}.npz", **{k: np.asarray(v) for k, v in p.items()})
        for k, r in results[name].items():
            if isinstance(r, dict):
                print("%-20s %-20s loss %.4f  onset err lime %.1f lav %.1f  overlap %.2f  evals %d" %
                      (name, k, r["loss"], r["onset_err_lime"], r["onset_err_lav"], r["overlap"], r["evals"]))
    json.dump(results, open(f"runs/baselines{SUF}.json", "w"))
