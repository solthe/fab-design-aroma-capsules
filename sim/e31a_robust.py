"""E31a: fracture-robust coat design.

x in [0,1]^(K-1+3K) (the exact_bl / bench coat vector) -> coat thicknesses (>= t_min) and materials ->
3D unit-dose responses G_s for every training fracture scenario s (e31_core, one arrival solve per scenario)
-> exact expected-loss dose QP (sum_s w_s curve_loss, doses >= 0, each aroma's total fixed) -> objective.
CMA-ES (bench.m_cmaes, IPOP restarts) warm-started with the exact concentric optimum (E30).

usage: python e31a_robust.py TARGET SEED [--budget 1500] [--dx 0.2] [--brittle 0] -> runs/v2/e31/a/<target>_s<seed>[_brittle].json
"""
import argparse, json, glob, os, time
import numpy as np
import jax, jax.numpy as jnp

import common as Cm, designspaces as DS, shell_exact as SE, bench as Bn
import e31_core as E

SHORT = dict(sequential="seq", lavender_first="lav", burst_then_sustain="bur", alternating="alt")
TRAIN = dict(per_n=(4, 3, 3), seed=1001)
HELD = dict(per_n=(16, 12, 12), seed=2002)


def baseline(target, K=5, t_min=0.3):
    fs = glob.glob(f"runs/v2/e30/core/{SHORT[target]}_K{K}_t{t_min}_n1_s*.json")
    recs = [json.load(open(f)) for f in fs]
    r = min(recs, key=lambda r: r["loss"])
    r["file"] = min(fs, key=lambda f: json.load(open(f))["loss"])
    return r


def x_from_desc(desc, R=6.0, t_min=0.3):
    shells = [dict(t=r["thickness_mm"], m=r["material"], a="none") for r in desc]
    K = len(shells)
    return DS.shells_to_vec(shells, R, t_min)[:(K - 1) + 3 * K]


def design(x, K, R=6.0, t_min=0.3):
    b = DS.shell_depths((x[:K - 1] - 0.5) * 6.0, R, t_min)
    th = jnp.diff(jnp.concatenate([jnp.zeros(1), b, jnp.full(1, R)]))
    return th, jnp.argmax(x[K - 1:].reshape(K, 3), 1)


class EvRobust:
    def __init__(self, target, K, dx, scen, w, t_min=0.3, cfg=None):
        self.pr = Cm.Problem(target) if cfg is None else Cm.Problem(target, cfg)
        cfg = self.pr.cfg
        self.K, self.t_min = K, t_min
        self.S = E.Solver(E.Geom(dx=dx), n_reg=K)
        self.scen = {k: jnp.asarray(v) for k, v in scen.items()}
        self.w = jnp.asarray(w)
        self.rates = E.rates_of(cfg)
        amounts = jnp.asarray(cfg.amounts); Ct = jnp.asarray(self.pr.Ct); dt = self.pr.dt

        def f(x):
            th, mats = design(x, K, cfg.R_cap, t_min)
            mat, reg = E.coat_fields(th, mats, self.S.depth, cfg.R_cap)
            G, _ = self.S._responses_batch(mat, reg, self.scen, self.rates)
            m, l = E.place_aroma_multi(G, self.w, Ct, dt, amounts, iters=300)
            return l / self.w.sum(), m, E.curve_losses(G, m, Ct, dt)
        self.f = jax.jit(f)
        self.d, self.n, self.hist = (K - 1) + 3 * K, 0, []

    def __call__(self, X):
        X = np.clip(np.atleast_2d(np.asarray(X, np.float32)), 0, 1)
        L = np.array([float(self.f(jnp.asarray(x))[0]) for x in X])
        self.n += len(X); self.hist += L.tolist()
        return L


def describe(ev, x):
    th, mats = design(jnp.asarray(x, jnp.float32), ev.K, 6.0, ev.t_min)
    l, m, Ls = ev.f(jnp.asarray(x, jnp.float32))
    th, mats, m = np.asarray(th), np.asarray(mats), np.asarray(m)
    rows, d0 = [], 0.0
    for k in range(ev.K):
        rows.append(dict(depth_mm=[round(d0, 4), round(d0 + float(th[k]), 4)], thickness_mm=round(float(th[k]), 4),
                         material=SE.MATS[int(mats[k])], lime_mass=float(m[k, 0]), lavender_mass=float(m[k, 1])))
        d0 += float(th[k])
    return rows, float(l), np.asarray(Ls).tolist()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("target"); ap.add_argument("seed", type=int)
    ap.add_argument("--budget", type=int, default=1500)
    ap.add_argument("--dx", type=float, default=0.2)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--brittle", type=int, default=0)
    a = ap.parse_args()
    os.makedirs("runs/v2/e31/a", exist_ok=True)
    scen, w, ns = E.scenario_set(TRAIN["per_n"], TRAIN["seed"], brittle=bool(a.brittle))
    base = baseline(a.target, a.K)
    x0 = x_from_desc(base["design"])
    ev = EvRobust(a.target, a.K, a.dx, scen, w)
    t0 = time.time()
    l0 = ev(x0[None])[0]
    print(f"{a.target} s{a.seed}: baseline (exact optimum, robust re-dosed) train expected loss {l0:.4f}", flush=True)
    x = Bn.m_cmaes(ev, a.budget, a.seed, x0=[x0])
    rows, l, Ls = describe(ev, x)
    out = dict(target=a.target, seed=a.seed, K=a.K, dx=a.dx, budget=a.budget, brittle=bool(a.brittle),
               train=TRAIN, weights=w.tolist(), n_cracks=ns.tolist(), baseline_file=base["file"],
               baseline_train_redosed=float(l0), train_expected=l, train_losses=Ls, design=rows,
               trace=np.minimum.accumulate(ev.hist)[::25].tolist(), wall_s=time.time() - t0)
    fn = f"runs/v2/e31/a/{a.target}_s{a.seed}{'_brittle' if a.brittle else ''}.json"
    json.dump(out, open(fn, "w"), indent=1)
    print(f"{a.target} s{a.seed}: robust train expected {l:.4f} (baseline re-dosed {l0:.4f}) {time.time() - t0:.0f}s -> {fn}", flush=True)
