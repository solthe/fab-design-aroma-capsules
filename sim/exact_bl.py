"""cmaes_bl on the EXACT concentric-coat solver (E30). Same design vector, depth mapping, materials and dose
QP as bilevel.make_vec_eval_bl / bench.VecEvalBL; only the per-coat responses G come from shell_exact
(no grid, no front diffusion). Coats can be split into `nsub` equal sub-shells of the same material so
the QP may grade the dose inside a coat (nsub = 1: one uniform dose per coat, like the old code).

Input -> output: x in [0,1]^(K-1+3K) -> coat depths (softmax, every coat and the core >= t_min) and
materials (argmax) -> exact unit responses G (K*nsub, n_out, 2) for the eater cfg -> exact convex QP for the
doses (each aroma's total fixed) -> loss of the target curves; params_of(x) -> the coat description
(thickness, material, lime/lavender dose) used everywhere else (recipes, animations, lab protocol)."""
import json, time
import numpy as np
import jax, jax.numpy as jnp
import common as Cm, designspaces as DS, bilevel as BL, shell_exact as SE

MATS = SE.MATS


def make_eval(cfg, Ct, dt, K, t_min=0.3, nsub=1):
    R = cfg.R_cap; Ct = jnp.asarray(Ct); amounts = jnp.asarray(cfg.amounts)
    if K * t_min > R + 1e-9:   # the softmax depth map would allow coats thinner than t_min (even negative)
        raise ValueError(f"infeasible: K={K} coats of >= {t_min} mm do not fit in R={R} mm")

    def design(x):
        b = DS.shell_depths((x[:K - 1] - 0.5) * 6.0, R, t_min)
        e = jnp.concatenate([jnp.zeros(1), b, jnp.full(1, R)])
        th = jnp.diff(e)
        mats = jnp.argmax(x[K - 1:].reshape(K, 3), 1)
        return th, mats

    def f(x):
        th, mats = design(x)
        ths = jnp.repeat(th / nsub, nsub); ms = jnp.repeat(mats, nsub)
        G = SE.responses(ths, ms, cfg)
        m, l = BL.place_aroma(G, Ct, dt, amounts, iters=300)
        return l, m

    fb = jax.jit(jax.vmap(f))

    def describe(x):
        x = jnp.asarray(x, jnp.float32); th, mats = design(x); _, m = jax.jit(f)(x)
        th, mats, m = np.asarray(th), np.asarray(mats), np.asarray(m).reshape(K, nsub, 2)
        rows, d0 = [], 0.0
        for k in range(K):
            row = dict(depth_mm=[round(d0, 4), round(d0 + float(th[k]), 4)], thickness_mm=round(float(th[k]), 4),
                       material=MATS[int(mats[k])], lime_mass=float(m[k, :, 0].sum()), lavender_mass=float(m[k, :, 1].sum()))
            if nsub > 1: row["sub_doses"] = m[k].round(5).tolist()
            rows.append(row); d0 += float(th[k])
        return rows

    return fb, describe


class Ev:
    """Batched evaluator with an FSE counter, compatible with bench.m_cmaes."""
    def __init__(self, cfg, Ct, dt, K, t_min=0.3, nsub=1, bs=64):
        self.fb, self.describe = make_eval(cfg, Ct, dt, K, t_min, nsub)
        self.d, self.n, self.hist, self.bs = (K - 1) + 3 * K, 0, [], bs

    def __call__(self, X):
        X = np.clip(np.atleast_2d(np.asarray(X, np.float32)), 0, 1); out = []
        for i in range(0, len(X), self.bs):
            xb = X[i:i + self.bs]; pad = self.bs - len(xb)
            xb2 = np.concatenate([xb, np.repeat(xb[-1:], pad, 0)]) if pad else xb
            out.append(np.asarray(self.fb(jnp.asarray(xb2))[0])[:len(xb)])
        L = np.concatenate(out).astype(np.float64); self.n += len(X); self.hist += L.tolist()
        return L


def exact_curves(desc, cfg):
    """Mouth-air curves of a coat description (handles sub_doses)."""
    th, mats, doses = [], [], []
    for r in desc:
        sd = r.get("sub_doses")
        if sd:
            n = len(sd); th += [r["thickness_mm"] / n] * n; mats += [MATS.index(r["material"])] * n; doses += sd
        else:
            th.append(r["thickness_mm"]); mats.append(MATS.index(r["material"])); doses.append([r.get("lime_mass", 0), r.get("lavender_mass", 0)])
    return np.asarray(SE.curves(jnp.asarray(th, jnp.float32), jnp.asarray(mats), jnp.asarray(doses, jnp.float32), cfg))


def optimise(tn, K, seed, budget=3500, t_min=0.3, nsub=1, cfg=None):
    import bench as Bn
    pr = Cm.Problem(tn, cfg) if cfg is not None else Cm.Problem(tn)
    ev = Ev(pr.cfg, pr.Ct, pr.dt, K, t_min, nsub)
    t0 = time.time(); x = Bn.m_cmaes(ev, budget, seed)
    desc = ev.describe(x)
    C = exact_curves(desc, pr.cfg)
    import optimize as O, robust as RB
    loss = float(O.curve_loss(jnp.asarray(C), pr.Ct, pr.dt)); f2 = [float(v) for v in RB.f2_of(C, np.asarray(pr.Ct), pr.t, pr.dt)]
    on = [float(np.interp(0.1 * C[:, i].max(), np.maximum.accumulate(C[:, i]), pr.t)) for i in range(2)]
    return dict(target=tn, K=K, seed=seed, t_min=t_min, nsub=nsub, budget=budget, loss=loss, qp_loss=float(min(ev.hist)),
                f2=f2, onset=on, peak=[float(pr.t[np.argmax(C[:, i])]) for i in range(2)], wall_s=time.time() - t0,
                design=desc, trace=np.minimum.accumulate(ev.hist)[::50].tolist())


if __name__ == "__main__":
    import sys
    r = optimise(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), budget=int(sys.argv[4]) if len(sys.argv) > 4 else 3500)
    print(json.dumps({k: v for k, v in r.items() if k not in ("design", "trace")}))
