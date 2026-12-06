"""E5: robustness under parameter uncertainty (course L18 'randomize what cannot be fitted';
pharma QbD 'design space'; Kan et al. 2026 robust drug design).

Uncertain inputs (ranges in PARAMS.md), sampled log-uniformly:
  sucking speeds (3), chewing factors (3), lime/lavender fat retention, clearance, bite time.
* evaluate(design) on N held-out samples -> loss distribution, f2 pass rate (both aromas f2 >= 50)
* robust shell design: CMA-ES outer, aroma placed by ONE convex QP that minimises the MEAN loss over
  S training samples (a sum of convex quadratics is convex), judged on held-out samples.
"""
import dataclasses, json, time, argparse
import numpy as np
import jax, jax.numpy as jnp

import aroma_sim as A
import optimize as O
import common as Cm
import designspaces as DS
import bilevel as BL

RANGES = dict(v_iso=(0.0025, 0.010), v_gel=(0.050, 0.150), v_cb=(0.008, 0.030),
              c_iso=(4.0, 20.0), c_gel=(1.0, 2.0), c_cb=(1.5, 4.0),
              k_lime=(0.10, 0.33), k_lav=(0.50, 0.90), lam=(0.1, 0.5), t_bite=(1.5, 6.0))


def sample_cfgs(n, seed, base=None):
    base = base or Cm.lit_fast()
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        s = {k: float(np.exp(rng.uniform(np.log(a), np.log(b)))) for k, (a, b) in RANGES.items()}
        out.append(dataclasses.replace(base, speeds=(s["v_iso"], s["v_gel"], s["v_cb"]),
                                       chew=(s["c_iso"], s["c_gel"], s["c_cb"]),
                                       kappa=((1.0, 1.0), (1.0, 1.0), (s["k_lime"], s["k_lav"])),
                                       lam=s["lam"], t_bite=s["t_bite"]))
    return out


def f2_of(C, Ct, t, dt):
    cum, cumt = np.cumsum(C, 0) * dt, np.cumsum(Ct, 0) * dt
    sel = np.arange(len(t))[(np.abs(t / 5 - np.round(t / 5)) < 1e-6)]
    d = 100 * (cum[sel] - cumt[sel]) / cumt[-1]
    return 50 * np.log10(100 / np.sqrt(1 + np.mean(d ** 2, 0)))


def evaluate(params_list, target, cfgs):
    """Loss and f2 of each design (list of params; aroma NOT re-snapped) under each sampled cfg."""
    L = np.zeros((len(params_list), len(cfgs))); F = np.zeros((len(params_list), len(cfgs), 2))
    for j, cfg in enumerate(cfgs):
        pr = Cm.Problem(target, cfg)
        for i, p in enumerate(params_list):
            C = np.asarray(pr.sim_j(p)["C"])
            # target area scales with this eater's clearance (optimize.target_curves normalisation)
            L[i, j] = float(O.curve_loss(jnp.asarray(C), pr.Ct, pr.dt))
            F[i, j] = f2_of(C, np.asarray(pr.Ct), pr.t, pr.dt)
    return L, F


def robust_shells(target, K=6, S=8, budget=1500, seed=0, nominal=False):
    """CMA-ES over thickness+material; aroma by the multi-sample convex QP (mean loss over S samples)."""
    import cma
    cfgs = [Cm.lit_fast()] if nominal else sample_cfgs(S, 1000 + seed)
    probs = [Cm.Problem(target, c) for c in cfgs]
    grid = probs[0].grid
    d = (K - 1) + 3 * K
    amounts = jnp.asarray(probs[0].cfg.amounts)

    def design(x):
        th = dict(t=(x[:K - 1] - 0.5) * 6.0, m=jax.nn.one_hot(jnp.argmax(x[K - 1:].reshape(K, 3), 1), 3))
        reg = jax.nn.one_hot(jnp.argmax(BL.shells_regions(th, grid, 6.0, probs[0].cfg.dx), 0), K, axis=0)
        ml = jnp.einsum("knz,kc->cnz", reg, jnp.log(jnp.clip(th["m"], 1e-6, 1.0))) / 8.0
        return th, reg, ml

    def f(x):
        th, reg, ml = design(x)
        Gs = [BL.response(ml, reg, dataclasses.replace(pr.cfg, filter_radius=0.0), grid)[0] for pr in probs]
        G = jnp.concatenate(Gs, 1)                           # stack samples along time: mean loss
        Ct = jnp.concatenate([pr.Ct for pr in probs], 0)
        m, l = place_multi(G, Ct, probs, amounts)
        return l, m

    fb = jax.jit(jax.vmap(f))
    rng = np.random.default_rng(seed)
    best = (np.inf, None); n = 0
    while n < budget:
        es = cma.CMAEvolutionStrategy(rng.random(d), 0.3, dict(bounds=[0, 1], verbose=-9, popsize=32,
                                                               seed=int(rng.integers(1, 1e6))))
        while n < budget and not es.stop():
            X = np.clip(np.array(es.ask()), 0, 1).astype(np.float32)
            L = np.asarray(fb(jnp.asarray(X))[0]).astype(float); n += len(X)
            es.tell(list(X), L.tolist())
            j = int(np.argmin(L))
            if L[j] < best[0]:
                best = (float(L[j]), X[j])
    x = jnp.asarray(best[1])
    th, reg, ml = design(x)
    _, m = jax.jit(f)(x)
    params = dict(mat_logits=ml, aroma_logits=BL.aroma_logits_from_masses(m, reg, grid))
    return params, DS.describe_shells(th, 6.0, masses=np.asarray(m)), best[0]


def place_multi(G, Ct, probs, amounts, iters=300):
    """Convex QP for the mean over samples: each sample's loss is normalised by its own target scale."""
    nS = len(probs); T = probs[0].Ct.shape[0]; dt = probs[0].dt
    R = G.shape[0]

    def loss_i(m, i):
        tot = 0.0
        for s in range(nS):
            Gs = G[:, s * T:(s + 1) * T, i]; Cts = Ct[s * T:(s + 1) * T, i]
            C = Gs.T @ m
            cum, cumt = jnp.cumsum(C) * dt, jnp.cumsum(Cts) * dt
            tot = tot + jnp.mean(((cum - cumt) / (cumt.max() + 1e-9)) ** 2) \
                + 0.5 * jnp.mean(((C - Cts) / (Cts.max() + 1e-9)) ** 2)
        return tot / nS

    def proj(v, s):
        u = jnp.sort(v)[::-1]; css = jnp.cumsum(u); j = jnp.arange(1, v.size + 1)
        rho = jnp.max(jnp.where(u - (css - s) / j > 0, j, 0))
        return jnp.maximum(v - (css[rho - 1] - s) / rho, 0.0)

    def solve(i):
        g = jax.grad(lambda m: loss_i(m, i))
        hv = lambda v: jax.jvp(g, (jnp.zeros(R),), (v,))[1]
        v = jnp.ones(R) / jnp.sqrt(R)
        for _ in range(20):
            v = hv(v); v = v / (jnp.linalg.norm(v) + 1e-12)
        Lc = jnp.vdot(v, hv(v)) * 1.2 + 1e-12
        m0 = jnp.full(R, amounts[i] / R)

        def body(c, _):
            m, y, tk = c
            mn = proj(y - g(y) / Lc, amounts[i]); tn = (1 + jnp.sqrt(1 + 4 * tk ** 2)) / 2
            return (mn, mn + ((tk - 1) / tn) * (mn - m), tn), None
        (m, _, _), _ = jax.lax.scan(body, (m0, m0, 1.0), None, length=iters)
        return m, loss_i(m, i)

    (a, la), (b, lb) = solve(0), solve(1)
    return jnp.stack([a, b], 1), la + lb


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=Cm.TARGETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--budget", type=int, default=1500)
    ap.add_argument("--n_test", type=int, default=64)
    a = ap.parse_args()
    test = sample_cfgs(a.n_test, 777)
    res = []
    for tn in a.targets:
        for s in a.seeds:
            for kind in ("nominal", "robust"):
                t0 = time.time()
                p, desc, ltrain = robust_shells(tn, seed=s, budget=a.budget, nominal=(kind == "nominal"))
                Ln, Fn = evaluate([p], tn, [Cm.lit_fast()])
                L, F = evaluate([p], tn, test)
                rec = dict(target=tn, seed=s, kind=kind, train_loss=ltrain, nominal_loss=float(Ln[0, 0]),
                           test_mean=float(L.mean()), test_p50=float(np.median(L)), test_p90=float(np.percentile(L, 90)),
                           f2_pass=float(np.mean((F[0] >= 50).all(-1))), wall_s=time.time() - t0, design=desc,
                           test_losses=L[0].tolist())
                res.append(rec)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                                  if k not in ("design", "test_losses")}), flush=True)
                json.dump(res, open("runs/v2/e5_robust.json", "w"), indent=1)
