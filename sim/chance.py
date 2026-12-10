"""E9: design for the f2 PASS RATE under parameter uncertainty, with an exact convex inner problem.

The FDA similarity factor f2 = 50 log10(100 / sqrt(1 + msd)) on the cumulative release (sampled every
5 s, in % of the total) passes (f2 >= 50) iff msd <= 99. With the coats fixed, the cumulative curve is
linear in the aroma doses m, so X_s(m) = msd_s(m) / 99 is a convex quadratic for every parameter draw
s, and pass <=> X_s <= 1. We minimize, per aroma and over the dose simplex,

    J(m) = rho_tau(X_1(m), ..., X_S(m)) + w * mean_s loss_s(m),
    rho_tau(X) = tau * log mean_s exp(X_s / tau)          (entropic risk: convex, tail-seeking)

Composition of a convex non-decreasing function with convex functions is convex, so the inner
problem is an exact convex program (FISTA with backtracking + simplex projection). The coats
(thickness, material) are searched by CMA-ES outside, as in cmaes_bl. Compared with E5 (mean loss over
the same S = 8 training draws), this targets the quantity the pharma test actually checks.
Kinds: f2risk (S = 8 draws), f2nominal (S = 1, the nominal parameters: isolates "right objective"
from "robustness"), and the E5 objectives for comparison at any t_min: lossnominal (checkpoint loss at
nominal parameters) and lossrobust (mean checkpoint loss over the S draws).
Result of the first version (entropic risk, kind f2risk): WORSE pass rates (0-6%), because the risk
measure is dominated by draws where no design can pass. Second version, kind f2pass: the inner dose
problem minimizes the expected excess over the pass line, E[(X - 1)+] (smoothed hinge, convex, hopeless
draws only count linearly), and the outer CMA-ES ranks coat designs by the share of 16 training draws
that pass both aromas (the outer search is black-box, so it can use the discrete pass count directly).
"""
import argparse, dataclasses, json, time
import numpy as np, jax, jax.numpy as jnp
import common as Cm, bilevel as BL, designspaces as DS
import robust as RB

TAU, W = 0.25, 1.0
HT = 0.05            # smoothing of the hinge (f2pass)


def proj(v, s):
    u = jnp.sort(v)[::-1]; css = jnp.cumsum(u); j = jnp.arange(1, v.size + 1)
    rho = jnp.max(jnp.where(u - (css - s) / j > 0, j, 0))
    return jnp.maximum(v - (css[rho - 1] - s) / rho, 0.0)


def make_obj(Gs, Cts, dt, sel, tau=TAU, w=W, risk=True, hinge=False):
    """Gs (S, R, T) unit responses of one aroma, Cts (S, T) its targets -> J(m), X(m)."""
    cumt = jnp.cumsum(Cts, 1) * dt                                    # (S, T)

    def parts(m):
        C = jnp.einsum("srt,r->st", Gs, m)
        cum = jnp.cumsum(C, 1) * dt
        d = 100.0 * (cum[:, sel] - cumt[:, sel]) / cumt[:, -1:]
        X = jnp.mean(d ** 2, 1) / 99.0
        loss = jnp.mean(((cum - cumt) / cumt.max(1, keepdims=True)) ** 2, 1) \
            + 0.5 * jnp.mean(((C - Cts) / (Cts.max(1, keepdims=True) + 1e-9)) ** 2, 1)
        return X, loss

    def J(m):
        X, loss = parts(m)
        if not risk:                                                     # E5-style: mean loss only
            return jnp.mean(loss)
        if hinge:                                                        # expected excess over the pass line
            return jnp.mean(HT * jax.nn.softplus((X - 1.0) / HT)) + w * jnp.mean(loss)
        return tau * (jax.nn.logsumexp(X / tau) - jnp.log(X.shape[0])) + w * jnp.mean(loss)
    return J, parts


def fista(J, R, amount, iters=150):
    g = jax.grad(J)
    m0 = jnp.full(R, amount / R)

    def step(c, _):
        m, y, t, L = c
        fy, gy = J(y), g(y)

        def cond(s):
            L_, z = s
            return (J(z) > fy + jnp.vdot(gy, z - y) + 0.5 * L_ * jnp.sum((z - y) ** 2) + 1e-12) & (L_ < 1e9)

        def body(s):
            L_ = s[0] * 2.0
            return L_, proj(y - gy / L_, amount)
        L, z = jax.lax.while_loop(cond, body, (L, proj(y - gy / L, amount)))
        tn = (1 + jnp.sqrt(1 + 4 * t ** 2)) / 2
        z = jnp.where(J(z) <= J(m), z, m)                                 # monotone FISTA
        return (z, z + ((t - 1) / tn) * (z - m), tn, L * 0.9), None
    (m, _, _, _), _ = jax.lax.scan(step, (m0, m0, 1.0, 1.0), None, length=iters)
    return m, J(m)


def design_shells(target, kind, K=6, S=8, budget=1500, seed=0, t_min=0.5, cfgs=None):
    import cma
    if cfgs is None:
        cfgs = [Cm.lit_fast()] if kind.endswith("nominal") else RB.sample_cfgs(16 if kind == "f2pass" else S, 1000 + seed)
    probs = [Cm.Problem(target, c) for c in cfgs]
    grid, dt, t = probs[0].grid, probs[0].dt, np.asarray(probs[0].t)
    sel = jnp.asarray(np.arange(len(t))[np.abs(t / 5 - np.round(t / 5)) < 1e-6])
    Cts = jnp.stack([pr.Ct for pr in probs])                             # (S, T, 2)
    amounts = jnp.asarray(probs[0].cfg.amounts)
    d = (K - 1) + 3 * K

    def design(x):
        th = dict(t=(x[:K - 1] - 0.5) * 6.0, m=jax.nn.one_hot(jnp.argmax(x[K - 1:].reshape(K, 3), 1), 3))
        reg = jax.nn.one_hot(jnp.argmax(BL.shells_regions(th, grid, 6.0, probs[0].cfg.dx, t_min), 0), K, axis=0)
        ml = jnp.einsum("knz,kc->cnz", reg, jnp.log(jnp.clip(th["m"], 1e-6, 1.0))) / 8.0
        return th, reg, ml

    def f(x):
        th, reg, ml = design(x)
        G = jnp.stack([BL.response(ml, reg, dataclasses.replace(pr.cfg, filter_radius=0.0), grid)[0]
                       for pr in probs])                                 # (S, R, T, 2)
        ms, Js, Xs = [], [], []
        for i in range(2):
            J, parts = make_obj(G[..., i], Cts[..., i], dt, sel, risk=kind.startswith("f2"), hinge=(kind == "f2pass"))
            m, j = fista(J, K, amounts[i]); ms.append(m); Js.append(j); Xs.append(parts(m)[0])
        if kind == "f2pass":     # outer search on what is tested: share of training draws passing both
            passed = jnp.mean((Xs[0] <= 1.0) & (Xs[1] <= 1.0))
            return -passed + 0.01 * (Js[0] + Js[1]), jnp.stack(ms, 1)
        return Js[0] + Js[1], jnp.stack(ms, 1)

    fb = jax.jit(jax.vmap(f))
    rng = np.random.default_rng(seed)
    best = (np.inf, None); n = 0
    while n < budget:
        es = cma.CMAEvolutionStrategy(rng.random(d), 0.3, dict(bounds=[0, 1], verbose=-9, popsize=32,
                                                               seed=int(rng.integers(1, 1e6))))
        while n < budget and not es.stop():
            X = np.clip(np.array(es.ask()), 0, 1).astype(np.float32)
            L = np.nan_to_num(np.asarray(fb(jnp.asarray(X))[0]).astype(float), nan=1e9); n += len(X)
            es.tell(list(X), L.tolist())
            j = int(np.argmin(L))
            if L[j] < best[0]:
                best = (float(L[j]), X[j])
    x = jnp.asarray(best[1])
    th, reg, ml = design(x)
    _, m = jax.jit(f)(x)
    params = dict(mat_logits=ml, aroma_logits=BL.aroma_logits_from_masses(m, reg, grid))
    return params, DS.describe_shells(th, 6.0, t_min=t_min, masses=np.asarray(m)), best[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=Cm.TARGETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--kinds", nargs="+", default=["f2nominal", "f2risk"])
    ap.add_argument("--budget", type=int, default=1500)
    ap.add_argument("--tmin", type=float, default=0.5)
    ap.add_argument("--out", default="runs/v2/e9_chance.json")
    a = ap.parse_args()
    test = RB.sample_cfgs(64, 777)                                       # same held-out draws as E5
    res = []
    for tn in a.targets:
        for s in a.seeds:
            for kind in a.kinds:
                t0 = time.time()
                p, desc, jtrain = design_shells(tn, kind, seed=s, budget=a.budget, t_min=a.tmin)
                Ln, Fn = RB.evaluate([p], tn, [Cm.lit_fast()])
                L, F = RB.evaluate([p], tn, test)
                rec = dict(target=tn, seed=s, kind=kind, t_min=a.tmin, train_obj=jtrain, nominal_loss=float(Ln[0, 0]),
                           nominal_f2=Fn[0, 0].tolist(), test_mean=float(L.mean()), test_p50=float(np.median(L)),
                           test_p90=float(np.percentile(L, 90)), f2_pass=float(np.mean((F[0] >= 50).all(-1))),
                           f2_pass_each=np.mean(F[0] >= 50, 0).tolist(), wall_s=time.time() - t0, design=desc,
                           test_losses=L[0].tolist(), test_f2=F[0].tolist())
                res.append(rec)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                                  if k not in ("design", "test_losses", "test_f2")}), flush=True)
                json.dump(res, open(a.out, "w"), indent=1)
