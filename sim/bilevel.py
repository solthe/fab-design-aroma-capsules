"""Bilevel design: exact convex aroma placement inside a gradient material optimizer (NEW in v2).

Observation. With the material field fixed, each region r (a shell, a bead or a voxel) has a fixed
dissolution history: the fraction F_r(t) of its solid that is gone at time t. Aroma leaves with the
solid, so mouth-air concentration is LINEAR in the aroma masses m_i(r):

    C_i(t) = sum_r  m_i(r) * kappa_i(mat_r) * G_r(t),   G_r = clearance filter of dF_r/dt

and the checkpoint loss (cumulative + pointwise squared mismatch) is a convex quadratic in m_i.
With sum_r m_i(r) = amount_i and m_i >= 0 (equal aroma amounts), the best aroma placement for a
given material field is a convex QP on a simplex: solved exactly (FISTA + simplex projection).

Outer loop: Adam on the material parameters with the envelope-theorem gradient
dL*/dtheta = dL/dtheta |_{m = m*(theta)} (m* held fixed), so the joint non-convexity on the
aroma channel disappears and aroma can be GRADED: a shell may carry lime and lavender at
chosen concentrations (one ink per aroma level when fabricated).
"""
import dataclasses
import jax
import jax.numpy as jnp
import numpy as np
import optax

import aroma_sim as A
import optimize as O
import designspaces as DS


# ------------------------------------------------------------------ region response operator
def response(mat_logits, regions, cfg, grid, sub=4):
    """G (n_regions, n_out, 2): mouth-air response of a unit aroma mass placed uniformly in each region.

    regions: (n_regions, nr, nz) nonnegative weights (membership). The material field is mat_logits.
    Runs the simulator once (aroma channel irrelevant to erosion) at sub x finer output spacing.
    """
    fine = dataclasses.replace(cfg, n_out=cfg.n_out * sub, filter_radius=cfg.filter_radius)
    sim, g = A.make_simulator(fine)
    dummy = jnp.zeros((3,) + mat_logits.shape[1:]).at[1].set(1.0)
    out = sim(dict(mat_logits=mat_logits, aroma_logits=dummy), 8.0)
    phi = out["phi"]                                                   # (T, nr, nz)
    w0 = g["phi0"] * g["Vw"]
    gone = (g["phi0"][None] - phi) * g["Vw"][None]                    # dissolved volume per cell
    vol_r = jnp.einsum("rnz,nz->r", regions, w0) + 1e-12
    F = jnp.einsum("rnz,tnz->rt", regions, gone) / vol_r[:, None]     # fraction of region dissolved
    F = jnp.concatenate([jnp.zeros((F.shape[0], 1)), F], 1)
    dF = jnp.diff(F, axis=1)                                          # (R, T)
    m = jax.nn.softmax(8.0 * A._filter(mat_logits, cfg), axis=0)
    kap = (jnp.asarray(cfg.kappa) if cfg.kappa is not None else jnp.ones((3, 2)))
    kap_r = jnp.einsum("rnz,cnz,ca->ra", regions * w0, m, kap) / vol_r[:, None]   # (R, 2)
    dt_o = cfg.T / fine.n_out
    a = jnp.exp(-cfg.lam * dt_o)

    def filt(x):  # clearance filter along time, as in the simulator
        def st(c, u):
            c = c * a + u / cfg.V_mouth
            return c, c
        return jax.lax.scan(st, jnp.zeros(x.shape[0]), x.T)[1].T

    Cunit = filt(dF)[:, sub - 1::sub]                                  # (R, n_out)
    return Cunit[..., None] * kap_r[:, None, :], vol_r, F


def place_aroma(G, Ct, dt, amounts, iters=500):
    """Exact convex QP: masses m (R, 2) >= 0, sum_r m[:, i] = amount_i, minimizing curve_loss."""
    R = G.shape[0]

    def loss_i(m, i):
        C = G[:, :, i].T @ m                                           # (T,)
        cum, cumt = jnp.cumsum(C) * dt, jnp.cumsum(Ct[:, i]) * dt
        return (jnp.mean(((cum - cumt) / (cumt.max() + 1e-9)) ** 2)
                + 0.5 * jnp.mean(((C - Ct[:, i]) / (Ct[:, i].max() + 1e-9)) ** 2))

    def proj(v, s):
        u = jnp.sort(v)[::-1]; css = jnp.cumsum(u); j = jnp.arange(1, v.size + 1)
        rho = jnp.max(jnp.where(u - (css - s) / j > 0, j, 0))
        return jnp.maximum(v - (css[rho - 1] - s) / rho, 0.0)

    def solve(i):
        g = jax.grad(lambda m: loss_i(m, i))
        hv = lambda v: jax.jvp(g, (jnp.zeros(R),), (v,))[1]
        v = jnp.ones(R) / jnp.sqrt(R)
        for _ in range(30):
            v = hv(v); v = v / (jnp.linalg.norm(v) + 1e-12)
        Lc = jnp.vdot(v, hv(v)) * 1.2 + 1e-12
        m0 = jnp.full(R, amounts[i] / R)

        def body(c, _):
            m, y, tk = c
            mn = proj(y - g(y) / Lc, amounts[i])
            tn = (1 + jnp.sqrt(1 + 4 * tk ** 2)) / 2
            return (mn, mn + ((tk - 1) / tn) * (mn - m), tn), None
        (m, _, _), _ = jax.lax.scan(body, (m0, m0, 1.0), None, length=iters)
        return m, loss_i(m, i)

    (m0, l0), (m1, l1) = solve(0), solve(1)
    return jnp.stack([m0, m1], 1), l0 + l1


def aroma_logits_from_masses(m, regions, grid, beta=8.0):
    """Per-cell aroma logits that reproduce masses m (R, 2) in the simulator's normalization."""
    w0 = grid["phi0"] * grid["Vw"]
    vol_r = jnp.einsum("rnz,nz->r", regions, w0) + 1e-12
    conc = jnp.einsum("rnz,ra->anz", regions, m / vol_r[:, None])     # mass per volume, (2, nr, nz)
    s = jnp.max(conc.sum(0)) + 1e-12
    p = conc / s
    pn = jnp.clip(1.0 - p.sum(0), 1e-6, 1.0)
    P = jnp.concatenate([pn[None], jnp.clip(p, 1e-6, 1.0)], 0)
    return jnp.log(P) / beta


# ------------------------------------------------------------------ outer loop (shells)
def shells_regions(th, grid, R, dx, t_min=0.5):
    """Membership (K, nr, nz) of each shell, smooth in thickness."""
    b = DS.shell_depths(th["t"], R, t_min)
    d = (R - grid["rho"])[None]
    s = jax.nn.sigmoid((d - b[:, None, None]) / (0.25 * dx))
    one = jnp.ones_like(d); zero = jnp.zeros_like(d)
    return jnp.concatenate([one, s], 0) - jnp.concatenate([s, zero], 0)


def optimize_shells_bilevel(prob, K=6, steps=150, seed=0, lr=0.08, t_min=0.5, log=None, th0=None):
    cfg, grid = prob.cfg, prob.grid
    cfg0 = dataclasses.replace(cfg, filter_radius=0.0)
    sim, _ = A.make_simulator(cfg0)
    amounts = jnp.asarray(cfg.amounts)
    th = th0 if th0 is not None else DS.shells_init(jax.random.PRNGKey(seed), K, scale=0.5)
    th = dict(t=th["t"], m=th["m"])
    opt = optax.adam(lr); st = opt.init(th)

    def mat_logits(th, beta_m):
        reg = shells_regions(th, grid, cfg.R_cap, cfg.dx, t_min)
        soft = jax.nn.softmax(beta_m * th["m"], -1)
        hardm = jax.nn.one_hot(jnp.argmax(th["m"], -1), 3)
        # straight-through once beta_m is large: hard forward, soft gradient
        P = jnp.where(beta_m >= 50.0, soft + jax.lax.stop_gradient(hardm - soft), soft)
        return jnp.einsum("knz,kc->cnz", reg, jnp.log(jnp.clip(P, 1e-6, 1.0))) / 8.0, reg

    def inner(th, beta_m):
        ml, reg = mat_logits(th, beta_m)
        G, _, _ = response(ml, reg, cfg0, grid)
        m, l = place_aroma(G, prob.Ct, prob.dt, amounts)
        return m

    inner_j = jax.jit(inner)

    def outer_loss(th, m, beta_m):
        ml, reg = mat_logits(th, beta_m)
        al = aroma_logits_from_masses(m, reg, grid)
        return O.curve_loss(sim(dict(mat_logits=ml, aroma_logits=al), 8.0)["C"], prob.Ct, prob.dt)

    vg = jax.jit(jax.value_and_grad(outer_loss))
    upd = jax.jit(lambda th, st, g: (lambda u: (optax.apply_updates(th, u[0]), u[1]))(opt.update(g, st, th)))
    hist = []
    for k in range(steps):
        frac = k / max(steps - 1, 1)                                   # material continuation, then
        beta_m = 1.0 * 30.0 ** (frac / 0.7) if frac < 0.7 else 50.0  # straight-through hard phase
        m = jax.lax.stop_gradient(inner_j(th, beta_m))
        l, g = vg(th, m, beta_m)
        th, st = upd(th, st, g)
        hist.append(float(l))
        if log and k % 25 == 0:
            log(f"bilevel K={K} it {k} loss {float(l):.4f}")
    # final: hard materials, exact placement
    thh = dict(t=th["t"], m=jax.nn.one_hot(jnp.argmax(th["m"], 1), 3) * 10.0)
    m = inner_j(thh, 50.0)
    ml, reg = mat_logits(thh, 50.0)
    al = aroma_logits_from_masses(m, reg, grid)
    return dict(th=thh, masses=np.asarray(m), params=dict(mat_logits=ml, aroma_logits=al),
                loss=float(O.curve_loss(sim(dict(mat_logits=ml, aroma_logits=al), 8.0)["C"], prob.Ct, prob.dt)),
                hist=hist)


# ------------------------------------------------------------------ gradient-free outer + exact inner
def make_vec_eval_bl(prob, K, t_min=0.5):
    """x in [0,1]^(K-1+3K) -> loss of the shell design with OPTIMAL graded aroma placement.
    One call = one erosion simulation (aroma-independent) + one small convex QP per aroma."""
    cfg0 = dataclasses.replace(prob.cfg, filter_radius=0.0)
    grid = prob.grid
    amounts = jnp.asarray(prob.cfg.amounts)

    def design(x):
        t = (x[:K - 1] - 0.5) * 6.0
        m = jax.nn.one_hot(jnp.argmax(x[K - 1:].reshape(K, 3), 1), 3)
        th = dict(t=t, m=m)
        reg = shells_regions(th, grid, prob.cfg.R_cap, prob.cfg.dx, t_min)
        reg = jax.nn.one_hot(jnp.argmax(reg, 0), K, axis=0)          # hard shell membership
        ml = jnp.einsum("knz,kc->cnz", reg, jnp.log(jnp.clip(m, 1e-6, 1.0))) / 8.0
        return th, reg, ml

    def f(x):
        th, reg, ml = design(x)
        G, _, _ = response(ml, reg, cfg0, grid)
        m, l = place_aroma(G, prob.Ct, prob.dt, amounts, iters=300)
        return l, m

    fb = jax.jit(jax.vmap(f))

    def params_of(x):
        th, reg, ml = design(jnp.asarray(x))
        _, m = jax.jit(f)(jnp.asarray(x))
        return dict(mat_logits=ml, aroma_logits=aroma_logits_from_masses(m, reg, grid)), th, m

    return fb, params_of
