"""Diffusion-aware aroma transport (E14), differentiable, on the aroma_sim grid.

Same erosion as aroma_sim (Godunov level set, bite, chew factors), plus aroma DIFFUSION inside the
intact solid (per-material D, as in the independent solver indep/hifi_ca.py) with dissolved or
outside cells acting as perfect sinks: aroma that diffuses out reaches the saliva/air like aroma
released by erosion (scaled by the releasing cell's fat retention kappa).

Diffusion is linear in the aroma field, so the mouth-air curve stays LINEAR in the per-coat doses:
transport(A0) with one unit-dose channel per coat gives the response matrix G, and the exact convex
dosing of bilevel.py applies unchanged ("diffusion-aware exact dosing").
With D = 0, transport() reproduces aroma_sim exactly (test in __main__).
"""
import dataclasses
import jax, jax.numpy as jnp
import numpy as np
import aroma_sim as A
import bilevel as BL
import designspaces as DS

PHI_S = 0.2
D_MAT = (1e-7, 5e-4, 1e-6)          # mm^2/s: isomalt, gelatin (hydrated), cocoa butter (indep/hifi_ca.py)


def _shift(x, di, dj):
    """x[..., i+di, j+dj] with zero fill (liquid) outside the grid; axis mirror handled by zero area."""
    nr, nz = x.shape[-2], x.shape[-1]
    pad = [(0, 0)] * (x.ndim - 2) + [(1, 1), (1, 1)]
    p = jnp.pad(x, pad)
    return p[..., 1 + di:1 + di + nr, 1 + dj:1 + dj + nz]


def make_transport(cfg, D=D_MAT):
    """Returns (transport, grid). transport(mat_logits, A0) -> Cair (n_out, channels, 2): mouth-air
    concentration produced by each aroma channel A0[c] (mass per cell), for both aromas' kappa."""
    grid = A.build_grid(cfg)
    n_in = int(round(cfg.T / cfg.dt / cfg.n_out))
    dt = cfg.T / (cfg.n_out * n_in)
    dx, Vw = cfg.dx, grid["Vw"]
    r = grid["R"]
    a_rp = 2 * jnp.pi * (r + dx / 2) * dx                  # face towards r + dx
    a_rm = 2 * jnp.pi * jnp.clip(r - dx / 2, 0.0) * dx      # towards r - dx (zero at the axis)
    a_z = 2 * jnp.pi * r * dx                              # towards z +- dx
    faces = ((1, 0, a_rp), (-1, 0, a_rm), (0, 1, a_z), (0, -1, a_z))

    def transport(mat_logits, A0, beta=8.0):
        m = jax.nn.softmax(beta * mat_logits, axis=0)
        v = jnp.tensordot(jnp.asarray(cfg.speeds), m, axes=1)
        chew_m = jnp.tensordot(jnp.asarray(cfg.chew), m, axes=1)
        kap = jnp.tensordot(jnp.asarray(cfg.kappa).T, m, axes=1)     # (2, nr, nz)
        Dc = jnp.tensordot(jnp.asarray(D), m, axes=1)

        def step(state, t):
            phi, Am, C = state
            chew = 1.0 + (chew_m - 1.0) * jax.nn.sigmoid((t - cfg.t_bite) / cfg.chew_width)
            g = A.erosion_gradient(phi, dx)
            dphi = jnp.minimum(dt * chew * v * g, phi)
            frac = jnp.where(phi > 1e-9, dphi / jnp.maximum(phi, 1e-9), 0.0)
            e_rel = Am * frac
            Am = Am - e_rel
            phi = phi - dphi
            # diffusion in the solid: c = mass per solid volume; sinks = dissolved / outside cells
            # cells less than PHI_S solid count as liquid (sinks): keeps the explicit scheme stable
            # (outflow per step ~ 2 D dt / (dx^2 phi) must stay << 1) and is physically a broken-up cell
            solid = (phi > PHI_S).astype(phi.dtype)
            c = Am / (Vw * jnp.maximum(phi, PHI_S)) * solid
            dA = jnp.zeros_like(Am); sink = jnp.zeros_like(Am)
            for di, dj, area in faces:
                cn, Dn, sn = _shift(c, di, dj), _shift(Dc, di, dj), _shift(solid, di, dj)
                Dh = jnp.where(sn > 0, 2 * Dc * Dn / (Dc + Dn + 1e-12), 2 * Dc)
                fl = Dh * area / dx * (cn * sn - c) * dt * solid           # into this cell (<0: out)
                dA = dA + jnp.where(sn > 0, fl, 0.0)
                sink = sink - jnp.where(sn > 0, 0.0, fl)                   # mass lost to the liquid
            sink = jnp.minimum(sink, Am + dA)
            Am = Am + dA - sink
            rel = e_rel + sink                                             # (ch, nr, nz)
            dair = jnp.einsum("cij,aij->ca", rel, kap)
            C = C * jnp.exp(-cfg.lam * dt) + dair / cfg.V_mouth
            return (phi, Am, C), None

        @jax.checkpoint
        def chunk(state, k):
            ts = (k * n_in + jnp.arange(n_in)) * dt
            state, _ = jax.lax.scan(step, state, ts)
            return state, state[2]

        st0 = (grid["phi0"], A0, jnp.zeros((A0.shape[0], 2)))
        _, Cs = jax.lax.scan(chunk, st0, jnp.arange(cfg.n_out))
        return Cs                                                           # (n_out, ch, 2)

    return transport, grid


def design_curve(transport, grid, cfg, params, beta=8.0):
    """Mouth-air curves (n_out, 2) of a finished design (graded or hard) under the diffusion model."""
    a = jax.nn.softmax(beta * params["aroma_logits"], axis=0)[1:]
    w0 = grid["phi0"] * grid["Vw"]
    load = a * w0
    A0 = jnp.asarray(cfg.amounts)[:, None, None] * load / (load.sum((1, 2), keepdims=True) + 1e-12)
    Cs = transport(params["mat_logits"], A0, beta)
    return jnp.stack([Cs[:, 0, 0], Cs[:, 1, 1]], 1)


def make_vec_eval_bld(prob, K, t_min=0.5, D=D_MAT):
    """cmaes_bl with the diffusion-aware response (same x encoding as bilevel.make_vec_eval_bl)."""
    cfg0 = dataclasses.replace(prob.cfg, filter_radius=0.0)
    transport, grid = make_transport(cfg0, D)
    amounts = jnp.asarray(prob.cfg.amounts)
    w0 = grid["phi0"] * grid["Vw"]

    def design(x):
        t = (x[:K - 1] - 0.5) * 6.0
        m = jax.nn.one_hot(jnp.argmax(x[K - 1:].reshape(K, 3), 1), 3)
        th = dict(t=t, m=m)
        reg = BL.shells_regions(th, grid, prob.cfg.R_cap, prob.cfg.dx, t_min)
        reg = jax.nn.one_hot(jnp.argmax(reg, 0), K, axis=0)
        ml = jnp.einsum("knz,kc->cnz", reg, jnp.log(jnp.clip(m, 1e-6, 1.0))) / 8.0
        return th, reg, ml

    def f(x):
        th, reg, ml = design(x)
        A0 = reg * w0 / ((reg * w0).sum((1, 2), keepdims=True) + 1e-12)   # unit mass per coat
        G = jnp.transpose(transport(ml, A0), (1, 0, 2))                    # (K, T, 2)
        m, l = BL.place_aroma(G, prob.Ct, prob.dt, amounts, iters=300)
        return l, m

    fb = jax.jit(jax.vmap(f))

    def params_of(x):
        th, reg, ml = design(jnp.asarray(x))
        _, m = jax.jit(f)(jnp.asarray(x))
        return dict(mat_logits=ml, aroma_logits=BL.aroma_logits_from_masses(m, reg, grid)), th, m

    return fb, params_of


if __name__ == "__main__":
    import common as Cm, optimize as O
    pr = Cm.Problem("sequential")
    cfg0 = dataclasses.replace(pr.cfg, filter_radius=0.0)
    for name in ("cmaes_bl", "cmaes"):
        p = {k: jnp.asarray(v) for k, v in np.load(f"runs/v2/bench/{name}_K6_sequential_s0.npz").items()}
        if name == "cmaes":
            p = DS.hard(p)
        C_main = np.asarray(pr.sim_j(p)["C"])
        tr0, g0 = make_transport(cfg0, D=(0.0, 0.0, 0.0))
        C0 = np.asarray(jax.jit(lambda p: design_curve(tr0, g0, cfg0, p))(p))
        tr, g = make_transport(cfg0)
        Cd = np.asarray(jax.jit(lambda p: design_curve(tr, g, cfg0, p))(p))
        print(name, "D=0 vs aroma_sim max rel err", float(np.abs(C0 - C_main).max() / C_main.max()),
              "| loss main", round(float(O.curve_loss(jnp.asarray(C_main), pr.Ct, pr.dt)), 4),
              "D=0", round(float(O.curve_loss(jnp.asarray(C0), pr.Ct, pr.dt)), 4),
              "with diffusion", round(float(O.curve_loss(jnp.asarray(Cd), pr.Ct, pr.dt)), 4))
