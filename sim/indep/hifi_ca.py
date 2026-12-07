"""Independent check simulator (not used by any optimiser).

Different numerics and extra physics compared with the eikonal design model:
  * explicit time stepping (dt = 0.02 s) of a cellular-automaton erosion: a cell's solid
    fraction phi decreases at v/h while any face neighbour is (partly) dissolved
    (Goepferich-style voxel erosion, as used to check pharma release designs); a cell starts
    eroding once a face (rate v/h) or diagonal (rate v/(sqrt2 h)) neighbour is fully dissolved;
  * aroma DIFFUSES inside hydrated material (gelatin, D = 5e-10 m^2/s) and leaks into
    dissolved neighbours before the front arrives; glassy isomalt and solid fat ~0;
  * optional per-cell random rate heterogeneity (lognormal), Monte-Carlo over seeds.
Bite: speeds switch to the chewing values at t_bite, as in the design model.
"""
import jax, jax.numpy as jnp
import numpy as np
from . import eikonal as sim

D_MAT = (1e-7, 5e-4, 1e-6)     # mm^2/s for isomalt, gelatin, cocoa butter


def simulate_hifi(pm, pa, grid, dt=0.02, rate_cv=0.0, seed=0, t_end=None):
    p = grid.p
    h = p.h
    t_end = p.t_end if t_end is None else t_end
    ins = jnp.asarray(grid.inside)
    pm = jnp.asarray(pm) * ins[..., None]
    v0 = pm @ jnp.asarray(p.v_static)
    v1 = pm @ (jnp.asarray(p.v_static) * jnp.asarray(p.chew))
    if rate_cv > 0:
        z = jax.random.normal(jax.random.PRNGKey(seed), v0.shape)
        f = jnp.exp(rate_cv * z - 0.5 * rate_cv ** 2)
        v0, v1 = v0 * f, v1 * f
    Dc = pm @ jnp.asarray(D_MAT)
    kap = jnp.einsum("ijm,ma->ija", pm, jnp.asarray(p.kappa))
    r = jnp.asarray(grid.r)
    vol = jnp.asarray(grid.vol)
    # face areas (axisymmetric): r-faces at r +- h/2, z-faces = 2 pi r h
    a_rp = 2 * np.pi * (r + h / 2) * h
    a_rm = 2 * np.pi * jnp.clip(r - h / 2, 0) * h
    a_z = 2 * np.pi * r * h
    # aroma mass per cell, normalised
    load = pa[..., 1:] * vol[..., None] * ins[..., None]
    A0 = load / load.sum((0, 1), keepdims=True)
    phi0 = ins.astype(jnp.float32)

    def nb(x, di, dj, fill):
        return sim._shift(x, di, dj, fill)

    nsteps = int(round(t_end / dt))
    every = int(round(p.dt_out / dt))

    def step(state, k):
        phi, A, rel, relair = state
        t = k * dt
        v = jnp.where(t < p.t_bite, v0, v1)
        # a cell erodes once a neighbour is FULLY dissolved (otherwise the front runs ahead);
        # diagonal exposure at 1/sqrt(2) rate so diagonal fronts also move at v (less anisotropy)
        done = (phi <= 1e-6).astype(phi.dtype)
        # mirror at the axis: the neighbour across r = 0 is the cell itself (shift fill 0 = solid)
        face = jnp.maximum(jnp.maximum(nb(done, 1, 0, 1.0), nb(done, -1, 0, 1.0)),
                           jnp.maximum(nb(done, 0, 1, 1.0), nb(done, 0, -1, 0.0)))
        diag = jnp.maximum(jnp.maximum(nb(done, 1, 1, 1.0), nb(done, -1, 1, 1.0)),
                           jnp.maximum(nb(done, 1, -1, 0.0), nb(done, -1, -1, 0.0)))
        expo = jnp.maximum(face, diag / np.sqrt(2.0))
        # mirror at the axis: neighbour j=-1 is cell j=0 itself (same phi) -> handled by _shift
        dphi = jnp.where(ins, jnp.minimum(phi, dt * v / h * expo), 0.0)
        # aroma released by erosion: proportional to solid fraction removed
        frac = jnp.where(phi > 1e-9, dphi / jnp.maximum(phi, 1e-9), 0.0)
        e_rel = A * frac[..., None]
        A = A - e_rel
        phi = phi - dphi
        # diffusion inside the solid; dissolved neighbours are a perfect sink
        c = A / (vol[..., None] * jnp.maximum(phi, 1e-6)[..., None] + 1e-12)
        solid = (phi > 1e-6) & ins
        def flux(di, dj, area):
            cn = nb(c, di, dj, 0.0) if False else jnp.stack([nb(c[..., k], di, dj, 0.0) for k in range(2)], -1)
            Dn = nb(Dc, di, dj, 0.0)
            sn = nb(solid.astype(jnp.float32), di, dj, 0.0)
            # solid-solid: harmonic D; solid-sink: own D over half a cell
            Dh = jnp.where(sn > 0, 2 * Dc * Dn / (Dc + Dn + 1e-12), 2 * Dc)
            cn = jnp.where(sn[..., None] > 0, cn, 0.0)
            return (Dh * area / h)[..., None] * (cn - c)
        dA = flux(1, 0, a_z) + flux(-1, 0, a_z) + flux(0, 1, a_rp) + flux(0, -1, a_rm)
        dA = jnp.where(solid[..., None], dA * dt, 0.0)
        # mass leaving to sinks = - sum of dA (internal fluxes cancel)
        leak = -dA.sum((0, 1))
        leak_air = -(dA * kap).sum((0, 1))
        A = jnp.clip(A + dA, 0.0)
        rel = rel + e_rel.sum((0, 1)) + leak
        relair = relair + (e_rel * kap).sum((0, 1)) + leak_air
        return (phi, A, rel, relair), (rel, relair)

    init = (phi0, A0, jnp.zeros(2), jnp.zeros(2))
    _, (R, Rair) = jax.lax.scan(step, init, jnp.arange(nsteps))
    R = jnp.concatenate([jnp.zeros((1, 2)), R[every - 1::every]]).T
    Rair = jnp.concatenate([jnp.zeros((1, 2)), Rair[every - 1::every]]).T
    q = jnp.diff(Rair, axis=1, prepend=0.0) / p.dt_out
    return dict(R=R, I=sim.washout(q, p))
