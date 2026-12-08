"""3D voxel simulator of a dissolving multi-material aroma capsule (E24: from 2D to 3D).

Same physics as `aroma_sim.py` (axisymmetric r-z level set), solved in full 3D as an
arrival-time problem, so it can represent what the axisymmetric code cannot: off-axis
inclusions and printed voxel mosaics, a bite that fractures the capsule along a plane,
and one-sided contact.

Physics (identical to aroma_sim + literature_config)
    * Every voxel holds one material m (isomalt, gelatin, cocoa butter) with sucking speed v_m;
      after the first bite the speed is v_m * g_m(t), g_m(t) = 1 + (chew_m - 1) sigmoid((t - t_bite)/w).
    * The solid recedes along its normal: the first-arrival time T(x) of the front solves
      v_m g_m(T) |grad T| = 1, T = 0 on the exposed surface (and T = t_bite on a fracture plane).
    * Aroma leaves with the solid; a fraction kappa[m, i] reaches mouth air; mouth air is one
      well-mixed volume with first-order clearance lam (same discrete filter as aroma_sim).

Numerics
    * Per-material time warp W_m(t) = int_0^t g_m (closed form, softplus). In a voxel of material m
      the front obeys |grad W_m(T)| = 1/v_m, a STATIC eikonal equation, so the smooth bite is
      handled exactly (no time stepping). Neighbour times are mapped into the voxel's own clock,
      the 3D Godunov upwind quadratic is solved, and the result is mapped back with W_m^{-1}
      (Newton, 6 iterations).
    * Jacobi iterations of the Godunov update (fully parallel on the GPU) until the update changes
      nothing (max |dT| < tol). The Godunov update is exact for plane fronts in any direction,
      so there is no 'metrication' error of graph (Dijkstra) stencils; the error is O(h).
    * Release: a voxel's solid is eroded linearly in its own warped clock between
      U - h/(2v) and U + h/(2v) (U = W_m(T) at the voxel centre); the outer boundary is
      anti-aliased exactly like aroma_sim (volume fraction phi0, ramp starts at U = 0).
    * Optional mirror symmetry about x = 0, y = 0, z = 0 (octant / quarter / half domains) for
      designs that have it: exact, and 8x / 4x / 2x cheaper.

Units: mm, s. Arrays are indexed [x, y, z].
"""
import dataclasses
import math
import time
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

MATS = ("isomalt", "gelatin", "cocoa_butter")
BIG = 1e5


@dataclass(frozen=True)
class Config3D:
    R_cap: float = 6.0
    dx: float = 0.1
    T: float = 60.0
    dt: float = 0.05                         # release / clearance time step (aroma_sim's dt)
    n_out: int = 60
    speeds: tuple = (0.005, 0.080, 0.015)    # literature_config
    chew: tuple = (10.0, 1.25, 2.5)
    kappa: tuple = ((1.0, 1.0), (1.0, 1.0), (0.2, 0.67))
    t_bite: float = 3.0
    chew_width: float = 0.25
    lam: float = 0.2
    V_mouth: float = 1.0
    amounts: tuple = (1.0, 1.0)
    sym: tuple = (True, True, True)          # mirror about x=0, y=0, z=0
    margin: int = 2
    tol: float = 1e-5
    max_iter: int = 0                        # 0 = automatic (6 x cells across)

    @staticmethod
    def from_2d(cfg, **kw):
        base = dict(R_cap=cfg.R_cap, T=cfg.T, dt=cfg.dt, n_out=cfg.n_out, speeds=tuple(cfg.speeds),
                    chew=tuple(cfg.chew) if cfg.chew is not None else (cfg.chew_boost,) * len(cfg.speeds),
                    kappa=tuple(map(tuple, cfg.kappa)) if cfg.kappa is not None else ((1.0, 1.0),) * len(cfg.speeds),
                    t_bite=cfg.t_bite, chew_width=cfg.chew_width, lam=cfg.lam, V_mouth=cfg.V_mouth,
                    amounts=tuple(cfg.amounts))
        base.update(kw)
        return Config3D(**base)


# ------------------------------------------------------------------ grid
def build_grid(cfg: Config3D):
    h = cfg.dx
    n_half = int(math.ceil(cfg.R_cap / h)) + cfg.margin
    axes = []
    for s in cfg.sym:
        n = n_half if s else 2 * n_half
        c = (np.arange(n) + 0.5) * h if s else (np.arange(n) + 0.5 - n / 2) * h
        axes.append(c.astype(np.float32))
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    rho = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    depth = cfg.R_cap - rho
    phi0 = np.clip(depth / h + 0.5, 0.0, 1.0).astype(np.float32)
    return dict(X=X, Y=Y, Z=Z, rho=rho, depth=depth.astype(np.float32), phi0=phi0, axes=axes,
                shape=X.shape, h=h)


# ------------------------------------------------------------------ time warp
def warp(t, c, cfg):
    """W(t) = int_0^t [1 + (c - 1) sigmoid((s - tb)/w)] ds."""
    w, tb = cfg.chew_width, cfg.t_bite
    return t + (c - 1.0) * w * (jax.nn.softplus((t - tb) / w) - jax.nn.softplus(-tb / w))


def warp_inv(u, c, cfg, n_newton=6):
    w, tb = cfg.chew_width, cfg.t_bite
    t = jnp.where(u <= tb, u, tb + (u - tb) / c)            # sharp-bite guess
    for _ in range(n_newton):
        f = warp(t, c, cfg) - u
        fp = 1.0 + (c - 1.0) * jax.nn.sigmoid((t - tb) / w)
        t = t - f / fp
    return t


# ------------------------------------------------------------------ arrival time
def _shift(T, axis, step, sym):
    """b[i] = T[i + step] along axis; mirror at the low face if sym, BIG outside otherwise."""
    n = T.shape[axis]
    if step == -1:
        if sym:
            lo = jax.lax.slice_in_dim(T, 0, 1, axis=axis)
        else:
            lo = jnp.full_like(jax.lax.slice_in_dim(T, 0, 1, axis=axis), BIG)
        return jnp.concatenate([lo, jax.lax.slice_in_dim(T, 0, n - 1, axis=axis)], axis=axis)
    hi = jnp.full_like(jax.lax.slice_in_dim(T, 0, 1, axis=axis), BIG)
    return jnp.concatenate([jax.lax.slice_in_dim(T, 1, n, axis=axis), hi], axis=axis)


def godunov_update(T, slow, cvox, solid, h, cfg):
    """One Jacobi sweep of the 3D Godunov upwind eikonal update in each voxel's warped clock."""
    big = BIG * 0.5
    nb = []
    for ax in range(3):
        a = jnp.minimum(_shift(T, ax, -1, cfg.sym[ax]), _shift(T, ax, 1, cfg.sym[ax]))
        nb.append(jnp.where(a < big, warp(a, cvox, cfg), BIG))
    a = jnp.minimum(jnp.minimum(nb[0], nb[1]), nb[2])
    c = jnp.maximum(jnp.maximum(nb[0], nb[1]), nb[2])
    b = nb[0] + nb[1] + nb[2] - a - c
    f = slow * h
    u1 = a + f
    u2 = 0.5 * (a + b + jnp.sqrt(jnp.maximum(2 * f * f - (a - b) ** 2, 0.0)))
    s3 = a + b + c
    u3 = (s3 + jnp.sqrt(jnp.maximum(s3 * s3 - 3.0 * (a * a + b * b + c * c - f * f), 0.0))) / 3.0
    u = jnp.where(u1 <= b, u1, jnp.where(u2 <= c, u2, u3))
    Tn = jnp.where(a < big, warp_inv(u, cvox, cfg), BIG)
    return jnp.where(solid, jnp.minimum(T, Tn), BIG)


def arrival_time(T0, slow, cvox, solid, cfg, h):
    max_iter = cfg.max_iter or 6 * max(T0.shape)

    def cond(st):
        T, it, ch = st
        return (ch > cfg.tol) & (it < max_iter)

    def body(st):
        T, it, _ = st
        Tn = T
        for _ in range(4):
            Tn = godunov_update(Tn, slow, cvox, solid, h, cfg)
        ch = jnp.max(jnp.where(Tn < BIG * 0.5, T - Tn, 0.0))
        return Tn, it + 4, ch

    T, it, ch = jax.lax.while_loop(cond, body, (T0, jnp.int32(0), jnp.float32(1e9)))
    return T, it


# ------------------------------------------------------------------ simulator
def make_simulator(cfg: Config3D, grid=None):
    """Return simulate(mat, load, sources=()) -> dict(t, C, M, T, iters).

    mat:  (nx, ny, nz) int material index (ignored where phi0 = 0)
    load: (2, nx, ny, nz) relative aroma loading per unit solid volume (normalised to cfg.amounts)
    exposed: optional (nx, ny, nz) bool; outer-surface voxels that are NOT exposed (e.g. held against
             the palate) get no initial front there.
    planes:  tuple of (axis, coord, t_open): a fracture plane (axis-aligned, snapped to a voxel face)
             that becomes a free surface at t_open.
    """
    grid = grid or build_grid(cfg)
    h = cfg.dx
    phi0 = jnp.asarray(grid["phi0"])
    depth = jnp.asarray(grid["depth"])
    solid = phi0 > 0
    v = jnp.asarray(cfg.speeds, jnp.float32)
    chew = jnp.asarray(cfg.chew, jnp.float32)
    kap = jnp.asarray(cfg.kappa, jnp.float32)              # (M, 2)
    n_in = int(round(cfg.T / cfg.dt / cfg.n_out))
    dt = cfg.T / (cfg.n_out * n_in)
    K = cfg.n_out * n_in
    tk = jnp.arange(K + 1, dtype=jnp.float32) * dt
    Wtab = jnp.stack([warp(tk, chew[m], cfg) for m in range(len(cfg.speeds))])   # (M, K+1)
    axes = [jnp.asarray(a) for a in grid["axes"]]

    @partial(jax.jit, static_argnums=3)
    def solve(mat, load, exposed, plane_info):
        slow = 1.0 / v[mat]
        cvox = chew[mat]
        # outer surface band: exact depth-based arrival in the voxel's clock (can be < 0 for partial voxels)
        band = solid & (depth < h) & exposed
        U0 = jnp.where(band, depth * slow, BIG)
        # fracture planes: voxels whose centre lies h/2 from the plane start at the opening time
        for (ax, coord, t_open) in plane_info:
            dist = jnp.abs(axes[ax] - coord)
            near = dist < 0.5 * h + 1e-4 * h
            shp = [1, 1, 1]; shp[ax] = -1
            near = jnp.reshape(near, shp) & solid
            Uo = warp(jnp.float32(t_open), cvox, cfg) + 0.5 * h * slow
            U0 = jnp.where(near, jnp.minimum(U0, Uo), U0)
        T0 = jnp.where(U0 < BIG * 0.5, warp_inv(U0, cvox, cfg), BIG)
        T0 = jnp.where(solid, T0, BIG)
        T, iters = arrival_time(T0, slow, cvox, solid, cfg, h)
        # release ramps in the voxel's warped clock
        U = jnp.where(T < BIG * 0.5, warp(T, cvox, cfg), BIG)
        lo = jnp.maximum(U - 0.5 * h * slow, 0.0)
        hi = U + 0.5 * h * slow
        wv = phi0                                             # solid volume (cell volume h^3 cancels)
        mass = load * wv[None]
        mass = mass / (mass.sum((1, 2, 3), keepdims=True) + 1e-20) * jnp.asarray(cfg.amounts)[:, None, None, None]
        mk = mass * kap[mat].transpose(3, 0, 1, 2)            # (2, ...) aroma reaching air
        inv = 1.0 / jnp.maximum(hi - lo, 1e-9)

        def cum(k):
            Wk = Wtab[:, k][mat]
            F = jnp.clip((Wk - lo) * inv, 0.0, 1.0)
            return jnp.stack([(mass * F).sum((1, 2, 3)), (mk * F).sum((1, 2, 3))])   # (2 [raw, air], 2)

        Mk = jax.lax.map(cum, jnp.arange(K + 1))              # (K+1, 2, 2)
        dMair = jnp.diff(Mk[:, 1], axis=0)                    # (K, 2)
        a = jnp.exp(-cfg.lam * dt)

        def filt(c, d):
            c = c * a + d / cfg.V_mouth
            return c, c
        _, Cs = jax.lax.scan(filt, jnp.zeros(2), dMair)
        C = Cs[n_in - 1::n_in]
        M = Mk[n_in::n_in, 0]
        return dict(T=T, C=C, M=M, Mfine=Mk[:, 0], iters=iters)

    def simulate(mat, load, exposed=None, planes=()):
        ex = jnp.ones(grid["shape"], bool) if exposed is None else jnp.asarray(exposed)
        out = solve(jnp.asarray(mat, jnp.int32), jnp.asarray(load, jnp.float32), ex,
                    tuple((int(a), float(c), float(t)) for a, c, t in planes))
        out["t"] = np.arange(1, cfg.n_out + 1) * cfg.T / cfg.n_out
        out["tfine"] = np.asarray(tk)
        return out

    return simulate, grid


# ------------------------------------------------------------------ designs
def shells_fields(design, grid, R=6.0):
    """Concentric design rows (outside -> core: depth_mm, material, lime_mass/lavender_mass or aroma)
    -> integer material field and aroma loading (per unit solid volume) on the 3D grid."""
    d = np.maximum(grid["depth"], 0.0)
    phi0 = grid["phi0"]
    mat = np.full(d.shape, MATS.index(design[0]["material"]), np.int32)
    load = np.zeros((2,) + d.shape, np.float32)
    for row in design:
        a, b = row["depth_mm"]
        sel = (d >= a) & ((d < b) if b < R - 1e-9 else (d <= R + 1.0))
        mat[sel] = MATS.index(row["material"])
        if "lime_mass" in row:
            V = (phi0 * sel).sum() + 1e-20
            load[0][sel] = row["lime_mass"] / V
            load[1][sel] = row["lavender_mass"] / V
        else:
            k = ("none", "lime", "lavender").index(row["aroma"])
            if k > 0:
                load[k - 1][sel] = 1.0
    # normalise per aroma by the TOTAL: masses given per shell already sum to the amount;
    # simulate() renormalises each aroma to cfg.amounts (identical to aroma_sim)
    return mat, load


def params2d_from_design(design, cfg2d, grid2d, R=6.0):
    """Same design on aroma_sim's r-z grid (hard shells by cell-centre depth, exact masses)."""
    import bilevel as BL
    d = np.maximum(np.asarray(R - grid2d["rho"]), 0.0)
    K = len(design)
    reg = np.zeros((K,) + d.shape, np.float32)
    ml = np.zeros((3,) + d.shape, np.float32)
    masses = np.zeros((K, 2), np.float32)
    for k, row in enumerate(design):
        a, b = row["depth_mm"]
        sel = (d >= a) & ((d < b) if b < R - 1e-9 else (d <= R + 1.0))
        reg[k][sel] = 1.0
        ml[MATS.index(row["material"])][sel] = 10.0
        masses[k] = (row["lime_mass"], row["lavender_mass"])
    al = BL.aroma_logits_from_masses(jnp.asarray(masses), jnp.asarray(reg), grid2d)
    return dict(mat_logits=jnp.asarray(ml), aroma_logits=al)


def timed(f, *a, **k):
    t0 = time.time()
    out = f(*a, **k)
    jax.block_until_ready(out["C"])
    return out, time.time() - t0
