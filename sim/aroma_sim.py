"""Differentiable 2D (axisymmetric r-z) simulator of a dissolving, layered aroma capsule.

Units: mm, s. Aroma amounts are in arbitrary mass units (default 1.0 per aroma).

State per cell
    phi  solid volume fraction (1 = solid, 0 = saliva)
    q_i  aroma-i concentration inside the solid (mass / solid volume)
Mouth
    M_i  cumulative aroma released,  C_i  aroma in mouth air (well mixed, first-order clearance)

Physics (v1)
    * Erosion:  d(phi)/dt = -v(x) * chew(t) * |grad phi|_upwind   (Godunov scheme, volume-fraction form)
      so a flat front recedes at speed v and curved fronts keep the correct area.
    * Aroma in dissolving solid is released into the mouth at the rate the solid disappears.
    * Optional slow surface leak (1/s) from exposed solid (diffusion through intact layers is slow:
      L^2/D ~ 250-2500 s for 0.5 mm, so default is off).
    * Optional bite: a smooth step in dissolution speed at t_bite. OFF by default (chew_boost = 1); no source for its size.

Design variables (the things you optimize), both as per-voxel logits:
    mat_logits    (M, nr, nz)  which material (isomalt, gelatin, cocoa butter, ...)
    aroma_logits  (3, nr, nz)  which aroma is loaded: [none, lime, lavender]
The capsule outline (sphere of radius R_cap) is fixed. Total loaded mass of each aroma is fixed by
normalisation, so every design carries equal aroma amounts.

All speeds / leak rates below are PLACEHOLDERS, not measurements. Replace with fitted values.
"""
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.scipy.signal import convolve2d

N_AROMA = 2  # lime (0), lavender (1)


@dataclass(frozen=True)
class Config:
    R_cap: float = 6.0                       # capsule radius, mm (<= 12 mm diameter)
    dx: float = 0.1                          # cell size, mm
    T: float = 60.0                          # simulated time, s
    dt: float = 0.02                         # time step, s  (CFL: sqrt(2)*vmax*boost*dt/dx < 1)
    n_out: int = 120                         # number of recorded outputs (T/n_out apart)
    speeds: tuple = (0.15, 0.08, 0.02)       # recession speed, mm/s: isomalt, gelatin, cocoa butter (PLACEHOLDER)
    leak: tuple = (0.0, 0.0, 0.0)            # surface leak rate, 1/s per material (PLACEHOLDER)
    amounts: tuple = (1.0, 1.0)              # total aroma mass: lime, lavender
    chew_boost: float = 1.0                  # dissolution speed-up once chewing starts (1.0 = no bite model; was a 3.0 placeholder)
    t_bite: float = 3.0                      # s
    chew_width: float = 0.5                  # s, smoothness of the step
    lam: float = 0.2                         # mouth-air clearance, 1/s
    V_mouth: float = 1.0                     # normalisation volume for C
    beta: float = 8.0                        # softmax sharpness of the design logits
    filter_radius: float = 0.0               # mm, density filter on logits (0 = off)
    # --- v2 additions (defaults keep the v1 behaviour) ---
    chew: tuple = None                       # per-material speed factor after the bite (overrides chew_boost)
    kappa: tuple = None                      # per-material (lime, lavender) fraction of released aroma reaching mouth air

    @property
    def n_mat(self):
        return len(self.speeds)


def build_grid(cfg: Config):
    nh = int(round(cfg.R_cap / cfg.dx)) + 3          # 3-cell liquid margin
    nr, nz = nh, 2 * nh
    r = (jnp.arange(nr) + 0.5) * cfg.dx
    z = (jnp.arange(nz) + 0.5 - nz / 2) * cfg.dx
    R, Z = jnp.meshgrid(r, z, indexing="ij")
    rho = jnp.sqrt(R**2 + Z**2)
    phi0 = jnp.clip((cfg.R_cap - rho) / cfg.dx + 0.5, 0.0, 1.0)   # anti-aliased sphere
    Vw = 2.0 * jnp.pi * R * cfg.dx * cfg.dx                         # cell volume (full revolution), mm^3
    return dict(nr=nr, nz=nz, R=R, Z=Z, rho=rho, phi0=phi0, Vw=Vw)


def layered_params(cfg: Config, radii, materials, aromas, grid=None):
    """Concentric layers from the core outward.
    radii[i]: outer radius of layer i (mm); materials[i]: index into cfg.speeds;
    aromas[i]: -1 none, 0 lime, 1 lavender."""
    grid = grid or build_grid(cfg)
    rho = grid["rho"]
    mat = jnp.zeros((cfg.n_mat,) + rho.shape)
    aro = jnp.zeros((3,) + rho.shape)
    inner = 0.0
    last = len(radii) - 1
    for i, (ro, m, a) in enumerate(zip(radii, materials, aromas)):
        sel = (rho >= inner) & ((rho < ro) | (i == last))
        mat = mat.at[m].add(jnp.where(sel, 1.0, 0.0))
        aro = aro.at[a + 1].add(jnp.where(sel, 1.0, 0.0))
        inner = ro
    return dict(mat_logits=mat, aroma_logits=aro)


def _filter(x, cfg):
    rc = cfg.filter_radius / cfg.dx
    if rc <= 0:
        return x
    n = int(math.ceil(rc))
    k1 = jnp.maximum(0.0, 1.0 - jnp.abs(jnp.arange(-n, n + 1)) / rc)
    k = jnp.outer(k1, k1)
    k = k / k.sum()
    return jax.vmap(lambda c: convolve2d(c, k, mode="same"))(x)


def design_fields(params, cfg: Config, grid, beta=None):
    """Per-voxel speed v, leak rate, and aroma loading q_i (equal total mass per design)."""
    beta = cfg.beta if beta is None else beta
    m = jax.nn.softmax(beta * _filter(params["mat_logits"], cfg), axis=0)
    a = jax.nn.softmax(beta * _filter(params["aroma_logits"], cfg), axis=0)
    v = jnp.tensordot(jnp.asarray(cfg.speeds), m, axes=1)
    lk = jnp.tensordot(jnp.asarray(cfg.leak), m, axes=1)
    chew = jnp.tensordot(jnp.asarray(cfg.chew), m, axes=1) if cfg.chew is not None else None
    kap = (jnp.tensordot(jnp.asarray(cfg.kappa).T, m, axes=1) if cfg.kappa is not None else None)  # (2, nr, nz)
    p = a[1:]                                                    # (2, nr, nz)
    mass = (p * (grid["phi0"] * grid["Vw"])).sum((1, 2)) + 1e-12
    q = jnp.asarray(cfg.amounts)[:, None, None] * p / mass[:, None, None]
    return v, lk, q, chew, kap


def erosion_gradient(phi, dx):
    """Upwind (Godunov) |grad phi| for phi_t = -v|grad phi|. Axis r=0 is a mirror, outside is liquid."""
    p = jnp.pad(phi, ((1, 0), (0, 0)), mode="symmetric")
    p = jnp.pad(p, ((0, 1), (1, 1)))
    c = p[1:-1, 1:-1]
    gr = jnp.maximum(jnp.maximum(c - p[:-2, 1:-1], c - p[2:, 1:-1]), 0.0) / dx
    gz = jnp.maximum(jnp.maximum(c - p[1:-1, :-2], c - p[1:-1, 2:]), 0.0) / dx
    eps = 1e-12
    return jnp.sqrt(gr**2 + gz**2 + eps) - jnp.sqrt(eps)


def make_simulator(cfg: Config):
    grid = build_grid(cfg)
    n_in = int(round(cfg.T / cfg.dt / cfg.n_out))
    dt = cfg.T / (cfg.n_out * n_in)
    Vw, dx = grid["Vw"], cfg.dx

    def simulate(params, beta=None):
        v, lk, q0, chew_m, kap = design_fields(params, cfg, grid, beta)
        kap = jnp.ones((N_AROMA,) + v.shape) if kap is None else kap

        def step(state, t):
            phi, q, M, C = state
            s_b = jax.nn.sigmoid((t - cfg.t_bite) / cfg.chew_width)
            if chew_m is None:
                chew = 1.0 + (cfg.chew_boost - 1.0) * s_b
            else:
                chew = 1.0 + (chew_m - 1.0) * s_b
            g = erosion_gradient(phi, dx)
            dphi = jnp.minimum(dt * chew * v * g, phi)                  # volume fraction dissolved
            s = jnp.minimum(1.0, dx * g)                                # exposure indicator
            kl = jnp.clip(dt * chew * lk * s, 0.0, 1.0)
            rel_leak = q * phi * kl * Vw
            q2 = q * (1.0 - kl)
            rel_diss = q2 * dphi * Vw
            dM = (rel_leak + rel_diss).sum((1, 2))
            dMair = ((rel_leak + rel_diss) * kap).sum((1, 2))
            C2 = C * jnp.exp(-cfg.lam * dt) + dMair / cfg.V_mouth
            return (phi - dphi, q2, M + dM, C2), None

        @jax.checkpoint
        def chunk(state, k):
            ts = (k * n_in + jnp.arange(n_in)) * dt
            state, _ = jax.lax.scan(step, state, ts)
            return state, (state[2], state[3], state[0])

        state0 = (grid["phi0"], q0, jnp.zeros(N_AROMA), jnp.zeros(N_AROMA))
        (phi, q, M, C), (Ms, Cs, phis) = jax.lax.scan(chunk, state0, jnp.arange(cfg.n_out))
        return dict(
            t=dt * n_in * (jnp.arange(cfg.n_out) + 1),
            M=Ms, C=Cs, phi=phis,
            remaining=(q * phi * Vw).sum((1, 2)),
            total=jnp.asarray(cfg.amounts),
        )

    return simulate, grid


# ---------------------------------------------------------------- metrics and losses
def soft_onset(t, C, frac=0.1, sharp=0.02):
    """Differentiable time at which C first reaches frac*peak. Integral of a soft step, so no hard argmax."""
    Cm = jax.lax.cummax(C, axis=0)
    pk = jnp.max(C) + 1e-12
    dt = t[1] - t[0]
    return dt * jnp.sum(jax.nn.sigmoid((frac * pk - Cm) / (sharp * pk)))


def onset_times(sim, frac=0.1, sharp=0.02):
    return jnp.stack([soft_onset(sim["t"], sim["C"][:, i], frac, sharp) for i in range(N_AROMA)])


def overlap(sim):
    """Overlap of the two normalised release curves, 0 (separate) .. 1 (identical)."""
    a = sim["C"] / (sim["C"].max(0) + 1e-12)
    return jnp.minimum(a[:, 0], a[:, 1]).sum() / jnp.maximum(a.sum(0).min(), 1e-12)


def pulse(t, t0, width, amp=1.0):
    """Target release-rate pulse: a Gaussian bump at t0."""
    return amp * jnp.exp(-0.5 * ((t - t0) / width) ** 2)


# ---------------------------------------------------------------- v2: literature parameters
def literature_config(**kw):
    """Literature-grounded values replacing the placeholders (see PARAMS.md for sources and ranges).

    speeds: recession while sucking (mm/s): isomalt 0.005, gelatin 0.080, cocoa butter 0.015
    chew:   factor after the first bite at t_bite = 3 s: isomalt x10 (shatters, least certain),
            gelatin x1.25 (digimouth), cocoa butter x2.5
    kappa:  fraction of released aroma reaching mouth air (lime, lavender); fat retains limonene ~5x,
            linalool ~1.5x (log Kow 4.57 / 2.97)
    lam:    mouth-air clearance 0.2 /s (time constant 5 s)
    """
    base = dict(speeds=(0.005, 0.080, 0.015), chew=(10.0, 1.25, 2.5),
                kappa=((1.0, 1.0), (1.0, 1.0), (0.2, 0.67)), t_bite=3.0, chew_width=0.25, lam=0.2)
    base.update(kw)
    return Config(**base)
