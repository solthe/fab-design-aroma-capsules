"""Differentiable arrival-time simulator for a dissolving, axisymmetric edible capsule.

Physics (design model)
----------------------
The solid recedes along its normal at the local material speed v(x, t)
(level-set erosion  d(phi)/dt = -v |grad phi|).  Its exact (viscosity) solution is the
first-arrival time T(x) of the dissolution front, which solves the eikonal equation
v |grad T| = 1 with T = 0 on the outer surface.  We compute T with a Bellman-Ford
label-correcting sweep on a 16-neighbour r-z stencil (mirror at the axis), so there is
no time loop at all: one forward run is ~150 vectorised min-plus sweeps.

Chewing: the first bite at t_bite multiplies every material's speed by its own chewing
factor (brittle isomalt shatters, gelatin is elastic, cocoa butter smears and melts).
The time-dependent edge cost is exact for a piecewise-constant speed (FIFO holds).

Release: a cell's aroma leaves while the front crosses the cell (duration h/v), then
partitions into mouth air with a carrier-dependent factor kappa (fat retains lipophilic
aroma) and is washed out with time constant tau_wash (breathing).  Everything is JAX
and differentiable with respect to the per-cell material and aroma fields.
"""
from dataclasses import dataclass, field
import jax
import jax.numpy as jnp
import numpy as np

MATERIALS = ("isomalt", "gelatin", "cocoa_butter")
AROMAS = ("none", "lime", "lavender")


@dataclass(frozen=True)
class Params:
    R: float = 6.0            # capsule radius, mm
    nr: int = 60              # cells along r  (h = R / nr = 0.1 mm)
    t_end: float = 60.0       # s
    dt_out: float = 0.25      # output time step, s
    t_bite: float = 3.0       # first bite, s
    # recession speeds before / after the first bite, mm/s
    # literature-grounded defaults (see PARAMS.md): sucking speeds, mm/s
    v_static: tuple = (0.005, 0.080, 0.015)   # isomalt, gelatin, cocoa butter
    chew: tuple = (10.0, 1.25, 2.5)            # speed multiplier after the first bite
    # fraction of released aroma reaching mouth air, per material x (lime, lavender):
    # fat retains limonene ~5x, linalool ~1.5x (Frank 2011; log Kow 4.57 / 2.97)
    kappa: tuple = ((1.0, 1.0), (1.0, 1.0), (0.2, 0.67))
    tau_wash: float = 5.0     # s, mouth-air washout
    min_width: float = 0.2    # s, smallest release ramp

    @property
    def h(self):
        return self.R / self.nr

    @property
    def nz(self):
        return 2 * self.nr


class Grid:
    def __init__(self, p: Params):
        self.p = p
        h = p.h
        r = (np.arange(p.nr) + 0.5) * h
        z = -p.R + (np.arange(p.nz) + 0.5) * h
        Z, Rr = np.meshgrid(z, r, indexing="ij")          # (nz, nr)
        rho = np.sqrt(Rr ** 2 + Z ** 2)
        self.r, self.z, self.rho = Rr, Z, rho
        self.inside = rho <= p.R
        self.vol = np.where(self.inside, 2 * np.pi * Rr * h * h, 0.0)  # mm^3
        self.depth = np.clip(p.R - rho, 0.0, None)          # distance to surface
        self.surface = self.inside & (self.depth < 1.5 * h)
        self.t = np.arange(0.0, p.t_end + 1e-9, p.dt_out)
        # 16-neighbour stencil
        offs = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1),
                (1, 2), (1, -2), (-1, 2), (-1, -2), (2, 1), (2, -1), (-2, 1), (-2, -1)]
        self.offs = offs


BIG = 1e4


def _shift(a, di, dj, fill):
    """Return b with b[i, j] = a[i + di, j + dj]; mirror across r = 0, fill elsewhere."""
    nz, nr = a.shape
    # pad: z by 2 with fill, r: left mirror by 2, right fill by 2
    # mirror: cell j=-1 is the reflection of j=0, j=-2 of j=1
    left = jnp.stack([a[:, 1], a[:, 0]], axis=1)
    right = jnp.full((nz, 2), fill, a.dtype)
    ap = jnp.concatenate([left, a, right], axis=1)
    ap = jnp.pad(ap, ((2, 2), (0, 0)), constant_values=fill)
    return jax.lax.dynamic_slice(ap, (2 + di, 2 + dj), (nz, nr))


def edge_arrival(tau, d, s0, s1, tb):
    """Arrival after travelling distance d from departure tau, slowness s0 before tb, s1 after."""
    t_pre = tau + d * s0
    rem = jnp.clip(d - (tb - tau) / s0, 0.0, None)
    t_cross = tb + rem * s1
    return jnp.where(tau >= tb, tau + d * s1, jnp.where(t_pre <= tb, t_pre, t_cross))


def arrival_time(slow0, slow1, grid: Grid, n_iter=None):
    """First-arrival time T (s) of the dissolution front, per cell. slow* in s/mm."""
    p = grid.p
    h = p.h
    inside = jnp.asarray(grid.inside)
    tb = p.t_bite
    depth = jnp.asarray(grid.depth)
    T0 = edge_arrival(0.0, depth, slow0, slow1, tb)
    T = jnp.where(jnp.asarray(grid.surface), T0, BIG)
    T = jnp.where(inside, T, BIG)
    s0p = jnp.where(inside, slow0, 1.0)
    s1p = jnp.where(inside, slow1, 1.0)
    if n_iter is None:
        n_iter = 3 * p.nr

    # precompute per-edge averaged slowness (path-averaged over crossed cells)
    def edge_slow(s, di, dj):
        sn = _shift(s, di, dj, 1.0)
        if abs(di) + abs(dj) == 1:
            return 0.5 * (s + sn)
        if abs(di) == 1 and abs(dj) == 1:
            sa = _shift(s, di, 0, 1.0); sb = _shift(s, 0, dj, 1.0)
            return 0.25 * (s + sn + sa + sb)
        # knight move: also average the two cells the segment crosses
        ai, aj = (di // 2, dj) if abs(di) == 2 else (di, dj // 2)
        bi, bj = (di - ai, 0) if abs(di) == 2 else (0, dj - aj)
        sa = _shift(s, ai, aj, 1.0); sb = _shift(s, bi, bj, 1.0)
        return 0.25 * (s + sn + sa + sb)

    edges = []
    for (di, dj) in grid.offs:
        d = h * np.sqrt(di * di + dj * dj)
        edges.append((di, dj, d, edge_slow(s0p, di, dj), edge_slow(s1p, di, dj)))

    def sweep(T, _):
        best = T
        for (di, dj, d, e0, e1) in edges:
            Tn = _shift(T, di, dj, BIG)
            best = jnp.minimum(best, edge_arrival(Tn, d, e0, e1, tb))
        best = jnp.where(inside, best, BIG)
        return best, None

    T, _ = jax.lax.scan(sweep, T, None, length=n_iter)
    return T


def mix_props(p_mat, p: Params):
    """Per-cell slowness (s/mm) and air factor from material probabilities (nz, nr, 3)."""
    v0 = jnp.asarray(p.v_static)
    v1 = v0 * jnp.asarray(p.chew)
    slow0 = jnp.sum(p_mat / v0, -1)     # slowness mixes linearly (series crossing)
    slow1 = jnp.sum(p_mat / v1, -1)
    kap = jnp.einsum("ijm,ma->ija", p_mat, jnp.asarray(p.kappa))   # (nz, nr, 2)
    return slow0, slow1, kap


def simulate(p_mat, p_aro, grid: Grid, T=None):
    """Return dict with release-time field, cumulative release R (2, nt) and air intensity I (2, nt).

    p_mat: (nz, nr, 3) material probabilities;  p_aro: (nz, nr, 3) aroma probs (none, lime, lav).
    Each aroma's total mass is normalised to 1 (equal amounts in every design).
    """
    p = grid.p
    slow0, slow1, kap = mix_props(p_mat, p)
    if T is None:
        T = arrival_time(slow0, slow1, grid)
    vol = jnp.asarray(grid.vol)
    load = p_aro[..., 1:] * vol[..., None]                       # (nz, nr, 2)
    mass = load / (jnp.sum(load, axis=(0, 1), keepdims=True) + 1e-12)
    # duration of crossing the cell
    w = p.h * jnp.where(T < p.t_bite, slow0, slow1)
    w = jnp.maximum(w, p.min_width)
    t = jnp.asarray(grid.t)
    inside = jnp.asarray(grid.inside)
    Tm = jnp.where(inside, T, BIG)
    # cumulative fraction released at time t from each cell (logistic ramp across the cell)
    F = jax.nn.sigmoid((t[:, None, None] - Tm[None]) / (w[None] / 4.0))   # (nt, nz, nr)
    R = jnp.einsum("tij,ijk->kt", F, mass)                      # (2, nt)
    Rair = jnp.einsum("tij,ijk->kt", F, mass * kap)
    q = jnp.diff(Rair, axis=1, prepend=0.0) / p.dt_out          # release rate into air
    I = washout(q, p)
    return dict(T=T, R=R, I=I, q=q)


def washout(q, p: Params):
    """Mouth-air concentration: dC/dt = q - C / tau (exact discrete exponential filter)."""
    a = np.exp(-p.dt_out / p.tau_wash)

    def step(c, qt):
        c = a * c + (1 - a) * p.tau_wash * qt
        return c, c

    _, I = jax.lax.scan(step, jnp.zeros(q.shape[0]), q.T)
    return I.T / p.tau_wash   # normalised so that a constant rate q gives I -> q


# ---------------------------------------------------------------- metrics
def onset_time(curve, t, frac=0.1):
    """First time the curve reaches frac * its max (linear interpolation)."""
    c = np.asarray(curve); t = np.asarray(t)
    thr = frac * c.max()
    idx = np.argmax(c >= thr)
    if idx == 0:
        return float(t[0])
    t0, t1, c0, c1 = t[idx - 1], t[idx], c[idx - 1], c[idx]
    return float(t0 + (thr - c0) / (c1 - c0 + 1e-12) * (t1 - t0))


def f2_similarity(R, Rstar, t, every=5.0):
    """FDA dissolution similarity factor f2 on the cumulative curves (in % released)."""
    t = np.asarray(t)
    sel = (np.abs((t / every) - np.round(t / every)) < 1e-6) & (t > 0)
    d = 100 * (np.asarray(R)[..., sel] - np.asarray(Rstar)[..., sel])
    msd = np.mean(d ** 2, axis=-1)
    return 50 * np.log10(100 / np.sqrt(1 + msd))


def overlap(I):
    a = np.asarray(I[0]) / (np.sum(I[0]) + 1e-12)
    b = np.asarray(I[1]) / (np.sum(I[1]) + 1e-12)
    return float(np.sum(np.minimum(a, b)))
