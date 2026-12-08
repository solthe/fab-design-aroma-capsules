"""E31 core: 3D unit-dose responses under bite-fracture scenarios, and the exact expected-loss dose QP.

Extends aroma3d (E24) without changing its physics:
  * arbitrary crack planes (any normal n, offset o from the centre) that open at the bite time t_bite;
    a crack may open FULLY (the whole plane through the capsule) or PARTLY (only where the plane is within
    depth d_lim of the outer surface: a crack started at the tooth indentation that has not run through,
    Agrawal & Lucas 2003); optionally it opens only in brittle material (isomalt), never in tough gelatin
    (fragmentation scales with sqrt(toughness/modulus), Agrawal et al. 1997);
  * eater rates (speeds, chew factors, kappa, clearance, t_bite) are traced arrays, so one compiled function
    serves every eater and scenario;
  * one arrival-time solve gives the unit-dose responses G[r, t, aroma] of EVERY region r (coat, pocket,
    channel ...) at once: aroma is passive, so the mouth-air curve of any dose vector m is G^T m (linear).

Input -> output: material field (voxel ints) + region field (voxel ints) + scenario (cracks) + rates
-> arrival time T(x) (Godunov eikonal in each material's warped clock, exact smooth bite)
-> per-voxel release ramps -> per-region released fraction (x kappa) -> clearance filter
-> G (n_reg, n_out, 2).  Doses m (n_reg, 2) -> C = sum_r m_r G_r -> loss / f2 / onset.
"""
import math
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

import aroma3d as A3
import shell_exact as SE

BIG = 1e5
P_MAX = 3            # cracks per scenario


@dataclass(frozen=True)
class Geom:
    R_cap: float = 6.0
    dx: float = 0.15
    T: float = 60.0
    dt: float = 0.05
    n_out: int = 60
    chew_width: float = 0.25
    V_mouth: float = 1.0
    sym: tuple = (False, False, False)
    margin: int = 2
    tol: float = 1e-5
    t_chunk: int = 40


def rates_of(cfg):
    return SE.rates_of(cfg)


def W(t, c, tb, w):
    return t + (c - 1.0) * w * (jax.nn.softplus((t - tb) / w) - jax.nn.softplus(-tb / w))


def Winv(u, c, tb, w, n=7):
    t = jnp.where(u <= tb, u, tb + (u - tb) / c)
    for _ in range(n):
        t = t - (W(t, c, tb, w) - u) / (1.0 + (c - 1.0) * jax.nn.sigmoid((t - tb) / w))
    return t


def _sweep(T, slow, cv, solid, h, tb, w, sym):
    big = BIG * 0.5
    nb = []
    for ax in range(3):
        a = jnp.minimum(A3._shift(T, ax, -1, sym[ax]), A3._shift(T, ax, 1, sym[ax]))
        nb.append(jnp.where(a < big, W(a, cv, tb, w), BIG))
    a = jnp.minimum(jnp.minimum(nb[0], nb[1]), nb[2])
    c = jnp.maximum(jnp.maximum(nb[0], nb[1]), nb[2])
    b = nb[0] + nb[1] + nb[2] - a - c
    f = slow * h
    u1 = a + f
    u2 = 0.5 * (a + b + jnp.sqrt(jnp.maximum(2 * f * f - (a - b) ** 2, 0.0)))
    s3 = a + b + c
    u3 = (s3 + jnp.sqrt(jnp.maximum(s3 * s3 - 3.0 * (a * a + b * b + c * c - f * f), 0.0))) / 3.0
    u = jnp.where(u1 <= b, u1, jnp.where(u2 <= c, u2, u3))
    Tn = jnp.where(a < big, Winv(u, cv, tb, w), BIG)
    return jnp.where(solid, jnp.minimum(T, Tn), BIG)


def nominal_scenario():
    return dict(normal=np.tile(np.array([0, 0, 1.0], np.float32), (P_MAX, 1)), offset=np.zeros(P_MAX, np.float32),
                dlim=np.full(P_MAX, 99.0, np.float32), active=np.zeros(P_MAX, bool), brittle=np.array(False))


def stack_scen(sc):
    return {k: np.stack([s[k] for s in sc]) for k in sc[0]}


class Solver:
    """Batched 3D response solver for a fixed grid. Call responses(mat, region, scen_batch, rates)."""

    def __init__(self, geom: Geom, n_reg: int):
        self.geom, self.n_reg = geom, n_reg
        cfg3 = A3.Config3D(R_cap=geom.R_cap, dx=geom.dx, sym=geom.sym, margin=geom.margin)
        g = A3.build_grid(cfg3)
        self.grid = g
        self.shape = g["shape"]
        self.depth = jnp.asarray(g["depth"])
        self.phi0 = jnp.asarray(g["phi0"])
        self.X, self.Y, self.Z = (jnp.asarray(g[k]) for k in ("X", "Y", "Z"))
        n_in = int(round(geom.T / geom.dt / geom.n_out))
        self.n_in, self.dtf = n_in, geom.T / (geom.n_out * n_in)
        self.K = geom.n_out * n_in
        self._resp = jax.jit(self._responses_batch)

    # ---------------------------------------------------------------- one scenario
    def _one(self, mat, region, sc, rates):
        G, h = self.geom, self.geom.dx
        tb, w = rates["t_bite"], G.chew_width
        solid = self.phi0 > 0
        v = rates["speeds"][mat]; slow = 1.0 / v
        cv = rates["chew"][mat]
        U0 = jnp.where(solid & (self.depth < h), self.depth * slow, BIG)
        Wtb = W(tb, cv, tb, w)
        Uc = jnp.full(self.shape, BIG)
        for p in range(P_MAX):
            n = sc["normal"][p]
            d = n[0] * self.X + n[1] * self.Y + n[2] * self.Z - sc["offset"][p]
            ok = jnp.where(sc["brittle"], mat == 0, True)
            near = solid & (jnp.abs(d) < h) & sc["active"][p] & (self.depth < sc["dlim"][p]) & ok
            Uc = jnp.where(near, jnp.minimum(Uc, Wtb + jnp.abs(d) * slow), Uc)
        crack_src = Uc < U0
        U0 = jnp.minimum(U0, Uc)
        T0 = jnp.where(U0 < BIG * 0.5, Winv(U0, cv, tb, w), BIG)
        T0 = jnp.where(solid, T0, BIG)
        max_iter = 6 * max(self.shape)

        def cond(st):
            return (st[2] > G.tol) & (st[1] < max_iter)

        def body(st):
            T, it, _ = st
            Tn = T
            for _ in range(4):
                Tn = _sweep(Tn, slow, cv, solid, h, tb, w, G.sym)
            return Tn, it + 4, jnp.max(jnp.where(Tn < BIG * 0.5, T - Tn, 0.0))

        T, it, _ = jax.lax.while_loop(cond, body, (T0, jnp.int32(0), jnp.float32(1e9)))
        U = jnp.where(T < BIG * 0.5, W(T, cv, tb, w), BIG)
        floor = jnp.where(crack_src & (U >= Wtb), Wtb, 0.0)
        lo = jnp.maximum(U - 0.5 * h * slow, floor)
        hi = jnp.maximum(U + 0.5 * h * slow, lo + 1e-6)
        # per-region unit-dose weights (x kappa)
        oh = jax.nn.one_hot(region.ravel(), self.n_reg) * self.phi0.ravel()[:, None]          # (N, R)
        vol = oh.sum(0) + 1e-12
        kap = rates["kappa"][mat.ravel()]                                                    # (N, 2)
        wts = (oh[:, :, None] * kap[:, None, :] / vol[None, :, None]).reshape(-1, self.n_reg * 2)
        cvf, lof, inv = cv.ravel(), lo.ravel(), 1.0 / (hi - lo).ravel()
        nck = (self.K + 1 + G.t_chunk - 1) // G.t_chunk
        tk = jnp.arange(nck * G.t_chunk, dtype=jnp.float32) * self.dtf

        def chunk(i):
            tt = jax.lax.dynamic_slice(tk, (i * G.t_chunk,), (G.t_chunk,))
            F = jnp.clip((W(tt[:, None], cvf[None], tb, w) - lof[None]) * inv[None], 0.0, 1.0)
            return F @ wts                                                                 # (Tc, R*2)

        M = jax.lax.map(chunk, jnp.arange(nck)).reshape(-1, self.n_reg, 2)[:self.K + 1]
        dM = jnp.diff(M, axis=0)                                                           # (K, R, 2)
        a = jnp.exp(-rates["lam"] * self.dtf)

        def filt(c, d):
            c = c * a + d / G.V_mouth
            return c, c
        _, Cs = jax.lax.scan(filt, jnp.zeros((self.n_reg, 2)), dM)
        return jnp.moveaxis(Cs[self.n_in - 1::self.n_in], 0, 1), it                      # (R, n_out, 2)

    def arrival_field(self, mat, sc, rates):
        """Arrival time T(x) for one scenario (for renderings): solid left at time t is {T > t}."""
        if not hasattr(self, "_arr"):
            def arr(mat, sc, rates):
                G, h = self.geom, self.geom.dx
                tb, w = rates["t_bite"], G.chew_width
                solid = self.phi0 > 0
                slow = 1.0 / rates["speeds"][mat]; cv = rates["chew"][mat]
                U0 = jnp.where(solid & (self.depth < h), self.depth * slow, BIG)
                Wtb = W(tb, cv, tb, w)
                for p in range(P_MAX):
                    n = sc["normal"][p]
                    d = n[0] * self.X + n[1] * self.Y + n[2] * self.Z - sc["offset"][p]
                    ok = jnp.where(sc["brittle"], mat == 0, True)
                    near = solid & (jnp.abs(d) < h) & sc["active"][p] & (self.depth < sc["dlim"][p]) & ok
                    U0 = jnp.where(near, jnp.minimum(U0, Wtb + jnp.abs(d) * slow), U0)
                T = jnp.where(solid & (U0 < BIG * 0.5), Winv(U0, cv, tb, w), BIG)

                def body(i, T):
                    return _sweep(T, slow, cv, solid, h, tb, w, G.sym)
                return jax.lax.fori_loop(0, 6 * max(self.shape), body, T)
            self._arr = jax.jit(arr)
        return self._arr(jnp.asarray(mat, jnp.int32), {k: jnp.asarray(v) for k, v in sc.items()}, rates)

    def _responses_batch(self, mat, region, scen, rates):
        return jax.lax.map(lambda sc: self._one(mat, region, sc, rates), scen)

    def responses(self, mat, region, scen, rates):
        """scen: stacked scenario dict (leading axis S). Returns G (S, R, n_out, 2), iterations (S,)."""
        return self._resp(jnp.asarray(mat, jnp.int32), jnp.asarray(region, jnp.int32),
                          {k: jnp.asarray(v) for k, v in scen.items()}, rates)


# ------------------------------------------------------------------ concentric fields
def coat_fields(th, mats, depth, R=6.0):
    """Coats from the surface inwards (last coat to the centre) -> material and region (coat index) fields."""
    D = jnp.concatenate([jnp.zeros(1), jnp.cumsum(jnp.asarray(th, jnp.float32))])
    K = D.shape[0] - 1
    idx = jnp.clip(jnp.searchsorted(D[1:K], jnp.maximum(depth, 0.0), side="right"), 0, K - 1)
    return jnp.asarray(mats)[idx], idx


# ------------------------------------------------------------------ expected-loss dose QP
def place_aroma_multi(Gs, w, Ct, dt, amounts, iters=400):
    """Exact convex QP: doses m (R, 2) >= 0, sum_r m[:, a] = amount_a, minimising sum_s w_s curve_loss(G_s^T m).
    Gs: (S, R, T, 2); w: (S,) weights; Ct: (T, 2) (or (S, T, 2) per-scenario targets)."""
    S, R = Gs.shape[0], Gs.shape[1]
    Ct = jnp.broadcast_to(Ct, (S,) + Ct.shape[-2:])

    def loss_i(m, i):
        C = jnp.einsum("srt,r->st", Gs[..., i], m)
        cum, cumt = jnp.cumsum(C, 1) * dt, jnp.cumsum(Ct[..., i], 1) * dt
        sc = cumt.max(1, keepdims=True) + 1e-9; sp = Ct[..., i].max(1, keepdims=True) + 1e-9
        per = jnp.mean(((cum - cumt) / sc) ** 2, 1) + 0.5 * jnp.mean(((C - Ct[..., i]) / sp) ** 2, 1)
        return jnp.sum(w * per)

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


def curve_losses(Gs, m, Ct, dt):
    """Per-scenario curve_loss of doses m: (S,)."""
    C = jnp.einsum("srta,ra->sta", Gs, m)
    Ct = jnp.broadcast_to(Ct, C.shape)
    cum, cumt = jnp.cumsum(C, 1) * dt, jnp.cumsum(Ct, 1) * dt
    sc = cumt.max(1, keepdims=True) + 1e-9; sp = Ct.max(1, keepdims=True) + 1e-9
    return (jnp.mean(((cum - cumt) / sc) ** 2, 1) + 0.5 * jnp.mean(((C - Ct) / sp) ** 2, 1)).sum(-1)


# ------------------------------------------------------------------ scenario distribution
P_N = (0.25, 0.35, 0.25, 0.15)      # P(0, 1, 2, 3 cracks): ASSUMPTION (no source); results also reported per n
OFF_MAX = 0.5                       # |offset| <= 0.5 R, uniform
P_FULL = 0.5                        # crack runs through vs. partial
DLIM = (1.0, 4.0)                   # partial crack: depth reached from the surface (mm), uniform


def _unit(rng):
    v = rng.normal(size=3); return (v / np.linalg.norm(v)).astype(np.float32)


def sample_scenario(rng, n, brittle=False, R=6.0):
    s = nominal_scenario(); s["brittle"] = np.array(bool(brittle))
    for p in range(n):
        s["normal"][p] = _unit(rng)
        s["offset"][p] = rng.uniform(-OFF_MAX, OFF_MAX) * R
        s["dlim"][p] = 99.0 if rng.random() < P_FULL else rng.uniform(*DLIM)
        s["active"][p] = True
    s["n"] = n
    return s


def scenario_set(per_n, seed, brittle=False):
    """Stratified set: per_n = (k1, k2, k3) fracture scenarios with 1, 2, 3 cracks, plus the nominal case.
    Weights: P_N[n] split equally within each stratum. Returns (stacked arrays, weights, n-list)."""
    rng = np.random.default_rng(seed)
    sc, w, ns = [nominal_scenario()], [P_N[0]], [0]
    sc[0]["brittle"] = np.array(bool(brittle))
    for n, k in zip((1, 2, 3), per_n):
        for _ in range(k):
            s = sample_scenario(rng, n, brittle); s.pop("n")
            sc.append(s); w.append(P_N[n] / k); ns.append(n)
    return stack_scen(sc), np.asarray(w, np.float32), np.asarray(ns)


def describe_scen(scen, i):
    return dict(normal=np.asarray(scen["normal"][i]).round(3).tolist(), offset=np.asarray(scen["offset"][i]).round(3).tolist(),
                dlim=np.asarray(scen["dlim"][i]).round(2).tolist(), active=np.asarray(scen["active"][i]).tolist(),
                brittle=bool(scen["brittle"][i]))
