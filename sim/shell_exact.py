"""Exact (grid-free) simulator for CONCENTRIC coat designs: the same physics as aroma_sim, without its
numerical front diffusion (E24 found aroma_sim at dx 0.15 releases a buried layer over +-5 s instead of
+-0.5 s; see EXPERIMENTS.md E29).

Physics (identical to aroma_sim / aroma3d):
- The solid surface recedes inwards; inside a coat of material j the front moves at
  v_j * (1 + (c_j - 1) * sigmoid((t - t_bite) / w)): sucking speed v_j, chew factor c_j after the bite.
  With W_j(t) = integral_0^t (1 + (c_j - 1) sigmoid((s - t_bite)/w)) ds (closed form, softplus), the front
  crosses a coat of thickness h entered at time T_in when v_j (W_j(T_out) - W_j(T_in)) = h. Exact.
- A sphere of radius R eroded to depth d has lost volume (4/3) pi (R^3 - (R - d)^3). Aroma is uniform within
  a coat, so coat k releases dose_k x (eroded share of the coat's volume).
- Released aroma reaches mouth air with fat retention kappa[material][aroma]; mouth air is one well-mixed
  volume: dC/dt = release rate / V_mouth - lambda C (integrated exactly per sub-step).
- Total mass of each aroma = cfg.amounts (as in aroma_sim); coat doses are shares of it.
Output sampled at t = (k + 1) T / n_out, like aroma_sim.

Input: thicknesses (K,) from the surface inwards (the last coat is extended to the centre), materials (K,)
in {0 isomalt, 1 gelatin, 2 cocoa butter}, doses (K, 2) (lime, lavender), cfg (aroma_sim.Config).
Output: C (n_out, 2) mouth-air curves; also unit responses G (K, n_out, 2) for the dose QP."""
import numpy as np
import jax, jax.numpy as jnp

MATS = ("isomalt", "gelatin", "cocoa_butter")
SUB = 40          # sub-steps per output interval for the clearance integral


def _W(t, c, tb, w):
    sp = jax.nn.softplus
    return t + (c - 1.0) * w * (sp((t - tb) / w) - sp(-tb / w))


def _W_inv(u, c, tb, w, iters=60):
    lo = jnp.zeros_like(u); hi = jnp.maximum(u / jnp.minimum(1.0, c), u) + 1e-9
    def body(_, lh):
        lo, hi = lh; mid = 0.5 * (lo + hi)
        big = _W(mid, c, tb, w) > u
        return jnp.where(big, lo, mid), jnp.where(big, mid, hi)
    lo, hi = jax.lax.fori_loop(0, iters, body, (lo, hi))
    return 0.5 * (lo + hi)


def rates_of(cfg):
    """The eater-specific rates as arrays (so one compiled function serves every eater; vmap-able)."""
    return dict(speeds=jnp.asarray(cfg.speeds, jnp.float32),
                chew=jnp.asarray(cfg.chew if cfg.chew is not None else (cfg.chew_boost,) * 3, jnp.float32),
                kappa=jnp.asarray(cfg.kappa if cfg.kappa is not None else ((1.0, 1.0),) * 3, jnp.float32),
                lam=jnp.float32(cfg.lam), t_bite=jnp.float32(cfg.t_bite))


def responses_r(th, mats, rates, cfg):
    """Unit-dose mouth-air responses G[k, t, a] for eater `rates` (see rates_of); cfg gives only the fixed
    settings (R_cap, T, n_out, chew_width, V_mouth)."""
    th = jnp.asarray(th, jnp.float32); mats = jnp.asarray(mats)
    R = cfg.R_cap; K = th.shape[0]; w = cfg.chew_width; tb = rates["t_bite"]
    D = jnp.concatenate([jnp.zeros(1), jnp.cumsum(th)])
    D = jnp.minimum(D, R).at[-1].set(R)                       # the innermost coat reaches the centre
    v = rates["speeds"][mats]; c = rates["chew"][mats]; kap = rates["kappa"][mats]
    def cross(T_in, k):
        return _W_inv(_W(T_in, c[k], tb, w) + (D[k + 1] - D[k]) / v[k], c[k], tb, w), T_in
    _, T_in = jax.lax.scan(cross, jnp.float32(0.0), jnp.arange(K))
    n = cfg.n_out * SUB; dt = cfg.T / n
    t = (jnp.arange(n) + 1) * dt
    def depth(k):
        prog = v[k] * (_W(t, c[k], tb, w) - _W(T_in[k], c[k], tb, w))
        return jnp.clip(D[k] + jnp.where(t > T_in[k], prog, 0.0), D[k], D[k + 1])
    d = jax.vmap(depth)(jnp.arange(K))                                    # (K, n)
    vol = lambda x: R ** 3 - (R - x) ** 3
    share = (vol(d) - vol(D[:-1, None])) / (vol(D[1:, None]) - vol(D[:-1, None]) + 1e-12)
    rel = jnp.diff(jnp.concatenate([jnp.zeros((K, 1)), share], 1), axis=1)
    rel = rel[:, :, None] * kap[:, None, :] / cfg.V_mouth                                   # (K, n, 2)
    decay = jnp.exp(-rates["lam"] * dt)
    def filt(Cprev, r):
        Cn = Cprev * decay + r
        return Cn, Cn
    _, Cs = jax.lax.scan(filt, jnp.zeros((K, 2)), jnp.moveaxis(rel, 1, 0))
    return jnp.moveaxis(Cs[SUB - 1::SUB], 1, 0)                                             # (K, n_out, 2)


def responses(th, mats, cfg):
    return responses_r(th, mats, rates_of(cfg), cfg)


def curves(th, mats, doses, cfg):
    """Mouth-air curves (n_out, 2) for coat doses (K, 2); each aroma normalised to cfg.amounts."""
    doses = jnp.asarray(doses, jnp.float32)
    doses = doses / (doses.sum(0, keepdims=True) + 1e-12) * jnp.asarray(cfg.amounts)[None]
    G = responses(th, mats, cfg)
    return jnp.einsum("kta,ka->ta", G, doses)


def from_desc(desc):
    th = np.array([r["thickness_mm"] for r in desc], np.float32)
    mats = np.array([MATS.index(r["material"]) for r in desc])
    doses = np.array([[r.get("lime_mass", 0.0), r.get("lavender_mass", 0.0)] for r in desc], np.float32)
    return th, mats, doses


def make(cfg):
    """Jitted (curves, responses) for one eater configuration."""
    return (jax.jit(lambda th, mats, doses: curves(th, mats, doses, cfg)),
            jax.jit(lambda th, mats: responses(th, mats, cfg)))


def front_depth(th, mats, rates, cfg):
    """Depth of the erosion front (mm from the surface) at the n_out output times."""
    th = jnp.asarray(th, jnp.float32); mats = jnp.asarray(mats)
    R = cfg.R_cap; K = th.shape[0]; w = cfg.chew_width; tb = rates["t_bite"]
    D = jnp.concatenate([jnp.zeros(1), jnp.cumsum(th)]); D = jnp.minimum(D, R).at[-1].set(R)
    v = rates["speeds"][mats]; c = rates["chew"][mats]
    def cross(T_in, k):
        return _W_inv(_W(T_in, c[k], tb, w) + (D[k + 1] - D[k]) / v[k], c[k], tb, w), T_in
    _, T_in = jax.lax.scan(cross, jnp.float32(0.0), jnp.arange(K))
    t = (jnp.arange(cfg.n_out) + 1) * cfg.T / cfg.n_out
    def depth(k):
        prog = v[k] * (_W(t, c[k], tb, w) - _W(T_in[k], c[k], tb, w))
        return jnp.where(t > T_in[k], jnp.clip(D[k] + prog, D[k], D[k + 1]), D[k])
    d = jax.vmap(depth)(jnp.arange(K))
    return jnp.max(jnp.where(t[None] > T_in[:, None], d, 0.0), 0)
