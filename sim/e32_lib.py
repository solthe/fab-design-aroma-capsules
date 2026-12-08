"""E32 shared pieces: a DIFFERENTIABLE, generalised copy of shell_exact (exact concentric-coat solver) and an
explicit-quadratic dose QP.

Why a copy: shell_exact._W_inv inverts the bite clock by bisection, which has zero/meaningless gradient with
respect to its inputs. Here W_inv carries an implicit-function JVP (dT = (du - dW_params) / W'(T)), so the
mouth-air curves are differentiable in coat thicknesses, the capsule radius and every eater/material rate.
The forward values are identical to shell_exact (checked in e32_check.py).

Generalisations (all needed by E32):
- per-coat rates (v, c, kappa) instead of material indices, so new materials (aerated gelatin, mixtures)
  are just other numbers;
- the outer radius R is an input (coat-thickness errors change it).

Dose QP: for one aroma, the checkpoint loss curve_loss is (1/T)||Phi^T m - y||^2 with
Phi = [dt cumsum(G)/sc ; sqrt(.5) G/sp] (K x 2T); averaged over S draws it is m^T H m / 2 + g^T m + c with an
explicit K x K matrix H. Doses: m >= 0, sum m = amount (each aroma's total fixed), solved by FISTA with the
exact Lipschitz constant (max eigenvalue of H)."""
import numpy as np
import jax, jax.numpy as jnp
import shell_exact as SE, common as Cm, optimize as O, robust as RB

BASE = Cm.lit_fast()
T_AX = np.arange(1, BASE.n_out + 1) * BASE.T / BASE.n_out
DT = float(T_AX[1] - T_AX[0])
SEL5 = np.arange(len(T_AX))[np.abs(T_AX / 5 - np.round(T_AX / 5)) < 1e-6]
SHORT = dict(sequential="seq", lavender_first="lav", burst_then_sustain="bur", alternating="alt")
TARGETS = list(SHORT)
_SPECS = {}


def Ct_of(tn, lam=0.2):
    """Target curves (T, 2); area scales with the eater's clearance (as common.Problem)."""
    if tn not in _SPECS:
        _SPECS[tn] = Cm.load_spec(tn)
    import dataclasses
    return np.asarray(O.target_curves(_SPECS[tn], dataclasses.replace(BASE, lam=float(lam)), T_AX))


# ------------------------------------------------------------------ differentiable bite clock
_W = SE._W


@jax.custom_jvp
def W_inv(u, c, tb, w):
    return SE._W_inv(u, c, tb, w, iters=60)


@W_inv.defjvp
def _W_inv_jvp(p, tg):
    u, c, tb, w = p
    du, dc, dtb, dw = tg
    T = W_inv(u, c, tb, w)
    Wt = 1.0 + (c - 1.0) * jax.nn.sigmoid((T - tb) / w)            # dW/dt > 0
    _, dWp = jax.jvp(lambda c_, tb_, w_: _W(T, c_, tb_, w_), (c, tb, w), (dc, dtb, dw))
    return T, (du - dWp) / Wt


def resp(th, v, c, kap, lam, tb, R, w=BASE.chew_width, n_out=BASE.n_out, T=BASE.T, Vm=BASE.V_mouth, sub=SE.SUB):
    """Unit-dose responses G (K, n_out, 2). th (K,) from the surface inwards (last coat runs to the centre),
    v/c (K,) per-coat speed and chew factor, kap (K, 2) per-coat fat retention, lam, tb scalars, R radius."""
    K = th.shape[0]
    D = jnp.concatenate([jnp.zeros(1, th.dtype), jnp.cumsum(th)])
    D = jnp.minimum(D, R).at[-1].set(R)

    def cross(T_in, k):
        return W_inv(_W(T_in, c[k], tb, w) + (D[k + 1] - D[k]) / v[k], c[k], tb, w), T_in
    _, T_in = jax.lax.scan(cross, jnp.zeros((), th.dtype), jnp.arange(K))
    n = n_out * sub; dt = T / n
    t = (jnp.arange(n, dtype=th.dtype) + 1) * dt

    def depth(k):
        prog = v[k] * (_W(t, c[k], tb, w) - _W(T_in[k], c[k], tb, w))
        return jnp.clip(D[k] + jnp.where(t > T_in[k], prog, 0.0), D[k], D[k + 1])
    d = jax.vmap(depth)(jnp.arange(K))
    vol = lambda x: R ** 3 - (R - x) ** 3
    share = (vol(d) - vol(D[:-1, None])) / (vol(D[1:, None]) - vol(D[:-1, None]) + 1e-12)
    rel = jnp.diff(jnp.concatenate([jnp.zeros((K, 1), th.dtype), share], 1), axis=1)
    rel = rel[:, :, None] * kap[:, None, :] / Vm
    decay = jnp.exp(-lam * dt)

    def filt(Cp, r):
        Cn = Cp * decay + r
        return Cn, Cn
    _, Cs = jax.lax.scan(filt, jnp.zeros((K, 2), th.dtype), jnp.moveaxis(rel, 1, 0))
    return jnp.moveaxis(Cs[sub - 1::sub], 1, 0)


def eater_rates(cfg, foam=None):
    """Per-material rate table of one eater: v (P,), c (P,), kap (P, 2), lam, tb. Materials 0-2 as shell_exact;
    if foam (void fraction eps) is given, material 3 = aerated gelatin: v_gel / (1 - eps), gelatin chew/kappa."""
    r = SE.rates_of(cfg)
    v, c, k = np.asarray(r["speeds"], np.float64), np.asarray(r["chew"], np.float64), np.asarray(r["kappa"], np.float64)
    if foam is not None:
        v = np.append(v, v[1] / (1.0 - foam)); c = np.append(c, c[1]); k = np.vstack([k, k[1:2]])
    return dict(v=v, c=c, kap=k, lam=float(cfg.lam), tb=float(cfg.t_bite))


def stack_eaters(cfgs, foam=None):
    rs = [eater_rates(c, foam) for c in cfgs]
    return {kk: jnp.asarray(np.stack([np.asarray(r[kk]) for r in rs])) for kk in rs[0]}


def G_mats(th, mats, er, R=BASE.R_cap):
    """Responses for material indices `mats` and one eater's rate table `er`."""
    return resp(th, er["v"][mats], er["c"][mats], er["kap"][mats], er["lam"], er["tb"], R)


# ------------------------------------------------------------------ explicit quadratic dose program
def features(G, Ct):
    """G (..., K, T) of one aroma, Ct (..., T) -> Phi (..., K, 2T), y (..., 2T) with loss = mean_T-normalised
    ||Phi^T m - y||^2 / T (exactly optimize.curve_loss for that aroma)."""
    cumt = jnp.cumsum(Ct, -1) * DT
    sc = cumt.max(-1, keepdims=True) + 1e-9; sp = Ct.max(-1, keepdims=True) + 1e-9
    Phi = jnp.concatenate([jnp.cumsum(G, -1) * DT / sc[..., None, :], jnp.sqrt(0.5) * G / sp[..., None, :]], -1)
    y = jnp.concatenate([cumt / sc, jnp.sqrt(0.5) * Ct / sp], -1)
    return Phi, y


def quad(G, Ct, wts=None):
    """Mean over draws of the per-aroma loss as (H, g, c): loss(m) = m^T H m / 2 + g^T m + c.
    G (S, K, T), Ct (S, T), wts (S,) summing to 1 (default uniform)."""
    Tn = G.shape[-1]
    Phi, y = features(G, Ct)
    S = G.shape[0]
    wts = jnp.full(S, 1.0 / S, G.dtype) if wts is None else wts
    H = 2.0 / Tn * jnp.einsum("s,skt,sjt->kj", wts, Phi, Phi)
    g = -2.0 / Tn * jnp.einsum("s,skt,st->k", wts, Phi, y)
    c = 1.0 / Tn * jnp.einsum("s,st->", wts, y * y)
    return H, g, c


def proj_simplex(v, s):
    u = jnp.sort(v)[::-1]; css = jnp.cumsum(u); j = jnp.arange(1, v.size + 1)
    rho = jnp.max(jnp.where(u - (css - s) / j > 0, j, 0))
    return jnp.maximum(v - (css[rho - 1] - s) / rho, 0.0)


def qp_simplex(H, g, c, amount, iters=800):
    """min m^T H m/2 + g^T m + c, m >= 0, sum m = amount. FISTA, step 1/lambda_max(H). Returns (m, value)."""
    K = H.shape[0]
    L = jnp.linalg.eigvalsh(H)[-1] * 1.0001 + 1e-12
    f = lambda m: 0.5 * m @ H @ m + g @ m + c
    m0 = jnp.full(K, amount / K, H.dtype)

    def body(st, _):
        m, y, t = st
        mn = proj_simplex(y - (H @ y + g) / L, amount)
        tn = (1 + jnp.sqrt(1 + 4 * t * t)) / 2
        return (mn, mn + (t - 1) / tn * (mn - m), tn), None
    (m, _, _), _ = jax.lax.scan(body, (m0, m0, jnp.ones((), H.dtype)), None, length=iters)
    return m, f(m)


def dose_qp(G, Ct, amounts=(1.0, 1.0), wts=None, iters=800):
    """G (S, K, T, 2), Ct (S, T, 2) -> doses (K, 2), summed mean loss over the two aromas."""
    ms, ls = [], []
    for i in range(2):
        H, g, c = quad(G[..., i], Ct[..., i], wts)
        m, l = qp_simplex(H, g, c, amounts[i], iters)
        ms.append(m); ls.append(l)
    return jnp.stack(ms, 1), ls[0] + ls[1]


# ------------------------------------------------------------------ scores
def loss_np(C, Ct):
    cum, cumt = np.cumsum(C, -2) * DT, np.cumsum(Ct, -2) * DT
    sc = cumt.max(-2, keepdims=True) + 1e-9; sp = Ct.max(-2, keepdims=True) + 1e-9
    return (np.mean(((cum - cumt) / sc) ** 2, -2) + 0.5 * np.mean(((C - Ct) / sp) ** 2, -2)).sum(-1)


def f2_np(C, Ct):
    """f2 (all points, E9/E20 convention), batched over leading axes -> (..., 2)."""
    cum, cumt = np.cumsum(C, -2) * DT, np.cumsum(Ct, -2) * DT
    d = 100 * (cum[..., SEL5, :] - cumt[..., SEL5, :]) / cumt[..., -1:, :]
    return 50 * np.log10(100 / np.sqrt(1 + np.mean(d ** 2, -2)))


def depths_from_logits(z, K, R=BASE.R_cap, t_min=0.3):
    """exact_bl / bench mapping: K-1 logits -> K thicknesses (the last runs to the centre), all >= t_min."""
    frac = jax.nn.softmax(jnp.concatenate([z, jnp.zeros(1, z.dtype)]))
    th = t_min + (R - K * t_min) * frac[:-1]
    b = jnp.cumsum(th)
    return jnp.diff(jnp.concatenate([jnp.zeros(1, z.dtype), b, jnp.full(1, R, z.dtype)]))


def desc_arrays(desc):
    th = np.array([r["thickness_mm"] for r in desc], np.float64)
    mats = np.array([SE.MATS.index(r["material"]) if r["material"] in SE.MATS else 3 for r in desc])
    doses = np.array([[r.get("lime_mass", 0.0), r.get("lavender_mass", 0.0)] for r in desc], np.float64)
    return th, mats, doses


def to_desc(th, mats, m, names=SE.MATS + ("aerated_gelatin",)):
    rows, d0 = [], 0.0
    for k in range(len(th)):
        rows.append(dict(depth_mm=[round(d0, 4), round(d0 + float(th[k]), 4)], thickness_mm=round(float(th[k]), 4),
                         material=names[int(mats[k])], lime_mass=float(m[k, 0]), lavender_mass=float(m[k, 1])))
        d0 += float(th[k])
    return rows


def paired_boot(a, b, stat=np.mean, n=2000, seed=0):
    """Bootstrap CI of stat(a) - stat(b) over paired units."""
    rng = np.random.default_rng(seed); N = len(a); out = np.empty(n)
    for i in range(n):
        j = rng.integers(0, N, N); out[i] = stat(a[j]) - stat(b[j])
    return float(stat(a) - stat(b)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
