"""N1: convex-relaxation lower bound on the loss (and upper bound on f2) of ANY concentric capsule.

Input -> output: target name, eater cfg, minimum coat thickness h -> per aroma a convex QP over the release
per solver sub-step r (n = n_out * SUB values):
    0 <= r_j <= (M/V) g_j,   sum_j r_j <= M/V
where g_j bounds the share of one coat (thickness >= h) that the fastest material can erode in sub-step j,
at any depth the front can have reached by then (sphere geometry). Mouth air C = A r (exact clearance, the
same sub-step recursion as shell_exact). Every concentric design (any K, materials, doses, kappa <= 1) maps
to a feasible r, so min loss over the set is a lower bound. Tiers: h = None ("clearance-only": only the
budget; valid for any release mechanism) or h in mm ("speed-limited").
The QP is solved by FISTA; the bound reported is CERTIFIED by the Frank-Wolfe gap:
    LB = f(r) + min_{s in P} <grad f(r), s - r>   (<= f*), LMO = fractional knapsack.
"""
import numpy as np
import shell_exact as SE
import e32_lib as L

BASE = L.BASE
R, V, W_ = BASE.R_cap, BASE.V_mouth, BASE.chew_width
NOUT, SUB, TT = BASE.n_out, SE.SUB, BASE.T
N = NOUT * SUB
DTS = TT / N
TS = (np.arange(N) + 1) * DTS
TAX, DT = L.T_AX, L.DT
SEL5 = L.SEL5


def Wnp(t, c, tb, w=W_):
    sp = lambda x: np.logaddexp(0.0, x)
    return t + (c - 1.0) * w * (sp((t - tb) / w) - sp(-tb / w))


def vol(x):
    return R ** 3 - (R - x) ** 3


def rate_cap(cfg, h):
    """g_j (N,): max share of a coat of thickness >= h erodible in sub-step j (1 if h is None)."""
    if h is None:
        return np.ones(N)
    r = SE.rates_of(cfg); v = np.asarray(r["speeds"], float); c = np.asarray(r["chew"], float)
    tb = float(r["t_bite"])
    t0 = np.concatenate([[0.0], TS[:-1]])
    adv = np.max([v[m] * (Wnp(TS, c[m], tb) - Wnp(t0, c[m], tb)) for m in range(3)], 0)   # (N,)
    dmax_before = np.concatenate([[0.0], np.cumsum(adv)[:-1]])
    Dg = np.linspace(0, R - h, 400)
    ok = Dg[None, :] <= np.minimum(dmax_before, R - h)[:, None] + 1e-12
    ok[:, 0] = True
    num = vol(np.minimum(Dg[None, :] + adv[:, None], R)) - vol(Dg)[None, :]
    den = (vol(Dg + h) - vol(Dg))[None, :]
    ratio = np.where(ok, num / den, 0.0)
    # include the exact reachable endpoint D* = min(dmax, R - h) (ratio is checked on the grid and at D*)
    Ds = np.minimum(dmax_before, R - h)
    rs = (vol(np.minimum(Ds + adv, R)) - vol(Ds)) / (vol(Ds + h) - vol(Ds))
    return np.minimum(1.0, np.maximum(ratio.max(1), rs))


def clearance_matrix(lam):
    """A (NOUT, N): C at output k from release r_j (sub-step recursion C <- C e^{-lam dts} + r)."""
    e = (np.arange(NOUT) + 1) * SUB - 1
    lag = e[:, None] - np.arange(N)[None, :]
    return np.where(lag >= 0, np.exp(-lam * DTS * np.maximum(lag, 0)), 0.0)


def loss_ops(A, ct, kind):
    """B, y with objective ||B r - y||^2 (kind 'loss': curve_loss term of one aroma; 'f2': mean d^2)."""
    cumA = np.cumsum(A, 0) * DT; cumt = np.cumsum(ct) * DT
    if kind == "loss":
        sc = cumt.max() + 1e-9; sp = ct.max() + 1e-9
        B = np.vstack([cumA / sc, np.sqrt(0.5) * A / sp]) / np.sqrt(NOUT)
        y = np.concatenate([cumt / sc, np.sqrt(0.5) * ct / sp]) / np.sqrt(NOUT)
    else:
        B = 100 * cumA[SEL5] / cumt[-1] / np.sqrt(len(SEL5)); y = 100 * cumt[SEL5] / cumt[-1] / np.sqrt(len(SEL5))
    return B, y


def lmo(grad, u, b):
    """argmin_{0<=s<=u, sum s<=b} <grad, s>: fractional knapsack on the negative entries."""
    s = np.zeros_like(grad); idx = np.argsort(grad); rem = b
    for i in idx:
        if grad[i] >= 0 or rem <= 0:
            break
        take = min(u[i], rem); s[i] = take; rem -= take
    return s


def proj(z, u, b):
    x = np.clip(z, 0, u)
    if x.sum() <= b:
        return x
    lo, hi = 0.0, float(z.max())
    for _ in range(80):
        mu = 0.5 * (lo + hi)
        if np.clip(z - mu, 0, u).sum() > b:
            lo = mu
        else:
            hi = mu
    return np.clip(z - hi, 0, u)


def solve(B, y, u, b, iters=6000):
    """min ||B r - y||^2 over P; returns (r, f(r), certified LB)."""
    Lc = 2 * np.linalg.norm(B, 2) ** 2
    f = lambda r: float(np.sum((B @ r - y) ** 2))
    grad = lambda r: 2 * (B.T @ (B @ r - y))
    x = proj(np.full(len(u), b / len(u)), u, b); z = x.copy(); tk = 1.0
    best = (np.inf, None, -np.inf)
    for it in range(iters):
        gz = grad(z)
        xn = proj(z - gz / Lc, u, b)
        tn = 0.5 * (1 + np.sqrt(1 + 4 * tk * tk))
        z = xn + (tk - 1) / tn * (xn - x); x, tk = xn, tn
        if it % 200 == 199 or it == iters - 1:
            g = grad(x); fx = f(x)
            lb = fx + float(g @ (lmo(g, u, b) - x))
            if fx < best[0]:
                best = (fx, x.copy(), max(best[2], lb))
            else:
                best = (best[0], best[1], max(best[2], lb))
            if best[0] - best[2] < 1e-4 * best[0]:
                break
    return best[1], best[0], best[2]


def bound(tn, cfg, h, kind="loss", iters=6000, g=None):
    """Per-aroma results for target tn at eater cfg. Returns dict with ub (achieved relaxed value), lb
    (certified), r (N, 2). For kind 'f2' also f2 upper bounds (from the certified LB on mean d^2)."""
    import e30_lib as E30
    ct = np.asarray(E30.Ct_of(tn, cfg), float)
    A = clearance_matrix(float(cfg.lam))
    g = rate_cap(cfg, h) if g is None else g
    out = dict(lb=[], ub=[], r=[])
    for a in range(2):
        M = float(np.asarray(cfg.amounts)[a]) / V
        B, y = loss_ops(A, ct[:, a], kind)
        r, fu, fl = solve(B, y, M * g, M, iters)
        out["lb"].append(fl); out["ub"].append(fu); out["r"].append(r)
    if kind == "f2":
        out["f2_max"] = [50 * np.log10(100 / np.sqrt(1 + max(v, 0))) for v in out["lb"]]
    out["r"] = np.stack(out["r"], 1)
    return out


# ------------------------------------------------------------------ release of an actual design (for validation)
def design_release(th, mats, doses, cfg):
    """Per-sub-step release (N, 2) of a concentric design, the same arithmetic as shell_exact (float64)."""
    r = SE.rates_of(cfg); v = np.asarray(r["speeds"], float)[mats]; c = np.asarray(r["chew"], float)[mats]
    kap = np.asarray(r["kappa"], float)[mats]; tb = float(r["t_bite"])
    th = np.asarray(th, float); K = len(th)
    D = np.concatenate([[0.0], np.cumsum(th)]); D = np.minimum(D, R); D[-1] = R
    doses = np.asarray(doses, float); doses = doses / (doses.sum(0, keepdims=True) + 1e-12) * np.asarray(cfg.amounts)[None]
    T_in = np.zeros(K); T = 0.0
    from scipy.optimize import brentq
    for k in range(K):
        T_in[k] = T
        u = Wnp(T, c[k], tb) + (D[k + 1] - D[k]) / v[k]
        hi = max(u / min(1.0, c[k]), u) + 1e-9
        T = brentq(lambda s: Wnp(s, c[k], tb) - u, 0.0, hi + 1.0, xtol=1e-12)
    rel = np.zeros((N, 2))
    for k in range(K):
        prog = v[k] * (Wnp(TS, c[k], tb) - Wnp(T_in[k], c[k], tb))
        d = np.clip(D[k] + np.where(TS > T_in[k], prog, 0.0), D[k], D[k + 1])
        share = (vol(d) - vol(D[k])) / (vol(D[k + 1]) - vol(D[k]) + 1e-15)
        rel += np.diff(np.concatenate([[0.0], share]))[:, None] * (doses[k] * kap[k])[None] / V
    return rel
