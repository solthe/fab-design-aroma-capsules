"""R2-1: branch-and-bound lower bound with exact structure for the outer coats.

Node: a prefix of L outer coats, each with a material m_i and a thickness interval [lo_i, hi_i]
(hi_i may equal R for a coat that can run to the center). A design belongs to the node if its first L coats
have these materials and thicknesses in these intervals (any K >= L, anything deeper).

Why the node bound is valid (per aroma a, release r_j per solver sub-step, in units of M_a / V_mouth):
1. Entry time of coat i is increasing in every earlier thickness (fronts have positive speed), so it lies in
   [Ein_lo_i, Ein_hi_i] computed with all-lo and all-hi thicknesses; exit time >= Eout_lo_i (all-lo).
   For sub-steps j with t_{j-1} >= Ein_hi_i and t_j <= Eout_lo_i the front is surely inside coat i.
2. There, the front advances delta_j = v_i (W_i(t_j) - W_i(t_{j-1})) (independent of entry), at an end depth
   d_j in [Dlo_i + v_i (W_i(t_j) - W_i(Ein_hi_i)), Dhi_i + hi_i ... clipped], so the eroded volume
   dV_j = vol(d_j) - vol(d_j - delta_j) lies in [dVlo_j, dVhi_j] (dV decreases with depth).
   Coat i has uniform dose concentration, so r_j = c_ia * dV_j for one c_ia >= 0 (released concentration,
   fat retention included): c_ia dVlo_j <= r_j <= c_ia dVhi_j.
3. All other sub-steps: the round-1 cap 0 <= r_j <= g_j (bound.rate_cap, valid for any design).
4. Budgets: sum_j r_j <= 1 (kappa <= 1), and the prefix doses sum_i c_ia volmin_i / kappa_ia <= 1 where
   volmin_i is the smallest volume coat i can have in the node.
Every design in the node gives a feasible (r, c), so min loss over this convex set <= loss of every design.
The QP is solved approximately (Condat-Vu primal-dual); the bound is the Frank-Wolfe inequality
   f* >= f(x) + min_{s in P} grad f(x) . (s - x),
which holds for ANY x; the inner minimum is an LP solved exactly by HiGHS. So the reported value is a
certified lower bound whatever the accuracy of the QP solver."""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
import shell_exact as SE
import bound as Bd

R, N, TS, DTS = Bd.R, Bd.N, Bd.TS, Bd.DTS
T0 = np.concatenate([[0.0], TS[:-1]])


def eater(cfg):
    r = SE.rates_of(cfg)
    return dict(v=np.asarray(r["speeds"], float), c=np.asarray(r["chew"], float),
                kap=np.asarray(r["kappa"], float), tb=float(r["t_bite"]), lam=float(cfg.lam))


def W(t, e, m):
    return Bd.Wnp(t, e["c"][m], e["tb"])


def Winv(u, e, m):
    lo, hi = 0.0, 1e4
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if W(mid, e, m) > u:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def exit_time(T_in, m, w, e):
    return Winv(W(T_in, e, m) + w / e["v"][m], e, m)


def vol(x):
    return R ** 3 - (R - np.clip(x, 0, R)) ** 3


def node_structure(prefix, e):
    """prefix: list of (m, lo, hi). Returns per-coat info and, per sub-step, which prefix coats can hold the
    front and whether the front can already be past the prefix."""
    coats = []
    Elo, Ehi, Dlo, Dhi = 0.0, 0.0, 0.0, 0.0
    for (m, lo, hi) in prefix:
        hi_eff = min(hi, R - Dlo)
        Eout_lo = exit_time(Elo, m, lo, e)
        Eout_hi = exit_time(Ehi, m, hi_eff, e) if Dhi + hi_eff < R - 1e-12 else 1e9
        v = e["v"][m]
        delta = v * (W(TS, e, m) - W(T0, e, m))                           # advance if inside coat m all sub-step
        sure = (T0 >= Ehi) & (TS <= Eout_lo)
        d_sh = np.clip(Dlo + v * (W(TS, e, m) - W(Ehi, e, m)), 0, R)
        d_dp = np.clip(Dhi + v * (W(TS, e, m) - W(Elo, e, m)), 0, min(R, Dhi + hi_eff))
        dVhi_s = vol(d_sh) - vol(d_sh - delta)
        dVlo_s = np.maximum(np.minimum(vol(d_dp) - vol(d_dp - delta), dVhi_s), 0.0)
        dVmax = vol(min(Dlo + 0.0, R) + delta) - vol(Dlo)                  # any position in the coat
        dVmax = np.maximum(dVmax, dVhi_s)
        possible = (TS > Elo) & (T0 < Eout_hi)
        volmin = max(vol(min(Dhi + lo, R)) - vol(Dhi), 0.0)
        coats.append(dict(m=m, sure=sure, possible=possible, lo=dVlo_s, hi=dVhi_s, mx=dVmax, volmin=volmin))
        Elo, Ehi = Eout_lo, min(Eout_hi, 1e9)
        Dlo, Dhi = Dlo + lo, min(Dhi + hi_eff, R)
    beyond = TS > Elo if prefix else np.ones(N, bool)                     # front may be past the prefix
    if prefix and Dlo >= R - 1e-12:
        beyond = np.zeros(N, bool)
    return coats, beyond


def build(prefix, cfg, a, g):
    """Variables x = [r (N), c (L)] for aroma a. Returns bounds and sparse inequality K x <= d."""
    e = eater(cfg); coats, beyond = node_structure(prefix, e)
    L = len(coats); nv = N + L
    ub = np.full(nv, np.inf); ub[:N] = np.minimum(g, 1.0)
    rows, cols, vals, d = [], [], [], []
    k = 0
    anysure = np.zeros(N, bool)
    for i, c in enumerate(coats):
        for j in np.where(c["sure"])[0]:
            anysure[j] = True
            rows += [k, k]; cols += [N + i, j]; vals += [c["lo"][j], -1.0]; d.append(0.0); k += 1
            rows += [k, k]; cols += [j, N + i]; vals += [1.0, -c["hi"][j]]; d.append(0.0); k += 1
    for j in np.where(~anysure & ~beyond)[0]:                             # transition sub-steps inside prefix
        rows.append(k); cols.append(j); vals.append(1.0)
        for i, c in enumerate(coats):
            if c["possible"][j]:
                rows.append(k); cols.append(N + i); vals.append(-c["mx"][j])
        d.append(0.0); k += 1
    rows += [k] * N; cols += list(range(N)); vals += [1.0] * N; d.append(1.0); k += 1
    if L:
        for i, c in enumerate(coats):
            rows.append(k); cols.append(N + i); vals.append(c["volmin"] / max(e["kap"][c["m"], a], 1e-9))
        d.append(1.0); k += 1
    K = sp.csr_matrix((vals, (rows, cols)), shape=(k, nv))
    for i, c in enumerate(coats):
        # r_j = c dV_j <= 1 and dV_j >= lo_j on sure sub-steps, so c <= 1 / max(lo) (an earlier version used
        # max(hi), which is not valid; found by the R2-4 stress test and fixed before the final runs)
        lo_max = c["lo"][c["sure"]].max() if c["sure"].any() else 0.0
        cmax = 1.0 / lo_max if lo_max > 1e-12 else np.inf
        if c["volmin"] > 0:
            cmax = min(cmax, max(e["kap"][c["m"], a], 1e-9) / c["volmin"])
        ub[N + i] = cmax if np.isfinite(cmax) else 1e6
    return ub, K, np.asarray(d), L


def qp_bound(B, y, ub, K, d, L, iters=6000, x0=None):
    """min ||B r - y||^2 over {0 <= x <= ub, K x <= d}; returns (f(x), certified LB, x)."""
    nv = len(ub)
    Bx = sp.hstack([sp.csr_matrix(B), sp.csr_matrix((B.shape[0], L))]).tocsr() if L else sp.csr_matrix(B)
    f = lambda x: float(np.sum((Bx @ x - y) ** 2))
    grad = lambda x: 2 * (Bx.T @ (Bx @ x - y))
    Lf = 2 * np.linalg.norm(B, 2) ** 2
    nK = sp.linalg.norm(K) if K.nnz else 1.0
    # row-normalize K for conditioning
    rn = np.sqrt(np.asarray(K.multiply(K).sum(1)).ravel()) + 1e-12
    Kn = sp.diags(1 / rn) @ K; dn = d / rn
    nK = np.sqrt(sp.linalg.eigsh(Kn @ Kn.T, k=1, return_eigenvectors=False)[0]) if Kn.shape[0] > 1 else 1.0
    tau = 1.0 / (Lf / 2 + nK); sig = 1.0 / nK
    x = np.zeros(nv) if x0 is None else x0.copy(); yd = np.zeros(Kn.shape[0])
    for it in range(iters):
        xn = np.clip(x - tau * (grad(x) + Kn.T @ yd), 0, ub)
        yd = np.maximum(0.0, yd + sig * (Kn @ (2 * xn - x) - dn))
        x = xn
    gx = grad(x)
    bnds = [(0, u if np.isfinite(u) else None) for u in ub]
    lp = linprog(gx, A_ub=K, b_ub=d, bounds=bnds, method="highs")
    if lp.status != 0:
        return f(x), -np.inf, x
    lb = f(x) + float(gx @ (lp.x - x))
    # a few Frank-Wolfe steps with exact line search improve x (and the bound) cheaply
    best_lb = lb; s = lp.x
    for _ in range(30):
        dirn = s - x; Bd_ = Bx @ dirn
        den = float(Bd_ @ Bd_)
        if den <= 0:
            break
        gam = np.clip(-float(gx @ dirn) / (2 * den), 0, 1)
        x = x + gam * dirn; gx = grad(x)
        lp = linprog(gx, A_ub=K, b_ub=d, bounds=bnds, method="highs")
        if lp.status != 0:
            break
        s = lp.x; best_lb = max(best_lb, f(x) + float(gx @ (s - x)))
    return f(x), best_lb, x


def fcfw(B, y, ub, K, d, x0=None, iters=150, tol=1e-3, Zinit=None):
    """Fully corrective Frank-Wolfe in z = B x space, with the dual certificate at every step.
    Every iterate z_bar is a convex combination of LP vertices (feasible), so UB = ||z_bar - y||^2 >= f*;
    LB = -lam.y - |lam|^2/4 + min_{x in P} lam.B x with lam = 2 (z_bar - y) is the Lagrange dual (<= f*).
    Returns (UB, LB, Z) with the vertex images Z for warm starts."""
    from scipy.optimize import nnls
    nv = len(ub); L = nv - B.shape[1]
    Bx = sp.hstack([sp.csr_matrix(B), sp.csr_matrix((B.shape[0], L))]).tocsr() if L else sp.csr_matrix(B)
    bnds = [(0, u if np.isfinite(u) else None) for u in ub]
    def lmo(lam):
        lp = linprog(Bx.T @ lam, A_ub=K, b_ub=d, bounds=bnds, method="highs")
        if lp.status != 0 or lp.x is None:          # solver failure: no certificate from this step
            lp = linprog(Bx.T @ lam, A_ub=K, b_ub=d, bounds=bnds, method="highs-ipm")
        return lp.x
    Z = [] if Zinit is None else list(Zinit)
    S = []
    lam = -2 * y if x0 is None else 2 * (Bx @ x0 - y)
    best_lb, ub_v = -np.inf, np.inf
    for it in range(iters):
        s = lmo(lam)
        if s is None:
            fcfw.failures = getattr(fcfw, "failures", 0) + 1
            if not Z:
                fcfw.last_x = None
                return np.inf, -np.inf, Z
            break
        zs = Bx @ s
        best_lb = max(best_lb, float(-lam @ y - lam @ lam / 4 + lam @ zs))
        Z.append(zs); S.append(s)
        Zm = np.array(Z).T
        wgt = 1e3
        A = np.vstack([Zm, wgt * np.ones((1, Zm.shape[1]))]); bb = np.concatenate([y, [wgt]])
        w, _ = nnls(A, bb, maxiter=20 * Zm.shape[1] + 200); w = w / w.sum()
        zb = Zm @ w; ub_v = float(np.sum((zb - y) ** 2))
        xb = np.array(S).T @ w if len(S) == len(Z) else None
        keep = w > 1e-12; Z = [z for z, k_ in zip(Z, keep) if k_]
        if len(S) == len(keep):
            S = [q for q, k_ in zip(S, keep) if k_]
        lam = 2 * (zb - y)
        if ub_v - best_lb <= tol * ub_v:
            break
    fcfw.last_x = xb
    return ub_v, best_lb, Z


def relaxed_release(tn, cfg, g, kind="loss"):
    """Round-1 relaxation (empty prefix) solved by FCFW: returns (r (N, 2) in absolute units M/V, LB)."""
    import e30_lib as E30
    ct = np.asarray(E30.Ct_of(tn, cfg), float); A = Bd.clearance_matrix(float(cfg.lam))
    out, lbs = [], []
    for a in range(2):
        M = float(np.asarray(cfg.amounts)[a]) / Bd.V
        Bm, y = Bd.loss_ops(A, ct[:, a], kind); Bm = Bm * M
        ub, K, d, L = build([], cfg, a, g)
        _, lb, _ = fcfw(Bm, y, ub, K, d, iters=200)
        out.append(fcfw.last_x[:N] * M); lbs.append(lb)
    return np.stack(out, 1), lbs


def node_bound(prefix, tn, cfg, g, kind="loss", iters=6000, method="fcfw", fw_iters=150):
    import e30_lib as E30
    ct = np.asarray(E30.Ct_of(tn, cfg), float)
    A = Bd.clearance_matrix(float(cfg.lam))
    tot_lb, tot_f = 0.0, 0.0; per = []
    for a in range(2):
        M = float(np.asarray(cfg.amounts)[a]) / Bd.V
        Bm, y = Bd.loss_ops(A, ct[:, a], kind)
        Bm = Bm * M                                  # r in units of M/V
        ub, K, d, L = build(prefix, cfg, a, g)
        if method == "fcfw":
            fx, lb, _ = fcfw(Bm, y, ub, K, d, iters=fw_iters)
        else:
            fx, lb, _ = qp_bound(Bm, y, ub, K, d, L, iters)
        per.append((fx, lb)); tot_lb += lb; tot_f += fx
    return tot_lb, tot_f, per
