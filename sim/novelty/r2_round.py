"""R2-2 / R2-3: fast relax-and-round over material sequences, then an exact-gradient polish.

Input -> output: target curves Ct (T, 2) at the nominal eater, K ->
 1. relaxed optimal release r (N, 2): round-1 relaxation (h 0.3), solved by fully corrective Frank-Wolfe;
 2. for every material sequence (3^K): front d(t) of that sequence (closed form), release -> depth bins
    (0.05 mm), dynamic programme for the K-segment piecewise-constant fit (segments >= 0.3 mm), two fixed-point
    passes (front recomputed with the new thicknesses);
 3. all sequences scored at once: exact responses (e32_lib, float64, vmapped) + exact dose QP (vmapped FISTA);
 4. the best 5 sequences polished by L-BFGS-B on the thickness logits with exact gradients (Danskin for the QP),
    as in e32_gap.py.
Output: dict with the rounded and polished designs, losses, f2 and wall times (compile time reported apart)."""
import sys, os, json, time, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from scipy.optimize import minimize
import bound as Bd, bnb, e32_lib as L, optimize as O

BASE = Bd.BASE; R = Bd.R; TMIN = 0.3
DZ = 0.05; NB = int(round(R / DZ)); MINB = int(round(TMIN / DZ))
ER = {k: jnp.asarray(v) for k, v in L.eater_rates(BASE).items()}
E_NP = bnb.eater(BASE)
G_CAP = Bd.rate_cap(BASE, TMIN)


def relaxed(ct):
    A = Bd.clearance_matrix(float(BASE.lam)); out, lbs = [], []
    for a in range(2):
        M = float(np.asarray(BASE.amounts)[a]) / Bd.V
        Bm, y = Bd.loss_ops(A, ct[:, a], "loss"); Bm = Bm * M
        ub, K, d, Ln = bnb.build([], BASE, a, G_CAP)
        _, lb, _ = bnb.fcfw(Bm, y, ub, K, d, iters=200)
        out.append(bnb.fcfw.last_x[:Bd.N] * M); lbs.append(lb)
    return np.stack(out, 1), float(sum(lbs))


TF = np.linspace(0, 400, 400001)                                   # fine clock grid for inversion
WF = [bnb.W(TF, E_NP, m) for m in range(3)]
WS = [bnb.W(Bd.TS, E_NP, m) for m in range(3)]


def front(th, mats):
    """Front depth at the sub-step ends (N,) for a concentric design (exact clock, inverse by interpolation
    on a 0.001 s grid)."""
    D = np.concatenate([[0.0], np.cumsum(th)]); D = np.minimum(D, R); D[-1] = R
    d = np.zeros(Bd.N); T = 0.0
    for k in range(len(th)):
        m = mats[k]; v = E_NP["v"][m]
        WT = np.interp(T, TF, WF[m])
        prog = D[k] + v * (WS[m] - WT)
        d = np.where(Bd.TS > T, np.clip(prog, D[k], D[k + 1]), d)
        if k < len(th) - 1:
            T = float(np.interp(WT + (D[k + 1] - D[k]) / v, WF[m], TF))
            if T >= Bd.TS[-1]:
                break
    return d


def dp(r, d, K, w):
    d0 = np.concatenate([[0.0], d[:-1]]); dV = bnb.vol(d) - bnb.vol(d0)
    b = np.minimum(((d0 + d) / 2 / DZ).astype(int), NB - 1)
    S2 = np.bincount(b, dV ** 2, NB)
    S1 = np.stack([np.bincount(b, r[:, a] * dV, NB) for a in range(2)], 1)
    S0 = np.stack([np.bincount(b, r[:, a] ** 2, NB) for a in range(2)], 1)
    c2, c1, c0 = [np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, 0)]) for x in (S2, S1, S0)]
    s2 = c2[None, :] - c2[:, None]; s1 = c1[None, :, :] - c1[:, None, :]; s0 = c0[None, :, :] - c0[:, None, :]
    err = np.sum(w * (s0 - np.where(s2[..., None] > 0, s1 ** 2 / np.maximum(s2[..., None], 1e-300), 0.0)), -1)
    p_idx = np.arange(NB + 1)
    ok = (p_idx[None, :] - p_idx[:, None]) >= MINB                       # err[p, q], q - p >= MINB
    err = np.where(ok, err, np.inf)
    E = np.full(NB + 1, np.inf); E[0] = 0.0; P = []
    for k in range(K):
        tot = E[:, None] + err                                            # (p, q)
        if k == K - 1:
            tot = np.where(p_idx[None, :] == NB, tot, np.inf)
        arg = np.argmin(tot, 0); E = tot[arg, p_idx]; P.append(arg)
    cuts = [NB]
    for k in range(K - 1, -1, -1):
        cuts.append(P[k][cuts[-1]])
    cuts = np.array(cuts[::-1])
    if not np.isfinite(E[NB]) or cuts[0] != 0:
        return None
    return np.diff(cuts) * DZ


def make_scorer(K):
    def score(th, mats, Ct):
        G = L.G_mats(th, mats, ER)
        m, _ = L.dose_qp(G[None], Ct[None], tuple(BASE.amounts), iters=1500)
        C = jnp.einsum("kta,ka->ta", G, m)
        return O.curve_loss(C, Ct, L.DT), m
    vs = jax.jit(jax.vmap(score, in_axes=(0, 0, None)))

    def lz(z, mats, Ct):
        th = L.depths_from_logits(z, K, R, TMIN)
        G = L.G_mats(th, mats, ER)
        m, _ = L.dose_qp(jax.lax.stop_gradient(G)[None], Ct[None], tuple(BASE.amounts), iters=1500)
        return O.curve_loss(jnp.einsum("kta,ka->ta", G, jax.lax.stop_gradient(m)), Ct, L.DT)
    vg = jax.jit(jax.value_and_grad(lz))
    return vs, vg


def z_of_th(th, K):
    frac = np.clip((np.asarray(th) - TMIN) / (R - K * TMIN), 1e-7, None)
    return np.clip(np.log(frac[:-1]) - np.log(frac[-1]), -9, 9)


_SC = {}


def design(ct, K, r=None, polish_top=5, maxiter=150):
    t0 = time.time()
    if r is None:
        r, _ = relaxed(ct)
    t_relax = time.time() - t0
    w = 1.0 / (np.asarray(BASE.amounts) / Bd.V) ** 2
    t1 = time.time()
    seqs = list(itertools.product(range(3), repeat=K))
    th_gel = dp(r, front(np.full(K, R / K), np.ones(K, int)), K, w)
    TH, MS = [], []
    for sq in seqs:
        sq = np.array(sq); th = th_gel
        for _ in range(2):
            th2 = dp(r, front(th, sq), K, w)
            if th2 is None:
                break
            th = th2
        TH.append(th); MS.append(sq)
    TH = np.array(TH); MS = np.array(MS)
    t_dp = time.time() - t1
    if K not in _SC:
        _SC[K] = make_scorer(K)
    vs, vg = _SC[K]; Ctj = jnp.asarray(ct)
    t2 = time.time()
    losses = np.asarray(vs(jnp.asarray(TH), jnp.asarray(MS), Ctj)[0])
    t_score = time.time() - t2
    order = np.argsort(losses)
    best = dict(loss=float(losses[order[0]]), th=TH[order[0]].tolist(), mats=MS[order[0]].tolist())
    t3 = time.time(); pol = []
    for i in order[:polish_top]:
        mats = jnp.asarray(MS[i])
        f = lambda z: tuple(np.asarray(a_, np.float64) for a_ in vg(jnp.asarray(z), mats, Ctj))
        res = minimize(f, z_of_th(TH[i], K), jac=True, method="L-BFGS-B", bounds=[(-9, 9)] * (K - 1),
                       options=dict(maxiter=maxiter, ftol=1e-12, gtol=1e-9))
        thp = np.asarray(L.depths_from_logits(jnp.asarray(res.x), K, R, TMIN))
        pol.append(dict(loss=float(res.fun), th=thp.tolist(), mats=MS[i].tolist(), start=float(losses[i])))
    pol.sort(key=lambda p: p["loss"])
    return dict(K=K, rounded=best, polished=pol[0] if pol else None, n_seq=len(seqs),
                t_relax=t_relax, t_dp=t_dp, t_score=t_score, t_polish=time.time() - t3)


def curves_of(th, mats, ct):
    Ct = jnp.asarray(ct)
    G = L.G_mats(jnp.asarray(th), jnp.asarray(mats), ER)
    m, _ = L.dose_qp(G[None], Ct[None], tuple(BASE.amounts), iters=3000)
    return np.asarray(jnp.einsum("kta,ka->ta", G, m)), np.asarray(m)


if __name__ == "__main__":
    import e30_lib as E30
    TG = ["sequential", "lavender_first", "burst_then_sustain", "alternating"]
    SH = dict(sequential="seq", lavender_first="lav", burst_then_sustain="bur", alternating="alt")
    tn = sys.argv[1]
    ct = np.asarray(E30.Ct_of(tn, BASE), float)
    r, lb = relaxed(ct)
    res = dict(target=tn, LB_r1=lb, runs=[])
    for K in (3, 4, 5, 6):
        design(ct, K, r=r, polish_top=1, maxiter=2)                     # compile
        out = design(ct, K, r=r)
        enum = json.load(open(f"runs/v2/e32/gap/{SH[tn]}_K{K}.json"))["enum_best"]
        out["enum_best"] = enum
        out["ratio_rounded"] = out["rounded"]["loss"] / enum
        out["ratio_polished"] = out["polished"]["loss"] / enum
        C, m = curves_of(out["polished"]["th"], out["polished"]["mats"], ct)
        out["polished"]["f2"] = [float(x) for x in L.f2_np(C, ct)]
        out["polished"]["doses"] = m.tolist()
        res["runs"].append(out)
        print(tn, K, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()
                      if k not in ("rounded", "polished")}, "rounded", round(out["rounded"]["loss"], 5),
              "polished", round(out["polished"]["loss"], 5), out["polished"]["mats"], flush=True)
    json.dump(res, open(f"runs/v2/novelty/r2_round_{SH[tn]}.json", "w"), indent=1)
