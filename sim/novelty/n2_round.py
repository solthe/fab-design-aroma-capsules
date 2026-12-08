"""N2: relax-and-round, search-free inverse design (nominal eater). Run from fab/sim after n1_check.py.

Input -> output: target -> relaxed optimal release r (N, 2) from N1 (speed-limited, h 0.3; saved as
runs/v2/novelty/n1_r_*.npy) -> all-gelatin front d(t) (closed form, the fastest material at the nominal eater,
so time <-> depth is one-to-one) -> per depth bin (0.05 mm) sufficient statistics -> dynamic programming:
optimal K-segment piecewise-constant concentration in depth (segments >= 0.3 mm), L2 error in per-sub-step
release -> thicknesses -> exact dose QP (e32_lib) -> exact loss and f2. Also a "material swap" step: the same
thicknesses with each coat's material chosen greedily (3K exact QP solves, still no sampling).
Output: runs/v2/novelty/n2_round.json"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp

import bound as Bd, shell_exact as SE, e32_lib as L, e30_lib as E30, robust as RB

OUT = "runs/v2/novelty"
TG = ["sequential", "lavender_first", "burst_then_sustain", "alternating"]
SH = dict(sequential="seq", lavender_first="lav", burst_then_sustain="bur", alternating="alt")
SHG = dict(sequential="seq", lavender_first="lav", burst_then_sustain="bur", alternating="alt")
BASE = Bd.BASE; R = Bd.R
DZ, HMIN = 0.05, 0.3
NB = int(round(R / DZ)); MINB = int(round(HMIN / DZ))


def gel_front():
    r = SE.rates_of(BASE); v = float(r["speeds"][1]); c = float(r["chew"][1]); tb = float(r["t_bite"])
    return np.minimum(v * Bd.Wnp(Bd.TS, c, tb), R)


def dp_segments(r, K, w):
    d = gel_front(); d0 = np.concatenate([[0.0], d[:-1]])
    dV = Bd.vol(d) - Bd.vol(d0)
    b = np.minimum(((d0 + d) / 2 / DZ).astype(int), NB - 1)
    S2 = np.bincount(b, dV ** 2, NB)
    S1 = np.stack([np.bincount(b, r[:, a] * dV, NB) for a in range(2)], 1)
    S0 = np.stack([np.bincount(b, r[:, a] ** 2, NB) for a in range(2)], 1)
    c2, c1, c0 = [np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, 0)]) for x in (S2, S1, S0)]

    def err(p, q):
        s2 = c2[q] - c2[p]; s1 = c1[q] - c1[p]; s0 = c0[q] - c0[p]
        return float(np.sum(w * (s0 - np.where(s2 > 0, s1 ** 2 / np.maximum(s2, 1e-300), 0.0))))
    INF = np.inf
    E = np.full((K + 1, NB + 1), INF); P = np.zeros((K + 1, NB + 1), int); E[0, 0] = 0.0
    for k in range(1, K + 1):
        for q in range(k * MINB, NB + 1):
            best, arg = INF, -1
            for p in range((k - 1) * MINB, q - MINB + 1):
                if E[k - 1, p] < INF:
                    e = E[k - 1, p] + err(p, q)
                    if e < best:
                        best, arg = e, p
            E[k, q], P[k, q] = best, arg
    cuts = [NB]
    for k in range(K, 0, -1):
        cuts.append(P[k, cuts[-1]])
    cuts = cuts[::-1]
    return np.diff(np.array(cuts)) * DZ


def score(th, mats, tn):
    ct = E30.Ct_of(tn, BASE)
    G = SE.responses(jnp.asarray(th, jnp.float32), jnp.asarray(mats), BASE)
    m, _ = L.dose_qp(jnp.asarray(G)[None], jnp.asarray(ct, jnp.float32)[None], tuple(BASE.amounts), iters=3000)
    m = np.asarray(m)
    C = np.asarray(SE.curves(jnp.asarray(th, jnp.float32), jnp.asarray(mats), jnp.asarray(m, jnp.float32), BASE))
    return float(L.loss_np(C, ct)), [float(x) for x in L.f2_np(C, ct)], m


enum = {tn: json.load(open(f"runs/v2/e32/gap/{SHG[tn]}_K5.json"))["enum_best"] for tn in TG}
res = {}
for tn in TG:
    r = np.load(f"{OUT}/n1_r_{SH[tn]}.npy")
    w = 1.0 / (np.asarray(BASE.amounts) / Bd.V) ** 2
    row = {}
    for K in (4, 5, 6):
        t0 = time.time()
        th = dp_segments(r, K, w); mats = np.ones(K, int)
        l0, f0, _ = score(th, mats, tn)
        # greedy material pass, outermost first (3K exact QPs; no sampling)
        best = (l0, mats.copy())
        for k in range(K):
            for m_ in range(3):
                mm = best[1].copy(); mm[k] = m_
                l, _, _ = score(th, mm, tn)
                if l < best[0]:
                    best = (l, mm)
        l1, f1, m1 = score(th, best[1], tn)
        row[f"K{K}"] = dict(th=th.round(3).tolist(), gel_loss=l0, gel_f2=f0, swap_loss=l1, swap_f2=f1,
                            swap_mats=[SE.MATS[i] for i in best[1]], wall_s=time.time() - t0)
        print(tn, K, row[f"K{K}"], flush=True)
    row["enum_K5"] = enum[tn]
    row["ratio_gel_K5"] = row["K5"]["gel_loss"] / enum[tn]
    row["ratio_swap_K5"] = row["K5"]["swap_loss"] / enum[tn]
    res[tn] = row
json.dump(res, open(f"{OUT}/n2_round.json", "w"), indent=1)
print({tn: (round(v["ratio_gel_K5"], 3), round(v["ratio_swap_K5"], 3)) for tn, v in res.items()})
