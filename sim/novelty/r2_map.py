"""R2-5: timing map. Which sequential-type schedules can a concentric capsule meet?

Input -> output: grid of targets (lime peak tL in 2-10 s, sigma 2 s; lavender peak tL + delay, delay 2-30 s,
sigma 4 s; built like targets/sequential.json, one point per second, curves from optimize.target_curves at the
nominal eater), plus the proposal's target (lime onset 5 s, lavender onset 20 s; onset = 10% of peak, so
peak = onset + 2.146 sigma) and the project's sequential target ->
 (a) certified upper bound on f2 per aroma for ANY concentric capsule (round-1 relaxation, coats >= 0.3 mm),
     LB on mean squared cumulative difference by the FCFW dual, f2_max = 50 log10(100 / sqrt(1 + LB));
 (b) an actual design: relax-and-round over all 3^5 material sequences + exact-gradient polish (K 5), and its
     exact f2.
Usage: python novelty/r2_map.py CHUNK NCHUNK  ->  runs/v2/novelty/r2_map_{chunk}.json"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import r2_round as RR, bnb, bound as Bd, optimize as O, e32_lib as L

chunk, nch = int(sys.argv[1]), int(sys.argv[2])
BASE = Bd.BASE
TL = np.linspace(2, 10, 15); DL = np.linspace(2, 30, 15)
Z10 = np.sqrt(2 * np.log(10))
pts = [(float(a), float(b), "grid") for a in TL for b in DL]
pts += [(5 + 2 * Z10, (20 + 4 * Z10) - (5 + 2 * Z10), "proposal"), (5.0, 15.0, "sequential")]


def spec(tl, dl):
    t = np.arange(0, 61, 1.0)
    g = lambda p, s: np.round(np.exp(-0.5 * ((t - p) / s) ** 2), 4)
    return {"lime": np.stack([t, g(tl, 2.0)], 1).tolist(), "lavender": np.stack([t, g(tl + dl, 4.0)], 1).tolist()}


def f2_bound(ct):
    A = Bd.clearance_matrix(float(BASE.lam)); out = []
    for a in range(2):
        M = float(np.asarray(BASE.amounts)[a]) / Bd.V
        Bm, y = Bd.loss_ops(A, ct[:, a], "f2"); Bm = Bm * M
        ub, K, d, _ = bnb.build([], BASE, a, RR.G_CAP)
        _, lb, _ = bnb.fcfw(Bm, y, ub, K, d, iters=200, tol=1e-4)
        out.append(float(50 * np.log10(100 / np.sqrt(1 + max(lb, 0.0)))))
    return out


rows = []; t0 = time.time()
for i in range(chunk, len(pts), nch):
    tl, dl, kind = pts[i]
    ct = np.asarray(O.target_curves(spec(tl, dl), BASE, L.T_AX), float)
    fb = f2_bound(ct)
    res = RR.design(ct, 5, polish_top=3)
    C, m = RR.curves_of(res["polished"]["th"], res["polished"]["mats"], ct)
    f2 = [float(x) for x in L.f2_np(C, ct)]
    rows.append(dict(i=i, tL=tl, delay=dl, kind=kind, f2_bound=fb, f2_design=f2, loss=res["polished"]["loss"],
                     th=res["polished"]["th"], mats=res["polished"]["mats"], doses=m.tolist(),
                     certified_impossible=bool(min(fb) < 50), achieved_pass=bool(min(f2) >= 50)))
    print(i, kind, round(tl, 2), round(dl, 2), [round(x, 1) for x in fb], [round(x, 1) for x in f2],
          f"{time.time() - t0:.0f}s", flush=True)
json.dump(rows, open(f"runs/v2/novelty/r2_map_{chunk}.json", "w"), indent=1)
