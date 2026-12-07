"""E22: a jointly optimised size chart (Lloyd / k-medoids style), with an optional fixed "standard"
variant (the nominal 5-coat recipe).

E13 cut the gelatin-speed range into equal log bands and designed one variant per band. Here the bands
and the variants are optimised together on 64 training eaters (their own draws, never the test set):
  1. loss matrix: every training eater x every variant (simulated)
  2. bands: cut points on the MEASURED gelatin speed (10% error) that minimise the summed training loss,
     contiguous bands, any order of variants (exact dynamic program; empty bands allowed)
  3. redesign every learned variant on the eaters of its band (mean loss, at most 12 eaters), warm-started
     from E13's designs for the first round
  repeat 3 rounds; keep the round with the lowest training loss.
Judged on the fresh 256 eaters of E20 (seed 2027, measurement noise seed 2055), so it can be compared
with E13 B3/B4 there. Usage: python e22_lloyd.py TARGET SEED {lloyd3|lloyd3std}
"""
import itertools, json, os, sys, time
import numpy as np
import common as Cm, robust as RB, chance as CH
from e15_design_space import desc_to_params
from e20_fresh import N_TEST, TEST_SEED, SIG, f2_both
import optimize as O, jax.numpy as jnp

ROUNDS, NTRAIN, MAXD = 3, 64, 12


def bands_dp(vm, L):
    """vm (n,) measured speeds, L (n, B) losses. Returns (order, cuts, cost): variant order[k] serves the
    k-th contiguous band of sorted vm; cuts = B-1 thresholds."""
    o = np.argsort(vm); v, Ls = vm[o], L[o]; n, B = Ls.shape
    cs = np.vstack([np.zeros(B), np.cumsum(Ls, 0)])                  # prefix sums
    best = (np.inf, None, None)
    for perm in itertools.permutations(range(B)):
        # dp[k][i]: min cost of first i eaters with bands 0..k
        dp = np.full((B, n + 1), np.inf); arg = np.zeros((B, n + 1), int)
        dp[0] = cs[:, perm[0]]
        for k in range(1, B):
            c = cs[:, perm[k]]
            for i in range(n + 1):
                j = np.arange(i + 1); val = dp[k - 1][j] + c[i] - c[j]
                arg[k, i] = j[np.argmin(val)]; dp[k, i] = val.min()
        if dp[B - 1, n] < best[0]:
            ends = [n]
            for k in range(B - 1, 0, -1):
                ends.append(arg[k, ends[-1]])
            ends = ends[::-1]                                          # start index of bands 1..B-1, then n
            cuts = []
            for e in ends[:-1]:
                lo = v[e - 1] if e > 0 else v[0] - 1.0
                hi = v[e] if e < n else v[-1] + 1.0
                cuts.append(0.5 * (lo + hi))
            best = (dp[B - 1, n], perm, cuts)
    return best[1], best[2], best[0]


def which(vm, order, cuts):
    return order[int(np.searchsorted(cuts, vm, side="right"))]


def loss_matrix(params, tn, cfgs):
    L, F = RB.evaluate(params, tn, cfgs)
    return L.T, F.transpose(1, 0, 2)                                    # (n, B)


if __name__ == "__main__":
    tn, seed, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    t3 = tn[:3]; t0 = time.time()
    grid = Cm.Problem(tn).grid
    train = RB.sample_cfgs(NTRAIN, 3000 + seed)
    vtr = np.array([c.speeds[1] for c in train]) * np.exp(SIG * np.random.default_rng(3100 + seed).standard_normal(NTRAIN))
    descs = [d["design"] for d in json.load(open(f"runs/v2/e13_{t3}_B3_s{seed}.json"))["designs"]]
    fixed = [json.load(open(f"runs/v2/recipes/{tn}_K5.json"))["design"]] if mode == "lloyd3std" else []
    hist, best = [], None
    for r in range(ROUNDS + 1):
        allp = [desc_to_params(d, grid) for d in descs + fixed]
        L, _ = loss_matrix(allp, tn, train)
        order, cuts, cost = bands_dp(vtr, L)
        hist.append(dict(round=r, train_mean=float(cost / NTRAIN), cuts=[float(c) for c in cuts], order=list(order)))
        print(json.dumps(hist[-1]), round(time.time() - t0), flush=True)
        if best is None or cost < best[0]:
            best = (cost, [d for d in descs], order, cuts)
        if r == ROUNDS:
            break
        new = []
        for b in range(len(descs)):                                     # redesign learned variants only
            mine = [i for i in range(NTRAIN) if which(vtr[i], order, cuts) == b]
            if len(mine) < 2:
                new.append(descs[b]); continue
            sel = [train[i] for i in np.random.default_rng(r * 10 + b).permutation(mine)[:MAXD]]
            _, desc, _ = CH.design_shells(tn, "lossrobust", seed=seed, budget=1500, t_min=0.3, cfgs=sel)
            new.append(desc)
        descs = new
    _, descs, order, cuts = best
    allv = descs + fixed
    # fresh test (same eaters and calibration noise as E20)
    test = RB.sample_cfgs(N_TEST, TEST_SEED)
    vte = np.array([c.speeds[1] for c in test]) * np.exp(SIG * np.random.default_rng(2055).standard_normal(N_TEST))
    allp = [desc_to_params(d, grid) for d in allv]
    Lt, PA, PF = np.zeros(N_TEST), np.zeros(N_TEST, bool), np.zeros(N_TEST, bool)
    for j, c in enumerate(test):
        pr = Cm.Problem(tn, c); b = which(vte[j], order, cuts)
        C = np.asarray(pr.sim_j(allp[b])["C"])
        Lt[j] = float(O.curve_loss(jnp.asarray(C), pr.Ct, pr.dt))
        fa, ff = f2_both(C, np.asarray(pr.Ct), pr.t, pr.dt)
        PA[j], PF[j] = fa.min() >= 50, ff.min() >= 50
    rec = dict(target=tn, seed=seed, mode=mode, history=hist, cuts=[float(c) for c in cuts], order=list(map(int, order)),
               test_p50=float(np.median(Lt)), test_p90=float(np.percentile(Lt, 90)), pass_all=float(PA.mean()),
               pass_fda=float(PF.mean()), share_per_variant=np.bincount([which(v, order, cuts) for v in vte], minlength=len(allv)).tolist(),
               designs=allv, test_losses=Lt.tolist(), wall_s=time.time() - t0)
    os.makedirs("runs/v2/e22", exist_ok=True)
    json.dump(rec, open(f"runs/v2/e22/{t3}_{mode}_s{seed}.json", "w"), indent=1)
    print(json.dumps({k: rec[k] for k in ("target", "seed", "mode", "test_p50", "test_p90", "pass_all", "pass_fda", "share_per_variant")}))
