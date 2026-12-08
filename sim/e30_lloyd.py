"""E30b (E22 redone): jointly optimised size charts (Lloyd-style bands + variants) on the EXACT solver.

Same procedure as e22_lloyd.py: 64 training eaters RB.sample_cfgs(64, 3000 + seed), measured gelatin speed
with 10% error (rng 3100 + seed); warm start from this run's exact E13 B3 designs (same seed); per round:
loss matrix (exact) -> exact DP for contiguous bands on the measured speed (e22_lloyd.bands_dp) -> redesign
every learned variant on <= 12 eaters of its band (rng r 10 + b; exact lossrobust, budget 1500, t_min 0.3);
3 rounds, keep the round with the lowest training loss. lloyd3std adds the new exact 5-coat recipe (best of the
10 core seeds) as a fixed 4th variant. The fresh-eater test is done by e30_fresh.py (product "E22 <mode>").
Usage: python e30_lloyd.py TARGET SEED {lloyd3|lloyd3std}  -> runs/v2/e30/eaters/e22_{t3}_{mode}_s{seed}.json"""
import json, sys, time
import numpy as np
import robust as RB, e30_lib as L
from e22_lloyd import bands_dp, which, ROUNDS, NTRAIN, MAXD
from e20_fresh import SIG
from e30_fresh import recipe_k5

if __name__ == "__main__":
    tn, seed, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    t3 = tn[:3]; t0 = time.time()
    import os
    out = f"runs/v2/e30/eaters/e22_{t3}_{mode}_s{seed}.json"
    try:                                       # several queues may share the job list: first one wins
        if os.path.exists(out): raise FileExistsError
        os.close(os.open(out + ".lock", os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        sys.exit(0)
    train = RB.sample_cfgs(NTRAIN, 3000 + seed)
    vtr = np.array([c.speeds[1] for c in train]) * np.exp(SIG * np.random.default_rng(3100 + seed).standard_normal(NTRAIN))
    descs = [d["design"] for d in json.load(open(f"runs/v2/e30/eaters/e13_{t3}_B3_s{seed}.json"))["designs"]]
    fixed = []
    if mode == "lloyd3std":
        best, n = recipe_k5(tn); fixed = [best["design"]]
    Rtr = L.stack_rates(train); Cts = np.stack([L.Ct_of(tn, c) for c in train])
    hist, best = [], None
    for r in range(ROUNDS + 1):
        Lm = np.stack([L.loss_np(L.curves_many(d, R=Rtr), Cts) for d in descs + fixed], 1)     # (n, B)
        order, cuts, cost = bands_dp(vtr, Lm)
        hist.append(dict(round=r, train_mean=float(cost / NTRAIN), cuts=[float(c) for c in cuts], order=list(map(int, order))))
        print(json.dumps(hist[-1]), round(time.time() - t0), flush=True)
        if best is None or cost < best[0]:
            best = (cost, [d for d in descs], order, cuts)
        if r == ROUNDS:
            break
        new = []
        for b in range(len(descs)):
            mine = [i for i in range(NTRAIN) if which(vtr[i], order, cuts) == b]
            if len(mine) < 2:
                new.append(descs[b]); continue
            sel = [train[i] for i in np.random.default_rng(r * 10 + b).permutation(mine)[:MAXD]]
            desc, _ = L.design_shells(tn, "lossrobust", seed=seed, budget=1500, t_min=0.3, cfgs=sel)
            new.append(desc)
        descs = new
    _, descs, order, cuts = best
    rec = dict(target=tn, seed=seed, mode=mode, solver="exact", history=hist, cuts=[float(c) for c in cuts],
               order=list(map(int, order)), designs=descs + fixed, wall_s=time.time() - t0)
    json.dump(rec, open(f"runs/v2/e30/eaters/e22_{t3}_{mode}_s{seed}.json", "w"), indent=1)
