"""E11: measure what matters, in a virtual lab (closed loop: measure -> narrow -> redesign -> test).

A hidden 'true' eater/material parameter vector theta* is drawn from the literature ranges. One lab
experiment measures one parameter with 10% log-normal error (sigma_log = 0.1), e.g. a disc dissolved in
artificial saliva for a sucking speed, or a headspace decay for clearance. After k experiments the
uncertainty of measured parameters shrinks to measured value x exp(N(0, 0.1)) (clipped to the range),
the rest stay at the literature range. We redesign with the robust mean-loss method (chance.py kind lossrobust, the best of E9; S = 8 draws
from this narrowed uncertainty) and test the design AT the hidden truth: loss and f2 pass.
Policies: 'sensitivity' measures the k parameters with the largest first-order index from E10;
'random' measures k random parameters. k = 0 (literature only) and k = 10 (everything) bracket them.
"""
import argparse, dataclasses, json, time
import numpy as np
import common as Cm, robust as RB, chance as CH, e10_sensitivity as E10

SIG = 0.1
KEYS = E10.KEYS


def cfg_from(v):
    base = Cm.lit_fast()
    return dataclasses.replace(base, speeds=tuple(v[0:3]), chew=tuple(v[3:6]),
                               kappa=((1.0, 1.0), (1.0, 1.0), (v[6], v[7])), lam=v[8], t_bite=v[9])


def posterior_draws(measured, S, rng):
    """measured: {index: measured value}. Returns S parameter vectors."""
    lo = np.log([RB.RANGES[k][0] for k in KEYS]); hi = np.log([RB.RANGES[k][1] for k in KEYS])
    out = []
    for _ in range(S):
        x = rng.uniform(lo, hi)
        for i, val in measured.items():
            x[i] = np.clip(np.log(val) + SIG * rng.standard_normal(), lo[i], hi[i])
        out.append(np.exp(x))
    return out


def run(target, truth_id, ks, budget, t_min):
    rng_t = np.random.default_rng(9000 + truth_id)
    lo = np.log([RB.RANGES[k][0] for k in KEYS]); hi = np.log([RB.RANGES[k][1] for k in KEYS])
    truth = np.exp(rng_t.uniform(lo, hi))
    meas = truth * np.exp(SIG * rng_t.standard_normal(len(KEYS)))     # what each experiment would read
    sens = json.load(open("runs/v2/e10_sensitivity.json"))[target]["S"]
    order_sens = sorted(range(len(KEYS)), key=lambda i: -sens[KEYS[i]][0])
    order_rand = list(rng_t.permutation(len(KEYS)))
    cfg_true = cfg_from(truth)
    rows = []
    plans = [("none", 0)] + [(pol, k) for k in ks for pol in ("sensitivity", "random")] + [("all", len(KEYS))]
    for pol, k in plans:
        order = order_sens if pol in ("sensitivity", "all", "none") else order_rand
        measured = {i: meas[i] for i in order[:k]}
        draws = posterior_draws(measured, 8, np.random.default_rng(100 * truth_id + k))
        t0 = time.time()
        p, desc, jt = CH.design_shells(target, "lossrobust", seed=truth_id, budget=budget, t_min=t_min,
                                       cfgs=[cfg_from(v) for v in draws])
        L, F = RB.evaluate([p], target, [cfg_true])
        rec = dict(target=target, truth=truth_id, policy=pol, k=k, measured=[KEYS[i] for i in order[:k]],
                   loss_at_truth=float(L[0, 0]), f2_at_truth=F[0, 0].tolist(), passed=bool((F[0, 0] >= 50).all()),
                   wall_s=time.time() - t0, design=desc)
        rows.append(rec)
        print(json.dumps({k_: v for k_, v in rec.items() if k_ != "design"}), flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="sequential")
    ap.add_argument("--truths", nargs="+", type=int, default=list(range(8)))
    ap.add_argument("--ks", nargs="+", type=int, default=[2, 4])
    ap.add_argument("--budget", type=int, default=800)
    ap.add_argument("--tmin", type=float, default=0.3)
    a = ap.parse_args()
    res = []
    for tid in a.truths:
        res += run(a.target, tid, a.ks, a.budget, a.tmin)
        json.dump(res, open(f"runs/v2/e11_{a.target[:3]}_{'_'.join(map(str, a.truths))}.json", "w"), indent=1)
