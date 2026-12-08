"""E27b: co-design of the capsule and the bite-time policy (Lloyd-style alternation, as E22).

Training eaters: the same 8 draws per band that E13 used for the same seed (B = 1: the whole gelatin-speed
range; B = 3: three equal log bands). Each draw gets a measured (v_gel, lam) (10% error, seeds 3200/3300 +
seed) and an execution error z (seed 3400 + seed).
  round 0: start from E13's design (B1 or B3, same seed)
  repeat 3 times:
    policy step: each training draw bites at  t*(design, measured rates) x exp(0.15 z), where t* is the
                 nominal-model plug-in choice on the grid of E27a
    design step: redesign every variant on its draws with those bite times (CMA-ES over 6 coats at
                 0.3 mm, exact mean-loss dosing QP, budget 1500; e28_platform.run with j = 0)
  the design + policy pair with the lowest TRAINING loss (policy re-applied) is kept.
Judged on E20's 256 fresh eaters exactly as E27a (same calibration noise, same execution errors).
Usage: python e27b_codesign.py TARGET SEED B   -> runs/v2/e27/b_TAR_B{B}_s{SEED}.json
"""
import json, os, sys, time
import numpy as np, jax.numpy as jnp
import robust as RB, e13_sizes as E13, e11_measure as E11
from e15_design_space import desc_to_params
from e20_fresh import assign, N_TEST
import e27_sim as ES, e28_platform as P
from e27a_bite import fresh, policy_bite, score_full, EXEC_SIG

ROUNDS, S, BUDGET = 3, 8, 1500


def train_set(seed, B):
    lo, hi = RB.RANGES["v_gel"]; edges = np.exp(np.linspace(np.log(lo), np.log(hi), B + 1))
    TH, bands = [], []
    for b in range(B):
        d = E13.band_draws(edges[b], edges[b + 1], S, np.random.default_rng(1000 * seed + 10 * B + b))
        TH.append(np.array([ES.theta_of(E11.cfg_from(v)) for v in d]))
        bands.append(dict(band=[float(edges[b]), float(edges[b + 1])]))
    TH = np.array(TH)
    vm = TH[..., 1] * np.exp(0.1 * np.random.default_rng(3200 + seed).standard_normal(TH.shape[:2]))
    lm = TH[..., 8] * np.exp(0.1 * np.random.default_rng(3300 + seed).standard_normal(TH.shape[:2]))
    z = np.random.default_rng(3400 + seed).standard_normal(TH.shape[:2])
    return TH, vm, lm, z, bands


def with_policy(ps, descs, TH, vm, lm, z):
    """Bite times chosen by the policy for each variant's own draws; returns (TH with bites, train loss)."""
    THp = TH.copy(); Ls = []
    for b, d in enumerate(descs):
        p = desc_to_params(d, ps.grid)
        tb, _ = policy_bite(ps, p, vm[b], lm[b])
        THp[b, :, 9] = tb * np.exp(EXEC_SIG * z[b])
        Ls.append(np.asarray(ps.lossN(p, jnp.asarray(THp[b], jnp.float32))).mean())
    return THp, float(np.mean(Ls))


if __name__ == "__main__":
    tn, seed, B = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    budget = int(sys.argv[4]) if len(sys.argv) > 4 else BUDGET
    tag = sys.argv[5] if len(sys.argv) > 5 else ""
    t0 = time.time()
    ps = ES.PSim(tn)
    TH, vm, lm, z, bands = train_set(seed, B)
    descs = [d["design"] for d in json.load(open(f"runs/v2/e13_{tn[:3]}_B{B}_s{seed}.json"))["designs"]]
    xs = [None] * B; hist = []; best = None
    for r in range(ROUNDS + 1):
        THp, ltr = with_policy(ps, descs, TH, vm, lm, z)
        hist.append(dict(round=r, train_loss_policy=ltr, bites=THp[..., 9].round(2).tolist()))
        print(json.dumps(dict(round=r, train_loss_policy=round(ltr, 5))), round(time.time() - t0), flush=True)
        if best is None or ltr < best[0]:
            best = (ltr, list(descs), r)
        if r == ROUNDS:
            break
        new = []
        for b in range(B):
            ds, l, xs[b] = P.run(tn, seed + 10 * r, 0, budget, TH=THp[b:b + 1], x0=xs[b])
            new.append(ds[0]["design"])
        descs = new
    _, descs, rbest = best
    designs = [dict(**bands[b], design=descs[b]) for b in range(B)]
    # fresh eaters: policy and own bite
    test, THt, vg, lmt, zt = fresh()
    res = {k: dict(L=np.zeros(N_TEST), FA=np.zeros((N_TEST, 2)), FF=np.zeros((N_TEST, 2))) for k in ("pol", "own")}
    tch = np.zeros(N_TEST)
    groups = {}
    for i in range(N_TEST):
        groups.setdefault(json.dumps(assign(designs, vg[i], lmt[i]), sort_keys=True), []).append(i)
    for key, js in groups.items():
        p = desc_to_params(json.loads(key), ps.grid); js = np.array(js)
        tb, _ = policy_bite(ps, p, vg[js], lmt[js]); tch[js] = tb
        Tp = THt[js].copy(); Tp[:, 9] = tb * np.exp(EXEC_SIG * zt[js])
        for k, T_ in (("pol", Tp), ("own", THt[js])):
            l, fa, ff = score_full(ps, p, T_); res[k]["L"][js] = l; res[k]["FA"][js] = fa; res[k]["FF"][js] = ff
    rec = dict(target=tn, seed=seed, B=B, budget=budget, history=hist, best_round=rbest, designs=designs, t_choice=tch.tolist(),
               wall_s=time.time() - t0)
    for k, v in res.items():
        rec[k] = dict(p50=float(np.median(v["L"])), p90=float(np.percentile(v["L"], 90)), pass_all=float((v["FA"].min(1) >= 50).mean()),
                      pass_fda=float((v["FF"].min(1) >= 50).mean()), L=v["L"].tolist(), f2_all=v["FA"].tolist(), f2_fda=v["FF"].tolist())
    os.makedirs("runs/v2/e27", exist_ok=True)
    json.dump(rec, open(f"runs/v2/e27/b_{tn[:3]}_B{B}_s{seed}{tag}.json", "w"), indent=1)
    print(json.dumps(dict(target=tn, seed=seed, B=B, best_round=rbest, **{f"{k}_{m}": round(rec[k][m], 4) for k in res for m in ("p50", "pass_all", "pass_fda")})), flush=True)
