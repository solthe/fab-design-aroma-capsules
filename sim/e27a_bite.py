"""E27a: the bite time as a personalised control input, on FROZEN products (no redesign).

Eaters, calibration noise and products as E20 (256 fresh eaters, seed 2027; measured v_gel / lam with
10% log-normal error, seeds 2055 / 2056; variant assigned with e20_fresh.assign).
Policy (plug-in, feedforward): simulate the NOMINAL model (all rates at lit_fast values except the
MEASURED v_gel and lam) for the eater's variant at every bite time of GRID and choose the lowest loss.
The eater then bites at t_chosen * exp(0.15 N(0,1)) (execution error, seed 2057, one draw per eater,
shared by all products so comparisons are paired). Scored at the TRUE parameters.
Also stored: the eater's own bite (= E20, used as the paired baseline and as a reproduction check)
and the true-parameter loss at every grid bite (oracle ceiling; fixed-bite controls).
Usage: python e27a_bite.py TARGET CHUNK NCHUNK  -> runs/v2/e27/a_TAR_CHUNK.json
"""
import json, os, sys, time
import numpy as np, jax.numpy as jnp
import robust as RB
from e15_design_space import desc_to_params
from e20_fresh import N_TEST, TEST_SEED, SIG, f2_both, products, assign
import e27_sim as ES

GRID = np.array([1.5, 3, 5, 7.5, 10, 15, 20, 25], float)
EXEC_SIG, EXEC_SEED, BATCH = 0.15, 2057, 32
KEEP = ("recipe K5 (nominal)", "E13 B1", "E13 B3", "E13 B3x2")


def fresh():
    test = RB.sample_cfgs(N_TEST, TEST_SEED)
    vg = np.array([c.speeds[1] for c in test]) * np.exp(SIG * np.random.default_rng(2055).standard_normal(N_TEST))
    lm = np.array([c.lam for c in test]) * np.exp(SIG * np.random.default_rng(2056).standard_normal(N_TEST))
    z = np.random.default_rng(EXEC_SEED).standard_normal(N_TEST)
    TH = np.array([ES.theta_of(c) for c in test])
    return test, TH, vg, lm, z


def batched(fn, p, TH):
    """Apply a vmapped scorer in fixed-size batches (one compile)."""
    n = len(TH); pad = (-n) % BATCH
    X = np.concatenate([TH, np.repeat(TH[-1:], pad, 0)]) if pad else TH
    outs = [fn(p, jnp.asarray(X[i:i + BATCH], jnp.float32)) for i in range(0, len(X), BATCH)]
    if isinstance(outs[0], tuple):
        return tuple(np.concatenate([np.asarray(o[k]) for o in outs])[:n] for k in range(len(outs[0])))
    return np.concatenate([np.asarray(o) for o in outs])[:n]


def score_full(ps, p, TH):
    L, f2, C = batched(ps.scoreN, p, TH)
    FA, FF = [], []
    for k in range(len(TH)):
        fa, ff = f2_both(C[k], ps.ct(TH[k]), ps.t, ps.dto)
        FA.append(fa.tolist()); FF.append(ff.tolist())
    return L, np.array(FA), np.array(FF)


def policy_bite(ps, p, vg_m, lam_m):
    """Nominal-model plug-in policy for a set of eaters: returns (chosen grid bite, nominal losses)."""
    n = len(vg_m)
    TH = np.repeat(ES.NOM[None], n * len(GRID), 0)
    TH[:, 1] = np.repeat(vg_m, len(GRID)); TH[:, 8] = np.repeat(lam_m, len(GRID)); TH[:, 9] = np.tile(GRID, n)
    Ln = batched(ps.lossN, p, TH).reshape(n, len(GRID))
    return GRID[np.argmin(Ln, 1)], Ln


if __name__ == "__main__":
    tn, ch, nch = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    t0 = time.time()
    test, TH, vg, lm, z = fresh()
    ps = ES.PSim(tn)
    P = {k: v for k, v in products(tn).items() if k in KEEP}
    idx = np.arange(ch, N_TEST, nch)
    out = {}
    for name, vs in P.items():
        out[name] = []
        for v in vs:
            rec = dict(seed=v.get("seed"), eaters={})
            groups = {}
            for j in idx:
                desc = v["design"] if v["kind"] == "single" else assign(v["designs"], vg[j], lm[j])
                groups.setdefault(json.dumps(desc, sort_keys=True), []).append(int(j))
            for key, js in groups.items():
                p = desc_to_params(json.loads(key), ps.grid)
                js = np.array(js); n = len(js)
                tb, Ln = policy_bite(ps, p, vg[js], lm[js])
                tex = tb * np.exp(EXEC_SIG * z[js])
                Tp = TH[js].copy(); Tp[:, 9] = tex
                Tg = np.repeat(TH[js], len(GRID), 0); Tg[:, 9] = np.tile(GRID, n)
                Lo, FAo, FFo = score_full(ps, p, TH[js])
                Lp, FAp, FFp = score_full(ps, p, Tp)
                Lg, FAg, FFg = score_full(ps, p, Tg)
                Lg, FAg, FFg = Lg.reshape(n, -1), FAg.reshape(n, len(GRID), 2), FFg.reshape(n, len(GRID), 2)
                for k, j in enumerate(js):
                    rec["eaters"][int(j)] = dict(
                        own=dict(t=float(TH[j, 9]), L=float(Lo[k]), fa=FAo[k].tolist(), ff=FFo[k].tolist()),
                        pol=dict(t_choice=float(tb[k]), t=float(tex[k]), L=float(Lp[k]), fa=FAp[k].tolist(), ff=FFp[k].tolist()),
                        grid=dict(L=Lg[k].tolist(), fa=FAg[k].tolist(), ff=FFg[k].tolist()),
                        Lnom=Ln[k].tolist())
            out[name].append(rec)
            print(name, v.get("seed"), "eaters", len(rec["eaters"]), "t", round(time.time() - t0), flush=True)
    os.makedirs("runs/v2/e27", exist_ok=True)
    json.dump(dict(target=tn, grid=GRID.tolist(), exec_sig=EXEC_SIG, exec_seed=EXEC_SEED, products=out),
              open(f"runs/v2/e27/a_{tn[:3]}_{ch}.json", "w"))
