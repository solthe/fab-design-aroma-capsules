"""E18: value of information (EVPPI / EVSI) for choosing which rates to measure.

E10 ranked rates by the first-order Sobol index of ONE fixed design's log loss. That measures how much
a rate moves the loss, not how much knowing it would improve the DECISION. EVPPI (expected value of
partial perfect information) does: with a pool of candidate designs d and uncertain rates theta,
    EVPPI(S) = min_d E[L_d] - E_{theta_S}[ min_d E[L_d | theta_S] ]
(loss reduction when the design may be chosen after learning theta_S). Estimated from one Monte-Carlo
sample by nonparametric regression of each design's loss on theta_S (Strong, Oakley & Brennan 2014),
here k-nearest-neighbour / gradient-boosted regression with cross-fitting. EVSI: the same with a
10% log-normal measurement of theta_S instead of theta_S itself.

The pool stands in for "redesign after measuring": 48 designs optimised (exact cmaes_bl dosing,
0.3 mm coats) each for one random eater, plus the E9 robust and nominal designs and the E13 variants.

Usage:
  python e18_evppi.py pool --target sequential --ids 0 1 2 ...   # design pool members (parallelisable)
  python e18_evppi.py eval --target sequential                    # evaluate pool on 1024 draws + EVPPI
"""
import argparse, dataclasses, glob, json, os, sys, time
import numpy as np, jax, jax.numpy as jnp
import aroma_sim as A, common as Cm, optimize as O, robust as RB, chance as CH, e11_measure as E11

KEYS = E11.KEYS
LO = np.log([RB.RANGES[k][0] for k in KEYS]); HI = np.log([RB.RANGES[k][1] for k in KEYS])
POOL_SEED, EVAL_SEED, N_EVAL = 31337, 2718, 1024
SIG = 0.1


# ------------------------------------------------------------------ simulator vectorised over theta
def make_theta_sim(target):
    """Returns f(params, theta (10,) log-rates) -> (loss, f2 (2,), C (T,2)); jit/vmap friendly.
    Same physics as aroma_sim with literature cfg, filter 0, no leak; theta enters as traced values."""
    base = dataclasses.replace(Cm.lit_fast(), filter_radius=0.0)
    grid = A.build_grid(base)
    n_in = int(round(base.T / base.dt / base.n_out)); dt = base.T / (base.n_out * n_in)
    Vw, dx = grid["Vw"], base.dx
    t = np.arange(1, base.n_out + 1) * base.T / base.n_out; dto = float(t[1] - t[0])
    shape = jnp.asarray(O.target_curves(Cm.load_spec(target), base, t)) * (base.V_mouth * base.lam)  # Ct * V lam
    sel = jnp.asarray(np.arange(len(t))[np.abs(t / 5 - np.round(t / 5)) < 1e-6])
    amounts = jnp.asarray(base.amounts)

    def sim(params, th, beta=8.0):
        v_ = jnp.exp(th)
        speeds, chew, kfat, lam, tb = v_[0:3], v_[3:6], v_[6:8], v_[8], v_[9]
        m = jax.nn.softmax(beta * params["mat_logits"], axis=0)
        a = jax.nn.softmax(beta * params["aroma_logits"], axis=0)[1:]
        v = jnp.tensordot(speeds, m, axes=1)
        chew_m = jnp.tensordot(chew, m, axes=1)
        kappa = jnp.stack([jnp.ones(2), jnp.ones(2), kfat])               # (mat, aroma)
        kap = jnp.tensordot(kappa.T, m, axes=1)
        mass = (a * (grid["phi0"] * Vw)).sum((1, 2)) + 1e-12
        q0 = amounts[:, None, None] * a / mass[:, None, None]

        def step(state, tt):
            phi, C = state
            chew_t = 1.0 + (chew_m - 1.0) * jax.nn.sigmoid((tt - tb) / base.chew_width)
            g = A.erosion_gradient(phi, dx)
            dphi = jnp.minimum(dt * chew_t * v * g, phi)
            dMair = ((q0 * dphi * Vw) * kap).sum((1, 2))
            return (phi - dphi, C * jnp.exp(-lam * dt) + dMair / base.V_mouth), None

        @jax.checkpoint
        def chunk(state, k):
            ts = (k * n_in + jnp.arange(n_in)) * dt
            state, _ = jax.lax.scan(step, state, ts)
            return state, state[1]

        _, Cs = jax.lax.scan(chunk, (grid["phi0"], jnp.zeros(2)), jnp.arange(base.n_out))
        return Cs

    def metrics(params, th):
        C = sim(params, th)
        Ct = shape / (base.V_mouth * jnp.exp(th[8]))
        L = O.curve_loss(C, Ct, dto)
        cum, cumt = jnp.cumsum(C, 0) * dto, jnp.cumsum(Ct, 0) * dto
        d = 100 * (cum[sel] - cumt[sel]) / cumt[-1]
        f2 = 50 * jnp.log10(100 / jnp.sqrt(1 + jnp.mean(d ** 2, 0)))
        return L, f2, C

    return metrics, sim, grid


def cfg_to_theta(cfg):
    return np.log([cfg.speeds[0], cfg.speeds[1], cfg.speeds[2], cfg.chew[0], cfg.chew[1], cfg.chew[2],
                   cfg.kappa[2][0], cfg.kappa[2][1], cfg.lam, cfg.t_bite])


def theta_draws(n, seed):
    return np.random.default_rng(seed).uniform(LO, HI, size=(n, len(KEYS)))


def eval_pool(target, designs, TH, chunk=64):
    """designs: list of params; TH (N, 10) -> L (D, N), F (D, N, 2)."""
    metrics, _, _ = make_theta_sim(target)
    f = jax.jit(jax.vmap(lambda p, th: metrics(p, th)[:2], in_axes=(None, 0)))
    L = np.zeros((len(designs), len(TH))); F = np.zeros((len(designs), len(TH), 2))
    for i, p in enumerate(designs):
        for s in range(0, len(TH), chunk):
            l, f2 = f(p, jnp.asarray(TH[s:s + chunk], jnp.float32))
            L[i, s:s + chunk] = np.asarray(l); F[i, s:s + chunk] = np.asarray(f2)
    return L, F


# ------------------------------------------------------------------ EVPPI estimators
def cond_mean(X, Y, method="knn", k=40, folds=5, seed=0):
    """Out-of-fold estimate of E[Y_d | X] for every design d (Y: (N, D)). X: (N, p), standardised."""
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.ensemble import HistGradientBoostingRegressor
    N = len(X); out = np.zeros_like(Y)
    idx = np.random.default_rng(seed).permutation(N); parts = np.array_split(idx, folds)
    for te in parts:
        tr = np.setdiff1d(idx, te)
        if method == "knn":
            mdl = KNeighborsRegressor(n_neighbors=k, weights="uniform").fit(X[tr], Y[tr])
            out[te] = mdl.predict(X[te])
        else:
            for d in range(Y.shape[1]):
                mdl = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=8,
                                                    min_samples_leaf=40).fit(X[tr], Y[tr, d])
                out[te, d] = mdl.predict(X[te])
    return out


def evppi_se(TH, L, S, noise=0.0, method="knn", seed=0):
    """EVPPI estimate and its standard error over draws (paired per-draw improvement)."""
    Y = L.T; X = TH[:, S].copy()
    if noise > 0:
        X = X + noise * np.random.default_rng(seed + 7).standard_normal(X.shape)
    X = (X - X.mean(0)) / X.std(0)
    g = cond_mean(X, Y, method=method, seed=seed)
    choice = g.argmin(1); d0 = int(Y.mean(0).argmin())
    imp = Y[:, d0] - Y[np.arange(len(Y)), choice]
    return float(imp.mean()), float(imp.std() / np.sqrt(len(imp))), choice


def evppi(TH, L, S, noise=0.0, method="knn", seed=0, utility=False):
    """Loss reduction from learning theta_S (exactly, or with log-normal noise). L: (D, N) losses
    (or pass indicators with utility=True: value = gain in pass share)."""
    Y = L.T                                                          # (N, D)
    X = TH[:, S].copy()
    if noise > 0:
        X = X + noise * np.random.default_rng(seed + 7).standard_normal(X.shape)
    X = (X - X.mean(0)) / X.std(0)
    g = cond_mean(X, Y, method=method, seed=seed)
    if utility:
        return float(np.mean(g.max(1)) - Y.mean(0).max())
    # use the cross-fitted g to choose, but score the choice on the realised losses (no optimism bias)
    choice = g.argmin(1)
    return float(Y.mean(0).min() - Y[np.arange(len(Y)), choice].mean())


def greedy_sets(TH, L, kmax=4, **kw):
    chosen, path = [], []
    for _ in range(kmax):
        best = max((j for j in range(len(KEYS)) if j not in chosen), key=lambda j: evppi(TH, L, chosen + [j], **kw))
        chosen = chosen + [best]
        path.append(([KEYS[j] for j in chosen], evppi(TH, L, chosen, **kw)))
    return path


# ------------------------------------------------------------------ pool
def pool_member(target, i, budget=800):
    th = theta_draws(64, POOL_SEED)[i]
    p, desc, j = CH.design_shells(target, "lossrobust", seed=i, budget=budget, t_min=0.3, cfgs=[E11.cfg_from(np.exp(th))])
    json.dump(dict(target=target, id=i, theta=th.tolist(), design=desc, train_loss=j),
              open(f"runs/v2/e18_pool_{target[:3]}_{i}.json", "w"))
    return p


def existing_designs(target):
    import e15_design_space as E15
    t3 = target[:3]; out = []
    for f in [f"runs/v2/recipes/{target}_K5.json"]:
        if os.path.exists(f):
            out.append(("recipe_K5", json.load(open(f))["design"]))
    for f in sorted(glob.glob(f"runs/v2/e9t03_{t3}_*.json")):
        for r in json.load(open(f)):
            if "design" in r:
                out.append((os.path.basename(f) + f":{r.get('seed', 0)}", r["design"]))
    for f in sorted(glob.glob(f"runs/v2/e13_{t3}_B*_s0.json")):
        for k, d in enumerate(json.load(open(f))["designs"]):
            out.append((os.path.basename(f) + f":{k}", d["design"]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pool", "eval", "check", "analyze", "vlab"])
    ap.add_argument("--target", default="sequential")
    ap.add_argument("--ids", nargs="+", type=int, default=[])
    ap.add_argument("--plan", default="", help="vlab: comma-separated measurement order, e.g. v_gel,t_bite")
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--tag", default="evppi")
    a = ap.parse_args()
    tn, t3 = a.target, a.target[:3]
    if a.mode == "check":                                           # vectorised sim == RB.evaluate
        import e15_design_space as E15
        pr = Cm.Problem(tn)
        p = E15.desc_to_params(json.load(open(f"runs/v2/recipes/{tn}_K5.json"))["design"], pr.grid)
        cfgs = RB.sample_cfgs(6, 5)
        L0, F0 = RB.evaluate([p], tn, cfgs)
        L1, F1 = eval_pool(tn, [p], np.stack([cfg_to_theta(c) for c in cfgs]))
        print("loss RB", np.round(L0[0], 5), "\nloss th", np.round(L1[0], 5))
        print("f2 max abs diff", float(np.abs(F0 - F1).max()))
    elif a.mode == "vlab":
        # identical protocol to e11_measure.run (same truth, same measurement noise, same draw/design seeds,
        # budget 800, t_min 0.3) but with an explicit measurement order
        order = [KEYS.index(k) for k in a.plan.split(",")]
        rows = []
        for tid in a.ids:
            rng_t = np.random.default_rng(9000 + tid)
            truth = np.exp(rng_t.uniform(LO, HI))
            meas = truth * np.exp(E11.SIG * rng_t.standard_normal(len(KEYS)))
            for k in a.ks:
                measured = {i: meas[i] for i in order[:k]}
                draws = E11.posterior_draws(measured, 8, np.random.default_rng(100 * tid + k))
                p, desc, _ = CH.design_shells(tn, "lossrobust", seed=tid, budget=800, t_min=0.3,
                                              cfgs=[E11.cfg_from(v) for v in draws])
                Lt, Ft = RB.evaluate([p], tn, [E11.cfg_from(truth)])
                rows.append(dict(target=tn, truth=tid, policy=a.tag, k=k, measured=[KEYS[i] for i in order[:k]],
                                 loss_at_truth=float(Lt[0, 0]), passed=bool((Ft[0, 0] >= 50).all())))
                print(json.dumps(rows[-1]), flush=True)
        json.dump(rows, open(f"runs/v2/e18_vlab_{t3}_{a.tag}_{'_'.join(map(str, a.ids))}.json", "w"))
    elif a.mode == "analyze":
        Z = np.load(f"runs/v2/e18_eval_{t3}.npz"); L, F, TH, names = Z["L"], Z["F"], Z["TH"], list(Z["names"])
        P = (F >= 50).all(-1).astype(float)
        d0 = int(L.mean(1).argmin())
        out = dict(target=tn, n_designs=len(names), n_draws=L.shape[1], best_static=names[d0],
                   best_static_loss=float(L[d0].mean()), best_static_pass=float(P[d0].mean()),
                   evpi=float(L[d0].mean() - L.min(0).mean()), evpi_pass=float(P.max(0).mean() - P[d0].mean()),
                   single={}, single_noisy={}, single_gbm={}, single_pass={})
        for j, k in enumerate(KEYS):
            out["single"][k] = evppi_se(TH, L, [j])[:2]
            out["single_noisy"][k] = evppi_se(TH, L, [j], noise=SIG)[:2]
            out["single_pass"][k] = evppi(TH, -P, [j])                         # pass-share gain (loss = -pass)
        top = sorted(KEYS, key=lambda k: -out["single"][k][0])[:4]
        for k in top:
            out["single_gbm"][k] = evppi_se(TH, L, [KEYS.index(k)], method="gbm")[:2]
        out["greedy"] = greedy_sets(TH, L, 4)
        out["greedy_noisy"] = greedy_sets(TH, L, 4, noise=SIG)
        out["all_noisy"] = evppi_se(TH, L, list(range(len(KEYS))), noise=SIG)[:2]
        # pass utility for P: maximise pass share; evppi() with loss=-P
        out["greedy_pass"] = greedy_sets(TH, -P, 3)
        E10 = json.load(open("runs/v2/e10_sensitivity.json"))[tn]["S"]
        out["sobol"] = {k: E10[k][0] for k in KEYS}
        out["sobol_debiased"] = {k: E10[k][0] - 15 / 1023 for k in KEYS}   # binning bias ~ (bins-1)/(N-1)
        out["rank_evppi"] = sorted(KEYS, key=lambda k: -out["single"][k][0])
        out["rank_evsi"] = sorted(KEYS, key=lambda k: -out["single_noisy"][k][0])
        out["rank_sobol"] = sorted(KEYS, key=lambda k: -out["sobol"][k])
        json.dump(out, open(f"runs/v2/e18_evppi_{t3}.json", "w"), indent=1)
        print(json.dumps({k: v for k, v in out.items() if k in ("best_static", "best_static_loss", "best_static_pass", "evpi", "evpi_pass")}))
        for k in out["rank_evppi"]:
            print(f"{k:8s} EVPPI {out['single'][k][0]:.4f}+-{out['single'][k][1]:.4f}  EVSI10% {out['single_noisy'][k][0]:.4f}  pass {out['single_pass'][k]:+.3f}  sobol {out['sobol'][k]:.3f}")
        print("gbm", {k: [round(x, 4) for x in v] for k, v in out["single_gbm"].items()})
        print("greedy", out["greedy"]); print("greedy noisy", out["greedy_noisy"]); print("greedy pass", out["greedy_pass"])
        print("all 10 noisy", out["all_noisy"])
    elif a.mode == "pool":
        for i in a.ids:
            t0 = time.time(); pool_member(tn, i); print(tn, i, round(time.time() - t0), "s", flush=True)
    else:
        import e15_design_space as E15
        grid = Cm.Problem(tn).grid
        names, descs = [], []
        for f in sorted(glob.glob(f"runs/v2/e18_pool_{t3}_*.json"), key=lambda s: int(s.split("_")[-1][:-5])):
            names.append(os.path.basename(f)); descs.append(json.load(open(f))["design"])
        for n, d in existing_designs(tn):
            names.append(n); descs.append(d)
        designs = [E15.desc_to_params(d, grid) for d in descs]
        TH = theta_draws(N_EVAL, EVAL_SEED)
        t0 = time.time(); L, F = eval_pool(tn, designs, TH); print("eval", L.shape, round(time.time() - t0), "s", flush=True)
        np.savez_compressed(f"runs/v2/e18_eval_{t3}.npz", L=L, F=F, TH=TH, names=np.array(names))
