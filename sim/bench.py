"""E3: matched-budget, multi-seed comparison (answers the checkpoint feedback).

Every method gets the same budget in forward-simulation equivalents (FSE). A forward run is 1 FSE,
a forward+backward is RATIO FSE (measured: 5.8 on the optimisation grid). The checkpoint's method E
(3 starts x 200 Adam steps) costs 600 x 5.8 ~ 3500 FSE; that is the budget for everyone.

Methods (all scored on the HARD design, same simulator and loss):
  random     random K-shell designs
  cmaes      CMA-ES on the K-shell vector
  bo         Bayesian optimisation (BoTorch GP + qLogEI) on the K-shell vector (GP refit cost not counted)
  surrogate  MLP-ensemble surrogate + guarded CMA-ES, verified by the simulator each round (L8/L17)
  llm_cmaes  CMA-ES warm-started from LLM-proposed designs (L15/L16, LLAMBO-style)
  topo       checkpoint method E: per-voxel Adam, 3 starts x 200 steps
  shells_bl  NEW bilevel: shell thickness/material by Adam + exact convex aroma placement

usage: python bench.py --methods random cmaes ... --targets all --seeds 0 1 2 3 4 --budget 3500
"""
import argparse, json, os, time
import numpy as np
import jax, jax.numpy as jnp

import common as Cm, designspaces as DS, optimize as O, bilevel as BL

RATIO = 5.8


class VecEval:
    def __init__(self, prob, K):
        self.prob, self.K, self.n, self.hist = prob, K, 0, []
        self.d = DS.vec_dim(K)
        cfg, grid = prob.cfg, prob.grid
        mk = lambda x: DS.shells_params(DS.vec_to_shells(x, K), grid, cfg.R_cap, cfg.dx)
        self.f = jax.jit(jax.vmap(lambda x: O.curve_loss(prob.sim(DS.hard(mk(x)), 8.0)["C"], prob.Ct, prob.dt)))
        self.mk = mk

    def __call__(self, X, bs=64):
        X = np.clip(np.atleast_2d(np.asarray(X, np.float32)), 0, 1)
        out = []
        for i in range(0, len(X), bs):
            xb = X[i:i + bs]
            pad = bs - len(xb)
            xb2 = np.concatenate([xb, np.repeat(xb[-1:], pad, 0)]) if pad else xb
            out.append(np.asarray(self.f(jnp.asarray(xb2)))[:len(xb)])
        L = np.concatenate(out).astype(np.float64)
        self.n += len(X); self.hist += L.tolist()
        return L


class VecEvalBL:
    """Shell thickness + material search; aroma placed by the exact convex QP (1 FSE per design)."""
    def __init__(self, prob, K):
        self.prob, self.K, self.n, self.hist = prob, K, 0, []
        self.d = (K - 1) + 3 * K
        self.fb, self.params_of = BL.make_vec_eval_bl(prob, K)

    def __call__(self, X, bs=64):
        X = np.clip(np.atleast_2d(np.asarray(X, np.float32)), 0, 1)
        out = []
        for i in range(0, len(X), bs):
            xb = X[i:i + bs]; pad = bs - len(xb)
            xb2 = np.concatenate([xb, np.repeat(xb[-1:], pad, 0)]) if pad else xb
            out.append(np.asarray(self.fb(jnp.asarray(xb2))[0])[:len(xb)])
        L = np.concatenate(out).astype(np.float64)
        self.n += len(X); self.hist += L.tolist()
        return L


def best_trace(h):
    return np.minimum.accumulate(np.asarray(h)).tolist()


# ------------------------------------------------------------------ gradient-free
def m_random(ev, budget, seed, x0=None):
    rng = np.random.default_rng(seed)
    X = rng.random((budget, ev.d))
    L = ev(X)
    return X[int(np.argmin(L))]


def m_cmaes(ev, budget, seed, x0=None, sigma0=0.3):
    import cma
    d = ev.d
    rng = np.random.default_rng(seed)
    best_x, best_l = None, np.inf
    first = True
    while ev.n < budget:                       # IPOP-style restarts until the budget is spent
        start = np.asarray(x0[0]) if (x0 is not None and first) else rng.random(d)
        es = cma.CMAEvolutionStrategy(start, sigma0, dict(seed=int(rng.integers(1, 1e6)), bounds=[0, 1],
                                                          verbose=-9, popsize=32))
        inj = first and x0 is not None
        while ev.n < budget and not es.stop():
            X = es.ask()
            if inj:
                for j in range(min(len(x0), len(X))):
                    X[j] = np.clip(np.asarray(x0[j]), 0, 1)
                inj = False
            n = min(len(X), budget - ev.n)
            L = ev(np.array(X[:n]))
            if n < len(X):
                L = np.concatenate([L, np.full(len(X) - n, L.max())])
            es.tell(X, L.tolist())
            j = int(np.argmin(L))
            if L[j] < best_l:
                best_l, best_x = float(L[j]), np.clip(np.array(X[j]), 0, 1)
        first = False
    return best_x


def m_bo(ev, budget, seed, x0=None, n_init=48, q=16, keep=256):
    """BoTorch GP + qLogEI (sequential greedy batches), on the GPU. GP cost is NOT counted in FSE."""
    import torch
    from botorch.models import SingleTaskGP
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from botorch.acquisition.logei import qLogExpectedImprovement
    from botorch.optim import optimize_acqf
    from torch.quasirandom import SobolEngine
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    d = ev.d
    X = SobolEngine(d, scramble=True, seed=seed).draw(n_init).double()
    if x0 is not None:
        X[:len(x0)] = torch.tensor(np.asarray(x0), dtype=torch.double)
    Y = torch.tensor(ev(X.numpy())).double()
    bounds = torch.stack([torch.zeros(d), torch.ones(d)]).double().to(dev)
    while ev.n < budget:
        idx = torch.argsort(Y)[:keep]                      # best points (bounded GP cost)
        Xt, Yt = X[idx].to(dev), (-torch.log(Y[idx])).unsqueeze(-1).to(dev)
        gp = SingleTaskGP(Xt, Yt)
        try:
            fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
        except Exception:
            pass
        acq = qLogExpectedImprovement(gp, best_f=Yt.max())
        qq = min(q, budget - ev.n)
        cand, _ = optimize_acqf(acq, bounds, q=qq, num_restarts=4, raw_samples=256, sequential=True)
        cand = cand.detach().cpu()
        Yn = torch.tensor(ev(cand.numpy())).double()
        X, Y = torch.cat([X, cand]), torch.cat([Y, Yn])
    return X[int(torch.argmin(Y))].numpy()


def m_surrogate(ev, budget, seed, x0=None, n_init=512, per_round=128, n_models=5):
    import torch, cma
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    d = ev.d
    X = rng.random((n_init, d))
    if x0 is not None:
        X[:len(x0)] = x0
    Y = ev(X)
    dev = "cuda"
    while ev.n < budget:
        Xt = torch.tensor(X, dtype=torch.float32, device=dev)
        Yt = torch.tensor(np.log(Y), dtype=torch.float32, device=dev)
        mu, sd = Yt.mean(), Yt.std() + 1e-6
        nets = []
        for k in range(n_models):
            net = torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256),
                                      torch.nn.SiLU(), torch.nn.Linear(256, 1)).to(dev)
            opt = torch.optim.Adam(net.parameters(), 2e-3, weight_decay=1e-4)
            idx = torch.randint(0, len(X), (len(X),), device=dev)
            for _ in range(500):
                opt.zero_grad()
                l = ((net(Xt[idx]).squeeze(-1) - (Yt[idx] - mu) / sd) ** 2).mean(); l.backward(); opt.step()
            nets.append(net)

        def pred(Z):
            with torch.no_grad():
                P = torch.stack([n(torch.tensor(np.asarray(Z), dtype=torch.float32, device=dev)).squeeze(-1)
                                 for n in nets])
            return P.mean(0).cpu().numpy(), P.std(0).cpu().numpy()
        # guarded search on the surrogate from the top designs, then verify with the simulator
        cands = []
        for x_start in X[np.argsort(Y)[:4]]:
            es = cma.CMAEvolutionStrategy(x_start, 0.15, dict(bounds=[0, 1], verbose=-9, popsize=64,
                                                               seed=int(rng.integers(1, 1e6))))
            for _ in range(30):
                Z = es.ask(); m_, s_ = pred(Z); es.tell(Z, (m_ + 1.0 * s_).tolist())
            cands += es.ask()
        Z = np.clip(np.array(cands), 0, 1)
        m_, s_ = pred(Z)
        pick = Z[np.argsort(m_ + 1.0 * s_)[:min(per_round, budget - ev.n)]]
        X, Y = np.concatenate([X, pick]), np.concatenate([Y, ev(pick)])
    return X[int(np.argmin(Y))]


# ------------------------------------------------------------------ gradient methods
def m_topo(prob, budget, seed):
    steps = 200
    starts = max(1, int(budget // (steps * RATIO)))
    res = O.optimize(prob.spec, prob.cfg, steps=steps, seeds=[seed * 100 + s for s in range(starts)],
                     init="layers", log=lambda *_: None)
    return res["params"], starts * steps * RATIO, None


def m_shells_bl(prob, budget, seed, K=6, steps=150):
    per = steps * (RATIO + 1.0)
    starts = max(1, int(budget // per))
    best = None
    for s in range(starts):
        r = BL.optimize_shells_bilevel(prob, K=K, steps=steps, seed=seed * 100 + s)
        if best is None or r["loss"] < best["loss"]:
            best = r
    return best["params"], starts * per, best


METHODS_VEC = dict(random=m_random, cmaes=m_cmaes, bo=m_bo, surrogate=m_surrogate)


def run(method, target, seed, budget, K, llm=None, outdir="runs/v2/bench"):
    prob = Cm.Problem(target)
    t0 = time.time()
    extra = {}
    if method in METHODS_VEC or method.startswith("llm_"):
        ev = VecEval(prob, K)
        base = method.split("_", 1)[1] if method.startswith("llm_") else method
        x0 = None
        if method.startswith("llm_"):
            x0 = np.stack([DS.shells_to_vec(s) for s in llm[target]])
        x = METHODS_VEC[base](ev, budget, seed, x0=x0)
        params = DS.hard(ev.mk(jnp.asarray(x, jnp.float32)))
        used, trace = ev.n, best_trace(ev.hist)
        extra["design"] = DS.describe_shells(DS.vec_to_shells(jnp.asarray(x), K), prob.cfg.R_cap)
        m = prob.metrics(params)
    elif method in ("cmaes_bl", "random_bl"):
        ev = VecEvalBL(prob, K)
        x = METHODS_VEC[method[:-3]](ev, budget, seed)
        params, th, mass = ev.params_of(x)
        used, trace = ev.n, best_trace(ev.hist)
        m = metrics_from_out(prob, prob.sim_j(params))
        extra["design"] = DS.describe_shells(th, prob.cfg.R_cap, masses=np.asarray(mass))
        extra["qp_loss"] = float(min(ev.hist))
    elif method == "topo":
        params, used, _ = m_topo(prob, budget, seed); trace = None
        m = prob.metrics(params)
    elif method == "shells_bl":
        params, used, best = m_shells_bl(prob, budget, seed, K=K); trace = None
        m = prob.metrics_graded(params) if hasattr(prob, "metrics_graded") else None
        out = prob.sim_j(params)
        m = metrics_from_out(prob, out)
        extra["design"] = DS.describe_shells(best["th"], prob.cfg.R_cap, masses=best["masses"])
    rec = dict(method=method, target=target, seed=seed, K=K, budget=budget, fse_used=float(used),
               wall_s=time.time() - t0, trace=trace, **m, **extra)
    os.makedirs(outdir, exist_ok=True)
    suffix = "" if budget == 3500 else f"_B{budget}"
    np.savez_compressed(f"{outdir}/{method}_K{K}_{target}_s{seed}{suffix}.npz",
                        **{k: np.asarray(v) for k, v in params.items()})
    return rec


def metrics_from_out(prob, out):
    """Metrics for graded designs (aroma not snapped to one-hot)."""
    import aroma_sim as A
    C, Ct, t = np.asarray(out["C"]), np.asarray(prob.Ct), prob.t
    on = lambda X: [float(np.interp(0.1 * X[:, i].max(), np.maximum.accumulate(X[:, i]), t)) for i in range(2)]
    ot, od = on(Ct), on(C)
    cum, cumt = np.cumsum(C, 0) * prob.dt, np.cumsum(Ct, 0) * prob.dt
    sel = np.arange(len(t))[(np.abs(t / 5 - np.round(t / 5)) < 1e-6)]
    d = 100 * (cum[sel] - cumt[sel]) / cumt[-1]
    return dict(loss=float(O.curve_loss(jnp.asarray(C), prob.Ct, prob.dt)), onset=od, onset_target=ot,
                onset_err=[abs(a - b) for a, b in zip(od, ot)], overlap=float(A.overlap(out)),
                f2=[float(50 * np.log10(100 / np.sqrt(1 + np.mean(d[:, i] ** 2)))) for i in range(2)],
                peak_ratio=[float(C[:, i].max() / Ct[:, i].max()) for i in range(2)],
                released_air=[float(cum[-1, i] / cumt[-1, i]) for i in range(2)], C=C.tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--targets", nargs="+", default=["all"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--budget", type=float, default=3500)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--llm", default="runs/v2/llm_designs.json")
    ap.add_argument("--out", default="runs/v2/bench.jsonl")
    a = ap.parse_args()
    targets = Cm.TARGETS if a.targets == ["all"] else a.targets
    llm = json.load(open(a.llm)) if os.path.exists(a.llm) else None
    for meth in a.methods:
        for tn in targets:
            for s in a.seeds:
                rec = run(meth, tn, s, int(a.budget), a.K, llm)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                                  if k in ("method", "target", "seed", "loss", "fse_used", "wall_s", "onset_err", "f2")}),
                      flush=True)
                with open(a.out, "a") as f:
                    f.write(json.dumps({k: v for k, v in rec.items() if k != "C"}) + "\n")
