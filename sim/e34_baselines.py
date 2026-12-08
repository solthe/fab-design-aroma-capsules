"""E34: same-budget baselines and ablations on the EXACT solver (for the final talk and report).

All runs: K = 5 coats, t_min 0.3 mm, nominal eater, the 4 targets; loss = optimize.curve_loss; budget counted in
designs evaluated (forward solves). Methods:
  cmaes_bl   CMA-ES over coats/materials + exact dose QP (the method; runs reused from E30 core, 10 seeds, 3500)
  random_bl  uniform random designs + exact dose QP                         (baseline, same budget)
  sobol_bl   scrambled Sobol designs + exact dose QP                         (baseline, same budget)
  cmaes_full CMA-ES over coats, materials AND doses, no QP (ablation: what the QP buys)
  bo_bl      BoTorch GP + qLogEI over coats/materials + dose QP, budget 500 (baseline at a BO-sized budget; GPU)
Input: argv = method target seed [budget]. Output: runs/v2/e34/{method}_{target}_s{seed}.json with the final loss,
f2, the design and the best-so-far trace (every evaluation, thinned)."""
import json, os, sys, time
import numpy as np, jax, jax.numpy as jnp
import common as Cm, exact_bl as EB, shell_exact as SE, designspaces as DS, optimize as O, robust as RB, bench as Bn

K, TMIN = 5, 0.3
OUT = "runs/v2/e34"


class EvFull:
    """No-QP evaluator: x = [depth logits (K-1), material scores (3K), dose logits (2K)]; doses = softmax per aroma."""
    def __init__(self, pr, bs=64):
        cfg, R = pr.cfg, pr.cfg.R_cap; Ct = jnp.asarray(pr.Ct); dt = pr.dt; amounts = jnp.asarray(cfg.amounts)
        def f(x):
            b = DS.shell_depths((x[:K - 1] - 0.5) * 6.0, R, TMIN)
            th = jnp.diff(jnp.concatenate([jnp.zeros(1), b, jnp.full(1, R)]))
            mats = jnp.argmax(x[K - 1:4 * K - 1].reshape(K, 3), 1)
            lg = (x[4 * K - 1:].reshape(K, 2) - 0.5) * 12.0
            m = jax.nn.softmax(lg, 0) * amounts[None]
            G = SE.responses(th, mats, cfg)
            return O.curve_loss(jnp.einsum("kta,ka->ta", G, m), Ct, dt)
        self.fb = jax.jit(jax.vmap(f)); self.d = (K - 1) + 3 * K + 2 * K; self.n = 0; self.hist = []; self.bs = bs
        self.desc = lambda x: None

    def __call__(self, X):
        X = np.clip(np.atleast_2d(np.asarray(X, np.float32)), 0, 1); out = []
        for i in range(0, len(X), self.bs):
            xb = X[i:i + self.bs]; pad = self.bs - len(xb)
            xb2 = np.concatenate([xb, np.repeat(xb[-1:], pad, 0)]) if pad else xb
            out.append(np.asarray(self.fb(jnp.asarray(xb2)))[:len(xb)])
        L = np.concatenate(out).astype(np.float64); self.n += len(X); self.hist += L.tolist(); return L


def m_sobol(ev, budget, seed, x0=None):
    from scipy.stats import qmc
    X = qmc.Sobol(ev.d, scramble=True, seed=seed).random(budget)
    L = ev(X); return X[int(np.argmin(L))]


def main():
    meth, tn, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    budget = int(sys.argv[4]) if len(sys.argv) > 4 else (500 if meth == "bo_bl" else 3500)
    os.makedirs(OUT, exist_ok=True); path = f"{OUT}/{meth}_{tn}_s{seed}.json"
    if os.path.exists(path): print("exists", path); return
    pr = Cm.Problem(tn); t0 = time.time()
    if meth == "cmaes_full":
        ev = EvFull(pr); x = Bn.m_cmaes(ev, budget, seed); loss = float(min(ev.hist)); desc = None; f2 = None
    else:
        ev = EB.Ev(pr.cfg, pr.Ct, pr.dt, K, TMIN)
        fn = dict(random_bl=Bn.m_random, sobol_bl=m_sobol, bo_bl=Bn.m_bo, cmaes_bl=Bn.m_cmaes)[meth]
        x = fn(ev, budget, seed)
        H = np.asarray(ev.hist); xb = x
        desc = ev.describe(xb); C = EB.exact_curves(desc, pr.cfg)
        loss = float(O.curve_loss(jnp.asarray(C), pr.Ct, pr.dt)); f2 = [float(v) for v in RB.f2_of(C, np.asarray(pr.Ct), pr.t, pr.dt)]
    best = np.minimum.accumulate(np.asarray(ev.hist))
    idx = np.unique(np.concatenate([np.arange(0, len(best), max(1, len(best) // 200)), [len(best) - 1]]))
    json.dump(dict(method=meth, target=tn, seed=seed, budget=budget, evals=int(ev.n), loss=loss, best_hist=float(best[-1]),
                   f2=f2, design=desc, wall_s=time.time() - t0, trace_idx=idx.tolist(), trace=best[idx].tolist()),
              open(path, "w"), indent=1)
    print(meth, tn, seed, "loss", round(loss, 5), "evals", ev.n, "s", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
