"""Shared evaluation for v2 experiments: one simulator (aroma_sim), one loss (optimize.curve_loss).

FSE = forward-simulation equivalents. One forward run = 1 FSE; one forward+backward = RATIO FSE,
measured on the GPU (python bench_cost.py). Every method gets the same FSE budget.
"""
import json
import jax
import jax.numpy as jnp
import numpy as np

import aroma_sim as A
import optimize as O
import designspaces as DS

TARGETS = ["sequential", "lavender_first", "burst_then_sustain", "alternating"]


def lit_fast(**kw):
    """Literature parameters on the optimisation grid used at the checkpoint (dx 0.15, dt 0.05)."""
    base = dict(dx=0.15, dt=0.05, n_out=60, filter_radius=0.45)
    base.update(kw)
    return A.literature_config(**base)


def load_spec(name):
    return json.load(open(f"targets/{name}.json"))


class Problem:
    def __init__(self, target, cfg=None, beta=8.0):
        self.name = target
        self.cfg = cfg or lit_fast()
        self.spec = load_spec(target) if isinstance(target, str) else target
        self.sim, self.grid = A.make_simulator(self.cfg)
        self.t = np.arange(1, self.cfg.n_out + 1) * self.cfg.T / self.cfg.n_out
        self.dt = float(self.t[1] - self.t[0])
        self.Ct = jnp.asarray(O.target_curves(self.spec, self.cfg, self.t))
        self.beta = beta
        L = lambda p, b=beta: O.curve_loss(self.sim(p, b)["C"], self.Ct, self.dt)
        self.loss = jax.jit(L)
        self.loss_hard = jax.jit(lambda p: L(DS.hard(p)))
        self.batch_hard = jax.jit(jax.vmap(lambda p: L(DS.hard(p))))
        self.vg = jax.jit(jax.value_and_grad(L), static_argnums=())
        # evaluation of a FINISHED design: no design filter (the filter is part of the optimiser's
        # model, not of the fabricated part); see EXPERIMENTS.md E3 note
        import dataclasses
        self.sim_eval, _ = A.make_simulator(dataclasses.replace(self.cfg, filter_radius=0.0))
        self.sim_j = jax.jit(lambda p: self.sim_eval(p, beta))

    def metrics(self, p):
        """Metrics of the HARD (fabricated) design."""
        out = self.sim_j(DS.hard(p))
        C, Ct, t = np.asarray(out["C"]), np.asarray(self.Ct), self.t
        on = lambda X: [float(np.interp(0.1 * X[:, i].max(), np.maximum.accumulate(X[:, i]), t))
                        if X[:, i].max() > 0 else float("nan") for i in range(2)]
        ot, od = on(Ct), on(C)
        cum, cumt = np.cumsum(C, 0) * self.dt, np.cumsum(Ct, 0) * self.dt
        tot = cumt[-1]
        sel = np.arange(len(t))[(np.abs(t / 5 - np.round(t / 5)) < 1e-6)]
        d = 100 * (cum[sel] - cumt[sel]) / tot
        f2 = [float(50 * np.log10(100 / np.sqrt(1 + np.mean(d[:, i] ** 2)))) for i in range(2)]
        return dict(loss=float(O.curve_loss(jnp.asarray(C), self.Ct, self.dt)),
                    onset=od, onset_target=ot, onset_err=[abs(a - b) for a, b in zip(od, ot)],
                    overlap=float(A.overlap(out)), f2=f2,
                    peak_ratio=[float(C[:, i].max() / Ct[:, i].max()) for i in range(2)],
                    released_air=[float(cum[-1, i] / tot[i]) for i in range(2)], C=C.tolist())


def stack(ps):
    return jax.tree_util.tree_map(lambda *a: jnp.stack(a), *ps)
