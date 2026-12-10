"""E19: design the calibration candy (Bayesian optimal experimental design).

The size chart (E13, E13b) assumes a 1-minute calibration candy reads gelatin speed v_gel (and the
mouth clearance lam) with 10% error. Here we design that probe. Observable: for each aroma, the times
the mouth-air concentration rises above and falls below a fixed absolute detection threshold
("I smell lime now" / "lime is gone"), with Gaussian timing noise sigma = 1 s; censored at 60 s.
Unknowns: all 10 rates from their literature ranges (robust.RANGES, log-uniform); v_gel and lam are
the parameters of interest, the other 8 are nuisance.

Estimator: a shared bank of M prior draws simulated per probe (vmapped). For n held-out "true" draws,
the posterior over the bank is p(theta_m | y) ~ N(y | y_m, sigma^2) (the true draw itself excluded):
nested Monte Carlo (Rainforth et al. 2018; review Rainforth, Foster, Ivanova & Bickford Smith,
Stat. Sci. 2024). We report the posterior SD of log v_gel and log lam (about relative SD) and the
NMC estimate of the EIG on all rates. The design objective is the posterior variance of (log v_gel,
log lam) scaled by the success thresholds (10% and 20%), minimized by CMA-ES over the probe.

Probe: 3 coats + core on the 6 mm sphere, each with a material (isomalt / gelatin / cocoa butter)
and a lime / lavender loading. Baselines: a plain gelatin sphere with lime throughout ("gelatin
disc"), and a naive 2-coat probe (1 mm lime gelatin over a lavender gelatin core).

Usage: python e19_probe.py opt --seed 0     |   python e19_probe.py report
"""
import argparse, dataclasses, json, time
import numpy as np, jax, jax.numpy as jnp
import common as Cm, robust as RB, e18_evppi as E18, e15_design_space as E15

MATS = ("isomalt", "gelatin", "cocoa_butter")
SIGMA_T = 1.0
IV, IL = E18.KEYS.index("v_gel"), E18.KEYS.index("lam")
M_BANK, N_TRUE = 2048, 256
TARGET = "sequential"                       # only used for the grid/target shape (unused in probe obs)


def probe_desc(x):
    """x in [0,1]^23 -> desc rows (outer -> core) for E15.desc_to_params."""
    th = 0.3 + 2.2 * x[:3]
    mats = np.argmax(x[3:15].reshape(4, 3), 1)
    w = x[15:23].reshape(4, 2)
    w = np.where(w < 0.15, 0.0, w)                         # allow blank layers
    for a in range(2):
        if w[:, a].sum() <= 0:
            w[np.argmax(x[15 + a::2][:4]), a] = 1.0
    w = w / w.sum(0, keepdims=True)
    edges = np.concatenate([[0.0], np.cumsum(th)])
    rows = []
    for k in range(4):
        a, b = (edges[k], edges[k + 1]) if k < 3 else (edges[3], 6.0)
        rows.append(dict(depth_mm=[float(a), float(b)], thickness_mm=float(b - a), material=MATS[mats[k]],
                         lime_mass=float(w[k, 0]), lavender_mass=float(w[k, 1])))
    return rows


def baselines():
    disc = [dict(depth_mm=[0.0, 6.0], thickness_mm=6.0, material="gelatin", lime_mass=1.0, lavender_mass=0.0)]
    two = [dict(depth_mm=[0.0, 1.0], thickness_mm=1.0, material="gelatin", lime_mass=1.0, lavender_mass=0.0),
           dict(depth_mm=[1.0, 6.0], thickness_mm=5.0, material="gelatin", lime_mass=0.0, lavender_mass=1.0)]
    return {"gelatin disc": disc, "naive 2-coat": two}


class ProbeModel:
    def __init__(self, seed=0, bank=M_BANK):
        _, self.sim, self.grid = E18.make_theta_sim(TARGET)
        self.bank = E18.theta_draws(bank, 5150 + seed).astype(np.float32)
        self.true = E18.theta_draws(N_TRUE, 6160 + seed).astype(np.float32)
        self.noise = np.random.default_rng(7 + seed).standard_normal((N_TRUE, 4)).astype(np.float32) * SIGMA_T
        nom = jnp.asarray(E18.cfg_to_theta(Cm.lit_fast()), jnp.float32)
        # absolute detection thresholds: 10% of the peak the plain gelatin probe gives the typical eater
        p0 = E15.desc_to_params(baselines()["gelatin disc"], self.grid)
        C0 = np.asarray(self.sim(p0, nom))
        self.thr = jnp.asarray([0.1 * C0[:, 0].max()] * 2, jnp.float32)
        t = jnp.arange(1, 61, dtype=jnp.float32)

        def obs(params, th):
            C = self.sim(params, th)                                       # (60, 2)
            above = C > self.thr
            # first and last threshold crossings (linear interp between 1 s samples); censored at 0 / 60
            def times(c, ab):
                any_ = ab.any()
                i_on = jnp.argmax(ab); i_off = 59 - jnp.argmax(ab[::-1])
                c0 = jnp.where(i_on > 0, c[jnp.maximum(i_on - 1, 0)], 0.0)
                on = jnp.where(i_on > 0, t[i_on] - (c[i_on] - self.thr[0]) / (c[i_on] - c0 + 1e-12), t[0])
                c1 = c[jnp.minimum(i_off + 1, 59)]
                off = jnp.where(i_off < 59, t[i_off] + (c[i_off] - self.thr[0]) / (c[i_off] - c1 + 1e-12), 60.0)
                return jnp.where(any_, jnp.stack([on, off]), jnp.array([60.0, 60.0]))
            return jnp.concatenate([times(C[:, 0], above[:, 0]), times(C[:, 1], above[:, 1])])

        self.obs_v = jax.jit(jax.vmap(obs, in_axes=(None, 0)))

    def simulate(self, params, TH, chunk=256):
        return np.concatenate([np.asarray(self.obs_v(params, jnp.asarray(TH[s:s + chunk]))) for s in range(0, len(TH), chunk)])

    def score(self, desc):
        params = E15.desc_to_params(desc, self.grid)
        Yb = self.simulate(params, self.bank)                              # (M, 4)
        Yt = self.simulate(params, self.true) + self.noise                 # (n, 4) observed
        Yt_clean = Yt - self.noise
        d2 = ((Yt[:, None, :] - Yb[None]) ** 2).sum(-1) / SIGMA_T ** 2      # (n, M)
        logw = -0.5 * d2
        logw -= logw.max(1, keepdims=True)
        w = np.exp(logw); w /= w.sum(1, keepdims=True)
        ess = 1.0 / (w ** 2).sum(1)
        out = {}
        for name, j in (("v_gel", IV), ("lam", IL)):
            mu = (w * self.bank[None, :, j]).sum(1)
            var = (w * (self.bank[None, :, j] - mu[:, None]) ** 2).sum(1)
            out[name + "_sd"] = float(np.sqrt(var.mean()))                 # RMS posterior SD of log rate
            out[name + "_rmse"] = float(np.sqrt(((mu - self.true[:, j]) ** 2).mean()))
            out[name + "_postmean"] = mu.tolist()
        # NMC EIG on all rates: log p(y|theta_true) - log mean_m p(y|theta_m)
        lik_true = -0.5 * ((Yt - Yt_clean) ** 2).sum(-1) / SIGMA_T ** 2
        lmax = (-0.5 * d2).max(1)
        log_marg = lmax + np.log(np.exp(-0.5 * d2 - lmax[:, None]).mean(1))
        out["eig_nats"] = float((lik_true - log_marg).mean())
        out["ess_median"] = float(np.median(ess))
        out["objective"] = out["v_gel_sd"] ** 2 / 0.1 ** 2 + out["lam_sd"] ** 2 / 0.2 ** 2
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["opt", "base", "rescore"])
    ap.add_argument("--bank", type=int, default=M_BANK)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--evals", type=int, default=240)
    ap.add_argument("--init", default="random", choices=["random", "naive"],
                    help="naive: start CMA-ES at the naive 2-coat probe (1 mm lime gelatin over lavender gelatin)")
    a = ap.parse_args()
    PM = ProbeModel(seed=0, bank=a.bank)
    if a.mode == "rescore":                       # all probes on a larger bank (bank resolution check)
        import glob
        probes = dict(baselines())
        for f in sorted(glob.glob("runs/v2/e19_opt_s*.json")):
            probes["optimized " + f.split("_")[-1][:-5]] = json.load(open(f))["desc"]
        res = {}
        for name, desc in probes.items():
            s = PM.score(desc); res[name] = dict(desc=desc, **s)
            print(name, {k: round(v, 4) for k, v in s.items() if not isinstance(v, list)}, flush=True)
        json.dump(dict(bank=a.bank, prior_sd=[float(np.std(PM.bank[:, IV])), float(np.std(PM.bank[:, IL]))],
                       probes=res), open(f"runs/v2/e19_rescore_b{a.bank}.json", "w"))
    elif a.mode == "base":
        res = {}
        for name, desc in baselines().items():
            t0 = time.time(); s = PM.score(desc)
            res[name] = dict(desc=desc, **{k: v for k, v in s.items()})
            print(name, {k: round(v, 4) for k, v in s.items() if not isinstance(v, list)}, round(time.time() - t0), "s", flush=True)
        prior_sd = float(np.std(PM.bank[:, IV])), float(np.std(PM.bank[:, IL]))
        json.dump(dict(prior_sd=prior_sd, probes=res), open("runs/v2/e19_baselines.json", "w"))
        print("prior SD log v_gel, log lam", prior_sd)
    else:
        import cma
        x0 = np.random.default_rng(a.seed).random(23)
        if a.init == "naive":
            x0 = np.concatenate([[0.318, 0.5, 0.5], np.tile([0.2, 0.9, 0.2], 4), [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]])
        es = cma.CMAEvolutionStrategy(x0, 0.3 if a.init == "random" else 0.15,
                                      dict(bounds=[0, 1], popsize=12, seed=a.seed + 1, verbose=-9))
        best = (np.inf, None, None); n = 0; hist = []
        while n < a.evals and not es.stop():
            X = es.ask(); vals = []
            for x in X:
                s = PM.score(probe_desc(np.asarray(x)))
                vals.append(s["objective"]); n += 1
                if s["objective"] < best[0]:
                    best = (s["objective"], probe_desc(np.asarray(x)), s)
            es.tell(X, vals); hist.append(min(vals))
            print(n, round(best[0], 4), round(best[2]["v_gel_sd"], 4), round(best[2]["lam_sd"], 4), flush=True)
        json.dump(dict(seed=a.seed, objective=best[0], desc=best[1], score=best[2], hist=hist),
                  open(f"runs/v2/e19_opt_s{a.seed}{'' if a.init == 'random' else 'n'}.json", "w"))
