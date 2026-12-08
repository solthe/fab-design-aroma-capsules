"""E32b: manufacturing tolerance. How much do coat-thickness errors (dip coating: 10-20% thickness variation) cost,
and can a tolerance-aware design absorb them?

Error model (inside-out build): the moulded core radius gets a small error (CV 2%); every dipped coat k gets an
independent multiplicative error h_k' = h_k exp(s e_k - s^2/2) (mean-preserving log-normal, CV ~ s). The outer
radius is whatever results (R' = r_core' + sum h_k'). Two dose modes:
  conc: the aroma is dissolved in the dip bath, so a coat's dose scales with its actual volume (default; dip coating)
  mass: each coat's dose is metered (e.g. sprayed and weighed), so doses stay at nominal.
The exact solver (e32_lib.resp, R as an input) gives mouth-air curves; loss and f2 vs the nominal target.

usage:
  python e32_tol.py design TARGET SEED SIGMA_TRAIN   CMA-ES (exact_bl vector, K 5, t_min 0.3, budget 3500) on the mean
        loss over 64 fixed thickness draws (conc mode); SIGMA_TRAIN 0 = the nominal pipeline (baseline, same code)
        -> runs/v2/e32/tol/{t3}_s{SEED}_sig{SIGMA}.json
  python e32_tol.py eval                            every design (E30 recipe + the files above) on 4096 fresh draws per
        sigma in {0, .05, .1, .15, .2} x {conc, mass}, plus 256 fresh eaters (E20 seed 2027) x thickness noise
        -> runs/v2/e32/tol_eval.json"""
import json, sys, time, glob, os, functools
import numpy as np
import jax, jax.numpy as jnp
import robust as RB, bench as Bn
import e32_lib as L

K, TMIN, R0, SIG_CORE = 5, 0.3, L.BASE.R_cap, 0.02
os.makedirs("runs/v2/e32/tol", exist_ok=True)
er0 = {k: jnp.asarray(v, jnp.float32) for k, v in L.eater_rates(L.BASE).items()}


def perturb(th, eps, sig):
    """th (K,) nominal (last = core radius), eps (K,) standard normals -> th', R', volume ratios (K,)."""
    s = jnp.concatenate([jnp.full(th.shape[0] - 1, sig), jnp.full(1, SIG_CORE * (sig > 0))])
    thp = th * jnp.exp(s * eps - 0.5 * s * s)
    def radii(t):
        Rr = jnp.sum(t)
        r_out = Rr - jnp.concatenate([jnp.zeros(1), jnp.cumsum(t)[:-1]])
        r_in = r_out - t
        return Rr, r_out ** 3 - r_in ** 3
    R1, v1 = radii(thp); _, v0 = radii(th)
    return thp, R1, v1 / v0


def G_pert(th, mats, eps, sig, er, conc=True):
    thp, R1, ratio = perturb(th, eps, sig)
    G = L.resp(thp, er["v"][mats], er["c"][mats], er["kap"][mats], er["lam"], er["tb"], R1)
    return G * ratio[:, None, None] if conc else G


def design(tn, seed, sig, budget=3500, S=64):
    Ct = jnp.asarray(L.Ct_of(tn), jnp.float32)
    EPS = jnp.asarray(np.random.default_rng(9000 + seed).standard_normal((S, K)), jnp.float32)
    d = (K - 1) + 3 * K

    def geom(x):
        th = L.depths_from_logits((x[:K - 1] - 0.5) * 6.0, K, R0, TMIN)
        return th, jnp.argmax(x[K - 1:].reshape(K, 3), 1)

    def f(x):
        th, mats = geom(x)
        if sig > 0:
            G = jax.vmap(lambda e: G_pert(th, mats, e, sig, er0))(EPS)
            Cts = jnp.broadcast_to(Ct, (S,) + Ct.shape)
        else:
            G = L.G_mats(th, mats, er0)[None]; Cts = Ct[None]
        m, l = L.dose_qp(G, Cts, iters=400)
        return l, m
    fb = jax.jit(jax.vmap(f))

    class Ev:
        def __init__(s):
            s.d, s.n, s.hist = d, 0, []
        def __call__(s, X):
            X = np.clip(np.atleast_2d(np.asarray(X, np.float32)), 0, 1)
            pad = (-len(X)) % 32; Xp = np.concatenate([X, np.repeat(X[-1:], pad, 0)]) if pad else X
            out = np.concatenate([np.asarray(fb(jnp.asarray(Xp[i:i + 32]))[0]) for i in range(0, len(Xp), 32)])[:len(X)]
            s.n += len(X); s.hist += out.tolist()
            return np.nan_to_num(out.astype(np.float64), nan=1e9)
    t0 = time.time(); ev = Ev()
    x = Bn.m_cmaes(ev, budget, seed)
    th, mats = geom(jnp.asarray(x, jnp.float32)); l, m = jax.jit(f)(jnp.asarray(x, jnp.float32))
    out = dict(target=tn, seed=seed, sigma_train=sig, S=S, budget=budget, train_obj=float(l), wall_s=time.time() - t0,
               design=L.to_desc(np.asarray(th), np.asarray(mats), np.asarray(m)), x=np.asarray(x).tolist())
    json.dump(out, open(f"runs/v2/e32/tol/{L.SHORT[tn]}_s{seed}_sig{sig}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("design", "x")}), flush=True)


def evaluate():
    SIGS = (0.0, 0.05, 0.10, 0.15, 0.20); N = 4096
    EPS = jnp.asarray(np.random.default_rng(424242).standard_normal((N, K)), jnp.float32)
    eaters = RB.sample_cfgs(256, 2027)
    ER = {k: jnp.asarray(v, jnp.float32) for k, v in L.stack_eaters(eaters).items()}
    EPS_E = jnp.asarray(np.random.default_rng(434343).standard_normal((256, K)), jnp.float32)

    @functools.partial(jax.jit, static_argnums=(5,))
    def curves_draws(th, mats, doses, eps, sig, conc):
        G = jax.vmap(lambda e: G_pert(th, mats, e, sig, er0, conc))(eps)
        return jnp.einsum("nkta,ka->nta", G, doses)

    @functools.partial(jax.jit, static_argnums=(5,))
    def curves_eaters(th, mats, doses, eps, sig, conc=True):
        def one(er, e):
            return jnp.einsum("kta,ka->ta", G_pert(th, mats, e, sig, er, conc), doses)
        return jax.vmap(one)(ER, eps)

    res = {}
    for tn in L.TARGETS:
        t3 = L.SHORT[tn]; Ct = L.Ct_of(tn)
        Cte = np.stack([L.Ct_of(tn, c.lam) for c in eaters])
        files = [("recipe_e30", f"runs/v2/recipes_exact/{tn}_K5.json")] + \
                [(os.path.basename(f)[:-5], f) for f in sorted(glob.glob(f"runs/v2/e32/tol/{t3}_s*_sig*.json"))]
        res[tn] = {}
        for name, f in files:
            desc = json.load(open(f))["design"]
            th, mats, doses = L.desc_arrays(desc)
            doses = doses / doses.sum(0, keepdims=True)
            th, mats, doses = jnp.asarray(th, jnp.float32), jnp.asarray(mats), jnp.asarray(doses, jnp.float32)
            r = {}
            for mode in ("conc", "mass"):
                for sig in SIGS:
                    if mode == "mass" and sig == 0:
                        continue
                    C = np.concatenate([np.asarray(curves_draws(th, mats, doses, EPS[i:i + 512], sig, mode == "conc"))
                                        for i in range(0, N, 512)])
                    Lr = L.loss_np(C, Ct[None]); F = L.f2_np(C, Ct[None])
                    r[f"{mode}_{sig}"] = dict(mean=float(Lr.mean()), p50=float(np.median(Lr)), p90=float(np.percentile(Lr, 90)),
                                              pass_=float(((F >= 50).all(-1)).mean()))
            for sig in (0.0, 0.15, "mass_0.15"):
                C = np.asarray(curves_eaters(th, mats, doses, EPS_E, 0.15 if sig == "mass_0.15" else sig, sig != "mass_0.15"))
                Lr = L.loss_np(C, Cte); F = L.f2_np(C, Cte)
                r[f"eaters_{sig}"] = dict(mean=float(Lr.mean()), p50=float(np.median(Lr)), p90=float(np.percentile(Lr, 90)),
                                          pass_=float(((F >= 50).all(-1)).mean()), losses=Lr.tolist(),
                                          passed=((F >= 50).all(-1)).astype(int).tolist())
            res[tn][name] = r
            print(tn, name, {k: round(v["mean"], 4) for k, v in r.items()}, flush=True)
    json.dump(res, open("runs/v2/e32/tol_eval.json", "w"))


if __name__ == "__main__":
    if sys.argv[1] == "design":
        for sd in sys.argv[3].split(","):      # several seeds per process: one compilation
            if not os.path.exists(f"runs/v2/e32/tol/{L.SHORT[sys.argv[2]]}_s{sd}_sig{float(sys.argv[4])}.json"):
                design(sys.argv[2], int(sd), float(sys.argv[4]), budget=int(sys.argv[5]) if len(sys.argv) > 5 else 3500)
    else:
        evaluate()
