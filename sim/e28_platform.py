"""E28: a product platform. A shared core (inner K - j coats, with their doses) plus B = 6 sets of
personalised outer j coats (the 3 x 2 size chart of E13b: 3 gelatin-speed x 2 clearance bands).

Fabrication reading: the core is made once for everybody; the outer j coats are dip-coated last (at the
counter, after the calibration sweet), so only they differ between variants.
Geometry: the capsule radius is fixed (6 mm). The depth of the core / outer-block boundary is SHARED; the
j outer coats split the outer block differently per variant (thicknesses >= t_min = 0.3 mm each) and may
use different materials. j = 0: one design for all bands (robust over the 48 pooled draws). j = K = 6:
six independent designs (E13b, but found by ONE joint CMA-ES instead of six).
Doses: one convex QP per aroma over [shared-coat doses, outer doses of every variant]; each variant
carries the full aroma amount: sum(shared) + sum(outer_b) = amount for every b. Projection onto that set
is exact: a 1-D convex search over the shared total s, simplex projections inside.
Objective (as E13b): sum over variants of the mean loss over the 8 training draws of their band (the
SAME draws E13b used for the same seed). Outer: CMA-ES (popsize 32, restarts), budget = evaluations.
Judged on E20's 256 fresh eaters with E20's calibration noise and the e20_fresh.assign rule.
Usage: python e28_platform.py TARGET SEED J [BUDGET]  -> runs/v2/e28/TAR_jJ_sS.json
"""
import json, os, sys, time
import numpy as np, jax, jax.numpy as jnp
import robust as RB, bilevel as BL, e13_sizes as E13, e11_measure as E11
from e15_design_space import desc_to_params, MATS
from e20_fresh import assign
import e27_sim as ES
from e27a_bite import fresh, score_full

K, NB_V, NB_L, S, T_MIN, RAD = 6, 3, 2, 8, 0.3, 6.0


def band_setup(seed):
    lo, hi = RB.RANGES["v_gel"]; edges = np.exp(np.linspace(np.log(lo), np.log(hi), NB_V + 1))
    ll, lh = RB.RANGES["lam"]; ledges = np.exp(np.linspace(np.log(ll), np.log(lh), NB_L + 1))
    bands, draws = [], []
    for b in range(NB_V):
        for c in range(NB_L):
            lb = (ledges[c], ledges[c + 1])
            d = E13.band_draws(edges[b], edges[b + 1], S, np.random.default_rng(1000 * seed + 10 * NB_V + b + 100 * c), lb)
            draws.append(np.array([ES.theta_of(E11.cfg_from(v)) for v in d]))
            bands.append(dict(band=[float(edges[b]), float(edges[b + 1])], lam_band=[float(ledges[c]), float(ledges[c + 1])]))
    return bands, np.array(draws)                                    # (B, S, 10)


class Platform:
    def __init__(self, target, j, B):
        self.j, self.B = j, B
        self.presp, self.grid = ES.make_presp()
        self.depth = RAD - np.asarray(self.grid["rho"])
        self.dx = ES.BASE.dx
        ps = ES.PSim(target); self.Ct1 = ps.Ct1; self.dt = ps.dto
        ns = K - j                                                   # shared coats
        self.n_top = (ns + 1) if 0 < j < K else (K if j == 0 else 0)  # items split at the platform level
        self.d_sh = max(self.n_top - 1, 0) + 3 * ns
        self.d_var = (max(j - 1, 0) + 3 * j) if j > 0 else 0
        self.d = self.d_sh + B * self.d_var

    def split(self, x):
        """x in [0,1]^d -> per variant: boundaries (K-1,) depths and materials (K, 3) one-hot (outer first)."""
        j, ns = self.j, K - self.j
        raw = lambda u: (u - 0.5) * 6.0
        xs, xv = x[:self.d_sh], x[self.d_sh:].reshape(self.B, self.d_var) if self.d_var else None
        extra = RAD - K * T_MIN
        if 0 < j < K:
            fr = jax.nn.softmax(jnp.concatenate([raw(xs[:ns]), jnp.zeros(1)]))
            th = jnp.concatenate([jnp.array([j * T_MIN]), jnp.full(ns, T_MIN)]) + extra * fr
            W, sh_th = th[0], th[1:]
            msh = xs[ns:].reshape(ns, 3)
        elif j == 0:
            fr = jax.nn.softmax(jnp.concatenate([raw(xs[:K - 1]), jnp.zeros(1)]))
            sh_th = T_MIN + extra * fr; W = 0.0
            msh = xs[K - 1:].reshape(K, 3)
        else:
            W, sh_th, msh = RAD, jnp.zeros(0), jnp.zeros((0, 3))
        out = []
        for b in range(self.B):
            if j == 0:
                ths, mats = sh_th, msh
            else:
                v = xv[b]
                if j > 1:
                    f2 = jax.nn.softmax(jnp.concatenate([raw(v[:j - 1]), jnp.zeros(1)]))
                    oth = T_MIN + (W - j * T_MIN) * f2
                else:
                    oth = jnp.array([W]) if j < K else jnp.array([RAD])
                ths = jnp.concatenate([oth, sh_th]); mats = jnp.concatenate([v[max(j - 1, 0):].reshape(j, 3), msh], 0)
            bnd = jnp.cumsum(ths)[:-1]
            out.append((bnd, jax.nn.one_hot(jnp.argmax(mats, 1), 3)))
        return out

    def regions(self, bnd, mats):
        d = jnp.asarray(self.depth)[None]
        s = jax.nn.sigmoid((d - bnd[:, None, None]) / (0.25 * self.dx))
        reg = jnp.concatenate([jnp.ones_like(d), s], 0) - jnp.concatenate([s, jnp.zeros_like(d)], 0)
        reg = jax.nn.one_hot(jnp.argmax(reg, 0), K, axis=0)
        ml = jnp.einsum("knz,kc->cnz", reg, jnp.log(jnp.clip(mats, 1e-6, 1.0))) / 8.0
        return reg, ml

    def responses(self, x, TH):
        """TH (B, S, 10) -> G (B, S, K, T, 2) and target curves (B, S, T, 2)."""
        Gs = []
        for b, (bnd, mats) in enumerate(self.split(x)):
            reg, ml = self.regions(bnd, mats)
            Gs.append(jax.vmap(lambda th: self.presp(ml, reg, th))(TH[b]))
        Ct = self.Ct1[None, None] / TH[..., 8][..., None, None]
        return jnp.stack(Gs), Ct


def make_qp(j, B, dt, iters=300, nsearch=40):
    """Dose QP for one aroma: G (B, S, K, T), Ct (B, S, T) -> masses (B, K) (outer first), objective."""
    ns = K - j

    def unpack(z):                                                   # z = [shared (ns), outer (B*j)]
        u, w = z[:ns], z[ns:].reshape(B, j)
        return jnp.concatenate([w, jnp.broadcast_to(u, (B, ns))], 1)

    def obj(z, G, Ct):
        M = unpack(z)
        C = jnp.einsum("bskt,bk->bst", G, M)
        cum, cumt = jnp.cumsum(C, 2) * dt, jnp.cumsum(Ct, 2) * dt
        L = jnp.mean(((cum - cumt) / cumt.max(2, keepdims=True)) ** 2, 2) \
            + 0.5 * jnp.mean(((C - Ct) / (Ct.max(2, keepdims=True) + 1e-9)) ** 2, 2)
        return L.mean(1).sum()                                       # sum over variants of mean over draws

    def psimplex(v, s):
        u = jnp.sort(v)[::-1]; css = jnp.cumsum(u); k = jnp.arange(1, v.size + 1)
        rho = jnp.max(jnp.where(u - (css - s) / k > 0, k, 0))
        return jnp.where(s > 0, jnp.maximum(v - (css[jnp.maximum(rho, 1) - 1] - s) / jnp.maximum(rho, 1), 0.0), 0.0 * v)

    def proj(z, A):
        if ns == 0:
            return jnp.concatenate([psimplex(z[b * j:(b + 1) * j], A) for b in range(B)])
        if j == 0:
            return psimplex(z, A)
        u0, w0 = z[:ns], z[ns:].reshape(B, j)

        def pr(s):
            u = psimplex(u0, s); w = jax.vmap(lambda r: psimplex(r, A - s))(w0)
            return u, w, jnp.sum((u - u0) ** 2) + jnp.sum((w - w0) ** 2)

        def body(c, _):                                              # ternary search, convex in s
            lo, hi = c; m1 = lo + (hi - lo) / 3; m2 = hi - (hi - lo) / 3
            f1, f2 = pr(m1)[2], pr(m2)[2]
            return (jnp.where(f1 <= f2, lo, m1), jnp.where(f1 <= f2, m2, hi)), None
        (lo, hi), _ = jax.lax.scan(body, (0.0, A), None, length=nsearch)
        u, w, _ = pr(0.5 * (lo + hi))
        return jnp.concatenate([u, w.reshape(-1)])

    def solve(G, Ct, A):
        n = ns + B * j
        f = lambda z: obj(z, G, Ct)
        g = jax.grad(f)
        hv = lambda v: jax.jvp(g, (jnp.zeros(n),), (v,))[1]
        v = jnp.ones(n) / jnp.sqrt(n)
        for _ in range(20):
            v = hv(v); v = v / (jnp.linalg.norm(v) + 1e-12)
        Lc = jnp.vdot(v, hv(v)) * 1.2 + 1e-12
        z0 = proj(jnp.full(n, A / K), A)

        def body(c, _):
            z, y, tk = c
            zn = proj(y - g(y) / Lc, A); tn = (1 + jnp.sqrt(1 + 4 * tk ** 2)) / 2
            return (zn, zn + ((tk - 1) / tn) * (zn - z), tn), None
        (z, _, _), _ = jax.lax.scan(body, (z0, z0, 1.0), None, length=iters)
        return unpack(z), f(z)
    return solve


def describe(bnd, mats, M):
    e = np.concatenate([[0.0], np.asarray(bnd), [RAD]]); m = np.argmax(np.asarray(mats), 1)
    return [dict(depth_mm=[round(float(e[k]), 3), round(float(e[k + 1]), 3)], thickness_mm=round(float(e[k + 1] - e[k]), 3),
                 material=MATS[m[k]], lime_mass=round(float(M[k, 0]), 4), lavender_mass=round(float(M[k, 1]), 4))
            for k in range(K)]


def run(target, seed, j, budget, TH=None, bands=None, x0=None, log=print):
    """Returns (designs list as e13 'designs', train objective, best x). TH may be supplied (E27b)."""
    import cma
    if TH is None:
        bands, TH = band_setup(seed)
    B = len(TH)
    pf = Platform(target, j, B)
    qp = make_qp(j, B, pf.dt)
    THj = jnp.asarray(TH, jnp.float32)

    def f(x):
        G, Ct = pf.responses(x, THj)
        ms, ls = [], []
        for i in range(2):
            m, l = qp(G[..., i], Ct[..., i], 1.0); ms.append(m); ls.append(l)
        return ls[0] + ls[1], jnp.stack(ms, -1)                      # (B, K, 2)
    fb = jax.jit(jax.vmap(f))
    rng = np.random.default_rng(seed + 100 * j)
    best = (np.inf, None); n = 0; t0 = time.time()
    while n < budget:
        start = rng.random(pf.d) if (x0 is None or n > 0) else np.asarray(x0)
        es = cma.CMAEvolutionStrategy(start, 0.3, dict(bounds=[0, 1], verbose=-9, popsize=32, seed=int(rng.integers(1, 1e6))))
        while n < budget and not es.stop():
            X = np.clip(np.array(es.ask()), 0, 1).astype(np.float32)
            L = np.nan_to_num(np.asarray(fb(jnp.asarray(X))[0]).astype(float), nan=1e9); n += len(X)
            es.tell(list(X), L.tolist())
            k = int(np.argmin(L))
            if L[k] < best[0]:
                best = (float(L[k]), X[k])
            if n % 320 == 0:
                log(f"j={j} evals {n} best {best[0]:.4f} t {time.time() - t0:.0f}")
    x = jnp.asarray(best[1])
    _, M = jax.jit(f)(x)
    M = np.asarray(M)
    designs = []
    for b, (bnd, mats) in enumerate(pf.split(x)):
        designs.append(dict(**(bands[b] if bands else {}), design=describe(bnd, mats, M[b])))
    return designs, best[0], np.asarray(best[1])


def evaluate_chart(target, designs):
    """E20 fresh eaters, E20 calibration noise, own bite. Returns per-eater L, f2_all, f2_fda."""
    test, TH, vg, lm, _ = fresh()
    ps = ES.PSim(target)
    groups = {}
    for i in range(len(test)):
        groups.setdefault(json.dumps(assign(designs, vg[i], lm[i]), sort_keys=True), []).append(i)
    L = np.zeros(len(test)); FA = np.zeros((len(test), 2)); FF = np.zeros((len(test), 2))
    for key, js in groups.items():
        p = desc_to_params(json.loads(key), ps.grid)
        l, fa, ff = score_full(ps, p, TH[js]); L[js] = l; FA[js] = fa; FF[js] = ff
    return L, FA, FF


if __name__ == "__main__":
    tn, seed, j = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    budget = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
    tag = sys.argv[5] if len(sys.argv) > 5 else ""
    t0 = time.time()
    designs, ltr, x = run(tn, seed, j, budget, log=lambda s: print(s, flush=True))
    L, FA, FF = evaluate_chart(tn, designs)
    rec = dict(target=tn, seed=seed, j=j, K=K, B=len(designs), budget=budget, train_obj=ltr,
               test_p50=float(np.median(L)), test_p90=float(np.percentile(L, 90)), test_mean=float(L.mean()),
               pass_all=float((FA.min(1) >= 50).mean()), pass_fda=float((FF.min(1) >= 50).mean()),
               designs=designs, x=x.tolist(), test_losses=L.tolist(), f2_all=FA.tolist(), f2_fda=FF.tolist(), wall_s=time.time() - t0)
    os.makedirs("runs/v2/e28", exist_ok=True)
    json.dump(rec, open(f"runs/v2/e28/{tn[:3]}_j{j}_s{seed}{tag}.json", "w"), indent=1)
    print(json.dumps({k: rec[k] for k in ("target", "seed", "j", "train_obj", "test_p50", "test_p90", "pass_all", "pass_fda", "wall_s")}), flush=True)
