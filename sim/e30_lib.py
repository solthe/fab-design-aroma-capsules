"""E30b shared pieces: the E9/E13 multi-eater design (chance.design_shells) on the EXACT concentric-coat solver.

Everything mirrors chance.design_shells (E9, also used by E13/E11): the same design vector, depth mapping
(designspaces.shell_depths with t_min), argmax materials, CMA-ES loop (popsize 32, sigma 0.3, restarts,
same rng seeding), the same inner dose programs (chance.make_obj + chance.fista: mean loss, f2 hinge, ...)
with doses SHARED across the S training draws. Only the unit responses change: G comes from
shell_exact.responses_r, vmapped over the S draws (no grid, no front diffusion).

Input -> output: target name, kind, training eaters (cfgs) -> per x: coat depths/materials -> exact G
(S, K, T, 2) -> joint dose program over the S draws -> objective; CMA-ES over x -> coat description
(thickness, material, lime/lavender dose per coat), the same format as every other design file.
"""
import dataclasses
import numpy as np
import jax, jax.numpy as jnp
import common as Cm, optimize as O, designspaces as DS, shell_exact as SE, chance as CH, robust as RB

BASE = Cm.lit_fast()                      # fixed settings: R_cap 6, T 60, n_out 60, chew_width, V_mouth, amounts
T_AX = np.arange(1, BASE.n_out + 1) * BASE.T / BASE.n_out
DT = float(T_AX[1] - T_AX[0])
SEL5 = np.arange(len(T_AX))[np.abs(T_AX / 5 - np.round(T_AX / 5)) < 1e-6]
_SPECS = {}


def Ct_of(tn, cfg):
    """Target curves (T, 2) for this eater (area scales with its clearance, as in common.Problem)."""
    if tn not in _SPECS:
        _SPECS[tn] = Cm.load_spec(tn)
    return np.asarray(O.target_curves(_SPECS[tn], cfg, T_AX), np.float32)


def stack_rates(cfgs):
    rs = [SE.rates_of(c) for c in cfgs]
    return {k: jnp.asarray(np.stack([np.asarray(r[k]) for r in rs]), jnp.float32) for k in rs[0]}


def G_multi(th, mats, R):
    """(S, K, T, 2) exact unit responses for the stacked eaters R."""
    return jax.vmap(lambda r: SE.responses_r(th, mats, r, BASE))(R)


def design_shells(target, kind, K=6, S=8, budget=1500, seed=0, t_min=0.5, cfgs=None, return_x=False):
    """Exact counterpart of chance.design_shells: returns (desc, best objective)."""
    import cma
    if cfgs is None:
        cfgs = [Cm.lit_fast()] if kind.endswith("nominal") else RB.sample_cfgs(16 if kind == "f2pass" else S, 1000 + seed)
    Rr = stack_rates(cfgs)
    Cts = jnp.asarray(np.stack([Ct_of(target, c) for c in cfgs]))         # (S, T, 2)
    sel = jnp.asarray(SEL5)
    amounts = jnp.asarray(BASE.amounts, jnp.float32)
    R = BASE.R_cap
    d = (K - 1) + 3 * K

    def design(x):
        b = DS.shell_depths((x[:K - 1] - 0.5) * 6.0, R, t_min)
        th = jnp.diff(jnp.concatenate([jnp.zeros(1), b, jnp.full(1, R)]))
        return th, jnp.argmax(x[K - 1:].reshape(K, 3), 1)

    def f(x):
        th, mats = design(x)
        G = G_multi(th, mats, Rr)                                          # (S, K, T, 2)
        ms, Js, Xs = [], [], []
        for i in range(2):
            J, parts = CH.make_obj(G[..., i], Cts[..., i], DT, sel, risk=kind.startswith("f2"), hinge=(kind == "f2pass"))
            m, j = CH.fista(J, K, amounts[i]); ms.append(m); Js.append(j); Xs.append(parts(m)[0])
        if kind == "f2pass":
            passed = jnp.mean((Xs[0] <= 1.0) & (Xs[1] <= 1.0))
            return -passed + 0.01 * (Js[0] + Js[1]), jnp.stack(ms, 1)
        return Js[0] + Js[1], jnp.stack(ms, 1)

    fb = jax.jit(jax.vmap(f))
    rng = np.random.default_rng(seed)
    best = (np.inf, None); n = 0
    while n < budget:
        es = cma.CMAEvolutionStrategy(rng.random(d), 0.3, dict(bounds=[0, 1], verbose=-9, popsize=32,
                                                               seed=int(rng.integers(1, 1e6))))
        while n < budget and not es.stop():
            X = np.clip(np.array(es.ask()), 0, 1).astype(np.float32)
            L = np.nan_to_num(np.asarray(fb(jnp.asarray(X))[0]).astype(float), nan=1e9); n += len(X)
            es.tell(list(X), L.tolist())
            j = int(np.argmin(L))
            if L[j] < best[0]:
                best = (float(L[j]), X[j])
    x = jnp.asarray(best[1])
    th, mats = design(x)
    _, m = jax.jit(f)(x)
    desc = to_desc(np.asarray(th), np.asarray(mats), np.asarray(m))
    return (desc, best[0], np.asarray(best[1])) if return_x else (desc, best[0])


def to_desc(th, mats, m):
    rows, d0 = [], 0.0
    for k in range(len(th)):
        rows.append(dict(depth_mm=[round(d0, 4), round(d0 + float(th[k]), 4)], thickness_mm=round(float(th[k]), 4),
                         material=SE.MATS[int(mats[k])], lime_mass=float(m[k, 0]), lavender_mass=float(m[k, 1])))
        d0 += float(th[k])
    return rows


def desc_arrays(desc):
    """(th, mats, doses) flattened over sub_doses; doses normalized to the total amounts."""
    th, mats, doses = [], [], []
    for r in desc:
        sd = r.get("sub_doses")
        if sd:
            n = len(sd); th += [r["thickness_mm"] / n] * n; mats += [SE.MATS.index(r["material"])] * n; doses += sd
        else:
            th.append(r["thickness_mm"]); mats.append(SE.MATS.index(r["material"]))
            doses.append([r.get("lime_mass", 0.0), r.get("lavender_mass", 0.0)])
    th = np.asarray(th, np.float32)
    # the last coat runs to the center (shell_exact does the same); keep depths consistent with the description
    doses = np.asarray(doses, np.float32)
    doses = doses / (doses.sum(0, keepdims=True) + 1e-12) * np.asarray(BASE.amounts, np.float32)[None]
    return th, np.asarray(mats), doses


@jax.jit
def _curves_many(th, mats, doses, R):
    G = G_multi(th, mats, R)                                               # (N, K, T, 2)
    return jnp.einsum("nkta,ka->nta", G, doses)


def curves_many(desc, cfgs=None, R=None):
    """Exact mouth-air curves (N, T, 2) of one design for N eaters."""
    th, mats, doses = desc_arrays(desc)
    R = stack_rates(cfgs) if R is None else R
    return np.asarray(_curves_many(jnp.asarray(th), jnp.asarray(mats), jnp.asarray(doses), R))


def loss_np(C, Ct):
    """optimize.curve_loss in numpy, batched over a leading axis."""
    cum, cumt = np.cumsum(C, -2) * DT, np.cumsum(Ct, -2) * DT
    sc = cumt.max(-2, keepdims=True) + 1e-9; sp = Ct.max(-2, keepdims=True) + 1e-9
    return (np.mean(((cum - cumt) / sc) ** 2, -2) + 0.5 * np.mean(((C - Ct) / sp) ** 2, -2)).sum(-1)


def score(desc, tn, cfgs, R=None, Cts=None):
    """Loss (N,) and f2 (N, 2) (E9/E13 convention: all points) of one design on N eaters."""
    C = curves_many(desc, cfgs, R)
    Cts = np.stack([Ct_of(tn, c) for c in cfgs]) if Cts is None else Cts
    L = loss_np(C, Cts)
    F = np.stack([RB.f2_of(C[j], Cts[j], T_AX, DT) for j in range(len(C))])
    return L, F, C, Cts
