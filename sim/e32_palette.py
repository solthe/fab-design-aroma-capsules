"""E32c: the material palette. Which NEW coat material would help, and is the burst target limited by the
materials we have? (exact solver, K 5 coats, t_min 0.3 mm, nominal eater; budget 3500 as E30 core)

Palettes (per coat: one material; doses by the exact QP):
  base       isomalt, gelatin, cocoa butter (E30 core; sanity check, must reproduce its losses)
  foamE      + aerated gelatin with void fraction E: front speed v_gel / (1 - E) (same solid mass flux per area,
             less solid per volume; closed-cell lower bound), gelatin chew factor and fat retention. E in {.33,.5,.67}
             -> x1.5, x2, x3 the gelatin speed. Buildable as a whipped-gelatin (marshmallow-type) dip.
  mix        + an isomalt/gelatin blend per coat with a continuous fraction phi: v = v_iso^(1-phi) v_gel^phi, same
             log-interpolation for the chew factor (HYPOTHETICAL rule: no measured blend speeds are known to us).
  mixfoam    both (E = 0.5).
Eaters: the foam speed scales with each eater's gelatin speed; the blend interpolates the eater's own rates.

usage: python e32_palette.py run TARGET PALETTE SEED -> runs/v2/e32/pal/{t3}_{palette}_s{seed}.json
       python e32_palette.py grad -> runs/v2/e32/pal_grad.json: d(loss*)/d log(rate) of the E30 recipes (doses
             re-optimized, envelope theorem): which material property would pay off to engineer."""
import json, sys, time, os
import numpy as np
import jax, jax.numpy as jnp
import robust as RB, bench as Bn, optimize as O
import e32_lib as L

K, TMIN, R0 = 5, 0.3, L.BASE.R_cap
os.makedirs("runs/v2/e32/pal", exist_ok=True)
PAL = {"base": (None, False), "foam0.33": (0.33, False), "foam0.5": (0.5, False), "foam0.67": (0.67, False),
       "mix": (None, True), "mixfoam": (0.5, True)}


def coat_rates(er, mats, phi, P, mix):
    """per-coat v, c, kap from an eater table er (P_base,) and blend fractions phi (K,)."""
    v, c, kap = er["v"], er["c"], er["kap"]
    vk, ck, kk = v[jnp.minimum(mats, v.shape[0] - 1)], c[jnp.minimum(mats, v.shape[0] - 1)], kap[jnp.minimum(mats, v.shape[0] - 1)]
    if mix:
        ism = mats == P - 1
        vb = jnp.exp((1 - phi) * jnp.log(v[0]) + phi * jnp.log(v[1]))
        cb = jnp.exp((1 - phi) * jnp.log(c[0]) + phi * jnp.log(c[1]))
        vk = jnp.where(ism, vb, vk); ck = jnp.where(ism, cb, ck); kk = jnp.where(ism[:, None], 1.0, kk)
    return vk, ck, kk


def make(palette):
    foam, mix = PAL[palette]
    Pb = 3 + (foam is not None); P = Pb + mix
    d = (K - 1) + K * P + (K if mix else 0)

    def geom(x):
        th = L.depths_from_logits((x[:K - 1] - 0.5) * 6.0, K, R0, TMIN)
        mats = jnp.argmax(x[K - 1:K - 1 + K * P].reshape(K, P), 1)
        phi = x[K - 1 + K * P:] if mix else jnp.zeros(K)
        return th, mats, phi

    def G_of(x, er):
        th, mats, phi = geom(x)
        v, c, kap = coat_rates(er, mats, phi, P, mix)
        return L.resp(th, v, c, kap, er["lam"], er["tb"], R0)
    return foam, mix, P, d, geom, G_of


def names_of(palette):
    foam, mix = PAL[palette]
    n = ["isomalt", "gelatin", "cocoa_butter"] + ([f"aerated_gelatin_{foam}"] if foam is not None else [])
    return n + (["iso_gel_blend"] if mix else [])


def run(tn, palette, seed, budget=3500):
    foam, mix, P, d, geom, G_of = make(palette)
    er = {k: jnp.asarray(v, jnp.float32) for k, v in L.eater_rates(L.BASE, foam).items()}
    Ct = jnp.asarray(L.Ct_of(tn), jnp.float32)

    def f(x):
        m, l = L.dose_qp(G_of(x, er)[None], Ct[None], iters=400)
        return l, m
    fb = jax.jit(jax.vmap(f))

    class Ev:
        def __init__(s):
            s.d, s.n = d, 0
        def __call__(s, X):
            X = np.clip(np.atleast_2d(np.asarray(X, np.float32)), 0, 1)
            pad = (-len(X)) % 32; Xp = np.concatenate([X, np.repeat(X[-1:], pad, 0)]) if pad else X
            out = np.concatenate([np.asarray(fb(jnp.asarray(Xp[i:i + 32]))[0]) for i in range(0, len(Xp), 32)])[:len(X)]
            s.n += len(X)
            return np.nan_to_num(out.astype(np.float64), nan=1e9)
    t0 = time.time()
    x = jnp.asarray(Bn.m_cmaes(Ev(), budget, seed), jnp.float32)
    th, mats, phi = geom(x)
    G = G_of(x, er)
    m, _ = L.dose_qp(G[None], Ct[None], iters=3000)
    C = np.asarray(jnp.einsum("kta,ka->ta", G, m))
    loss = float(L.loss_np(C, np.asarray(Ct))); f2 = L.f2_np(C, np.asarray(Ct)).tolist()
    # 256 fresh eaters (E20 / E30 test set)
    eaters = RB.sample_cfgs(256, 2027)
    ER = {k: jnp.asarray(v, jnp.float32) for k, v in L.stack_eaters(eaters, foam).items()}
    Ce = np.asarray(jax.jit(jax.vmap(lambda er_: jnp.einsum("kta,ka->ta", G_of(x, er_), m)))(ER))
    Cte = np.stack([L.Ct_of(tn, c.lam) for c in eaters])
    Le, Fe = L.loss_np(Ce, Cte), L.f2_np(Ce, Cte)
    desc = L.to_desc(np.asarray(th), np.asarray(mats), np.asarray(m), names=names_of(palette))
    if mix:
        for k, r in enumerate(desc):
            if r["material"] == "iso_gel_blend":
                r["blend_gelatin_fraction"] = float(phi[k])
    out = dict(target=tn, palette=palette, seed=seed, budget=budget, loss=loss, f2=f2, wall_s=time.time() - t0,
               eaters=dict(p50=float(np.median(Le)), mean=float(Le.mean()), p90=float(np.percentile(Le, 90)),
                           pass_=float((Fe >= 50).all(-1).mean()), pass_each=(Fe >= 50).mean(0).tolist(),
                           losses=Le.tolist(), passed=(Fe >= 50).all(-1).astype(int).tolist()),
               design=desc, C=C.tolist())
    json.dump(out, open(f"runs/v2/e32/pal/{L.SHORT[tn]}_{palette}_s{seed}.json", "w"))
    print(json.dumps(dict(target=tn, palette=palette, seed=seed, loss=loss, f2=f2, pass_=out["eaters"]["pass_"],
                          wall=out["wall_s"])), flush=True)


def grad():
    """d loss*/d log(rate) for the E30 recipes; rates: speeds, chew factors (per material), lam, t_bite."""
    jax.config.update("jax_enable_x64", True)
    out = {}
    for tn in L.TARGETS:
        rec = json.load(open(f"runs/v2/recipes_exact/{tn}_K5.json"))
        th, mats, _ = L.desc_arrays(rec["design"]); th = jnp.asarray(th); mats = jnp.asarray(mats)
        er = L.eater_rates(L.BASE); Ct = jnp.asarray(L.Ct_of(tn))

        def J(p, m=None):
            lv, lc, llam, ltb = p[:3], p[3:6], p[6], p[7]
            G = L.resp(th, jnp.exp(lv)[mats], jnp.exp(lc)[mats], jnp.asarray(er["kap"])[mats], jnp.exp(llam), jnp.exp(ltb), R0)
            if m is None:
                m, _ = L.dose_qp(G[None], Ct[None], iters=4000)
            return O.curve_loss(jnp.einsum("kta,ka->ta", G, jax.lax.stop_gradient(m)), Ct, L.DT), m
        p0 = jnp.asarray(np.log(np.concatenate([er["v"], er["c"], [er["lam"], er["tb"]]])))
        l0, m0 = J(p0)
        g = jax.grad(lambda p: J(p, m0)[0])(p0)
        names = ["v_iso", "v_gel", "v_cb", "c_iso", "c_gel", "c_cb", "lam", "t_bite"]
        # check against re-optimized finite difference (+-5%)
        fd = []
        for i in range(8):
            e = np.zeros(8); e[i] = 0.05
            fd.append(float((J(p0 + e)[0] - J(p0 - e)[0]) / 0.1))
        out[tn] = dict(loss=float(l0), dlogrates={n: float(a) for n, a in zip(names, g)},
                       fd_reopt={n: a for n, a in zip(names, fd)},
                       materials_used=sorted(set(np.asarray(mats).tolist())))
        print(tn, {n: round(float(a), 4) for n, a in zip(names, g)}, flush=True)
    json.dump(out, open("runs/v2/e32/pal_grad.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        for sd in sys.argv[4].split(","):      # several seeds per process: one compilation
            if not os.path.exists(f"runs/v2/e32/pal/{L.SHORT[sys.argv[2]]}_{sys.argv[3]}_s{sd}.json"):
                run(sys.argv[2], sys.argv[3], int(sd), budget=int(sys.argv[5]) if len(sys.argv) > 5 else 3500)
    else:
        grad()
