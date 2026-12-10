"""E32 checks of e32_lib.
  python e32_check.py fwd   (float32) forward = shell_exact on the 4 exact recipes and 50 random designs/eaters;
                            the explicit QP re-optimizes the recipes' doses (must give <= the stored loss)
  python e32_check.py grad  (float64) gradients in thickness, radius and rates vs central finite differences."""
import json, sys
import numpy as np
import jax
X64 = len(sys.argv) > 1 and sys.argv[1] == "grad"
jax.config.update("jax_enable_x64", X64)
import jax.numpy as jnp
import shell_exact as SE, robust as RB, optimize as O
import e32_lib as L

out = {}
cfgs = RB.sample_cfgs(50, 1)
rng = np.random.default_rng(0)
if not X64:
    errs = []
    for tn in L.TARGETS:
        rec = json.load(open(f"runs/v2/recipes_exact/{tn}_K5.json"))
        th, mats, doses = L.desc_arrays(rec["design"])
        er = {k: jnp.asarray(v) for k, v in L.eater_rates(L.BASE).items()}
        G = np.asarray(L.G_mats(jnp.asarray(th), jnp.asarray(mats), er))
        G0 = np.asarray(SE.responses(th.astype(np.float32), mats, L.BASE))
        errs.append(float(np.abs(G - G0).max() / np.abs(G0).max()))
        Ct = L.Ct_of(tn)
        C = np.einsum("kta,ka->ta", G, doses / doses.sum(0))
        m, lq = L.dose_qp(jnp.asarray(G)[None], jnp.asarray(Ct)[None])
        out[tn] = dict(stored=rec["loss"], recomputed=float(L.loss_np(C, Ct)), qp_reopt=float(lq))
    for j, cfg in enumerate(cfgs):
        K = int(rng.integers(2, 8)); z = rng.normal(0, 1.5, K - 1); mats = rng.integers(0, 3, K)
        th = np.asarray(L.depths_from_logits(jnp.asarray(z, jnp.float32), K, t_min=0.2))
        er = {k: jnp.asarray(v) for k, v in L.eater_rates(cfg).items()}
        G = np.asarray(L.G_mats(jnp.asarray(th), jnp.asarray(mats), er))
        G0 = np.asarray(SE.responses(th.astype(np.float32), mats, cfg))
        errs.append(float(np.abs(G - G0).max() / (np.abs(G0).max() + 1e-12)))
    out["forward_max_rel_err"] = max(errs)
else:
    cfg = cfgs[3]; er = L.eater_rates(cfg)
    th = np.array([0.4, 0.6, 0.35, 0.9, 6.0 - 2.25]); mats = np.array([1, 0, 1, 2, 0])
    Ct = jnp.asarray(L.Ct_of("sequential", cfg.lam)); dz = jnp.asarray(rng.random((5, 2)))

    def J(p):
        th_, R, lv, lc, llam, tb = p[:5], p[5], p[6:9], p[9:12], p[12], p[13]
        G = L.resp(th_, jnp.exp(lv)[mats], jnp.exp(lc)[mats], jnp.asarray(er["kap"])[mats], jnp.exp(llam), tb, R)
        return O.curve_loss(jnp.einsum("kta,ka->ta", G, dz), Ct, L.DT)

    p0 = jnp.asarray(np.concatenate([th, [6.0], np.log(er["v"]), np.log(er["c"]), [np.log(er["lam"])], [er["tb"]]]))
    g = np.asarray(jax.grad(J)(p0)); fd = np.zeros_like(g); h = 1e-5
    for i in range(len(p0)):
        e = np.zeros(len(p0)); e[i] = h
        fd[i] = (float(J(p0 + e)) - float(J(p0 - e))) / (2 * h)
    names = ["th%d" % i for i in range(5)] + ["R", "logv_iso", "logv_gel", "logv_cb", "logc_iso", "logc_gel",
                                              "logc_cb", "loglam", "t_bite"]
    out["grad_check"] = {n: [float(a), float(b)] for n, a, b in zip(names, g, fd)}
    out["grad_max_rel_err"] = float(np.max(np.abs(g - fd)) / np.max(np.abs(fd)))
print(json.dumps(out, indent=1))
json.dump(out, open(f"runs/v2/e32/check_{'grad' if X64 else 'fwd'}.json", "w"), indent=1)
