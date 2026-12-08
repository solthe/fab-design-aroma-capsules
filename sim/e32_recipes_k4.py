"""E32a deliverable: 4-coat recipes from the exhaustive enumeration (one dip fewer than the E30 5-coat recipes).

Input -> output: runs/v2/e32/gap/{t3}_K4.json (enumerated + exact-gradient optimum, t_min 0.3) -> exact curves at the
nominal eater (loss, f2, onsets, peaks), the 256 fresh eaters (E20/E30 test set; paired comparison with the E30
K5 recipe) and the 4096-draw thickness tolerance (sigma 0.15, dip-bath and metered doses, e32_tol model)
-> runs/v2/e32/recipes_K4/{target}_K4.json (same format as runs/v2/recipes_exact) and recipes_K4/summary.json."""
import json, os
import numpy as np
import jax, jax.numpy as jnp
import robust as RB
import e32_lib as L, e32_tol as TL

os.makedirs("runs/v2/e32/recipes_K4", exist_ok=True)
eaters = RB.sample_cfgs(256, 2027)
ER = {k: jnp.asarray(v, jnp.float32) for k, v in L.stack_eaters(eaters).items()}
er0 = {k: jnp.asarray(v, jnp.float32) for k, v in L.eater_rates(L.BASE).items()}
EPS = jnp.asarray(np.random.default_rng(424242).standard_normal((4096, 5)), jnp.float32)


def score(desc, tn):
    th, mats, dz = L.desc_arrays(desc); dz = dz / dz.sum(0)
    th, mats, dz = jnp.asarray(th, jnp.float32), jnp.asarray(mats), jnp.asarray(dz, jnp.float32)
    Ct = L.Ct_of(tn); C = np.einsum("kta,ka->ta", np.asarray(L.G_mats(th, mats, er0)), np.asarray(dz))
    on = [float(np.interp(0.1 * C[:, i].max(), np.maximum.accumulate(C[:, i]), L.T_AX)) for i in range(2)]
    Ce = np.asarray(jax.vmap(lambda e: jnp.einsum("kta,ka->ta", L.G_mats(th, mats, e), dz))(ER))
    Cte = np.stack([L.Ct_of(tn, c.lam) for c in eaters])
    Pe = (L.f2_np(Ce, Cte) >= 50).all(-1)
    K = len(desc); eps = EPS[:, :K]
    tol = {}
    for conc in (True, False):
        Cd = np.asarray(jax.vmap(lambda e: jnp.einsum("kta,ka->ta", TL.G_pert(th, mats, e, 0.15, er0, conc), dz))(eps))
        tol["dip_bath" if conc else "metered"] = dict(mean=float(L.loss_np(Cd, Ct[None]).mean()),
                                                     pass_=float((L.f2_np(Cd, Ct[None]) >= 50).all(-1).mean()))
    return dict(loss=float(L.loss_np(C, Ct)), f2=L.f2_np(C, Ct).tolist(), onset=on,
                peak=[float(L.T_AX[np.argmax(C[:, i])]) for i in range(2)],
                eaters=dict(pass_=float(Pe.mean()), p50=float(np.median(L.loss_np(Ce, Cte))), passed=Pe.astype(int).tolist()),
                tol_0p15=tol)


summ = {}
for tn, t3 in L.SHORT.items():
    g = json.load(open(f"runs/v2/e32/gap/{t3}_K4.json"))
    s4 = score(g["enum_design"], tn)
    s5 = score(json.load(open(f"runs/v2/recipes_exact/{tn}_K5.json"))["design"], tn)
    d = L.paired_boot(np.array(s4["eaters"]["passed"], float), np.array(s5["eaters"]["passed"], float))
    rec = dict(target=tn, source="E32a: all 81 material sequences x Sobol starts + exact-gradient L-BFGS (e32_gap.py)",
               solver="shell_exact", t_min=0.3, **{k: v for k, v in s4.items() if k != "eaters"},
               eaters_256=dict(pass_=s4["eaters"]["pass_"], p50=s4["eaters"]["p50"]), design=g["enum_design"])
    json.dump(rec, open(f"runs/v2/e32/recipes_K4/{tn}_K4.json", "w"), indent=1)
    summ[tn] = dict(K4=dict(loss=s4["loss"], f2=s4["f2"], onset=s4["onset"], peak=s4["peak"], eaters=s4["eaters"]["pass_"],
                            eaters_p50=s4["eaters"]["p50"], tol=s4["tol_0p15"]),
                    K5_recipe=dict(loss=s5["loss"], f2=s5["f2"], onset=s5["onset"], peak=s5["peak"], eaters=s5["eaters"]["pass_"],
                                   eaters_p50=s5["eaters"]["p50"], tol=s5["tol_0p15"]),
                    eaters_pass_diff_K4_minus_K5=d,
                    e30_K4_best=min(c["rescored"] for c in g["cmaes"]))
    print(tn, json.dumps({k: (v if k != "K4" and k != "K5_recipe" else {kk: vv for kk, vv in v.items()}) for k, v in summ[tn].items()}), flush=True)
json.dump(summ, open("runs/v2/e32/recipes_K4/summary.json", "w"), indent=1)
