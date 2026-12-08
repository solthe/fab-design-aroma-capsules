"""R2-6: manufacturing tolerance and fresh eaters for relax-and-round sequential designs vs the E30 recipe.

Input -> output: designs (E30 5-coat recipe; round-1 all-gelatin relax-and-round K 5; round-2 polished K 5 if
present) -> doses by the exact QP at the nominal eater -> E32b error model (e32_tol.G_pert: core CV 2%, coat CV
sigma, dip-bath 'conc' or metered 'mass' doses), 4096 draws (same seeds as E32b) at the nominal eater, and the
256 test eaters (RB.sample_cfgs(256, 2027)) without error, with sigma 0.15 bath and 0.15 metered (same
eater-noise seed as E32b) -> mean loss, P(pass f2 >= 50 both aromas).
Output: runs/v2/novelty/r2_tol.json"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax, jax.numpy as jnp
import e32_tol as T, e32_lib as L, robust as RB

tn = "sequential"; Ct = L.Ct_of(tn)
designs = {}
th, mats, doses = L.desc_arrays(json.load(open(f"runs/v2/recipes_exact/{tn}_K5.json"))["design"])
designs["recipe_e30"] = (th, mats, doses / doses.sum(0, keepdims=True))
cand = {"r1_allgel_K5": (np.array([0.35, 0.75, 0.3, 0.55, 4.05]), np.ones(5, int))}
if os.path.exists("runs/v2/novelty/r2_round_seq.json"):
    for run in json.load(open("runs/v2/novelty/r2_round_seq.json"))["runs"]:
        if run["K"] == 5:
            cand["r2_polished_K5"] = (np.array(run["polished"]["th"]), np.array(run["polished"]["mats"]))
            cand["r2_rounded_K5"] = (np.array(run["rounded"]["th"]), np.array(run["rounded"]["mats"]))
er32 = {k: jnp.asarray(v, jnp.float32) for k, v in L.eater_rates(L.BASE).items()}
for name, (th_, m_) in cand.items():
    G = L.G_mats(jnp.asarray(th_, jnp.float32), jnp.asarray(m_), er32)
    m, _ = L.dose_qp(G[None], jnp.asarray(Ct, jnp.float32)[None], (1.0, 1.0), iters=3000)
    designs[name] = (th_, m_, np.asarray(m))

N = 4096
EPS = jnp.asarray(np.random.default_rng(424242).standard_normal((N, 5)), jnp.float32)
eaters = RB.sample_cfgs(256, 2027)
ER = {k: jnp.asarray(v, jnp.float32) for k, v in L.stack_eaters(eaters).items()}
EPS_E = jnp.asarray(np.random.default_rng(434343).standard_normal((256, 5)), jnp.float32)
Cte = np.stack([L.Ct_of(tn, c.lam) for c in eaters])


def draws(th, mats, doses, sig, conc):
    f = jax.jit(jax.vmap(lambda e: jnp.einsum("kta,ka->ta", T.G_pert(th, mats, e, sig, T.er0, conc), doses)))
    return np.concatenate([np.asarray(f(EPS[i:i + 512])) for i in range(0, N, 512)])


def eat(th, mats, doses, sig, conc):
    f = jax.jit(jax.vmap(lambda er, e: jnp.einsum("kta,ka->ta", T.G_pert(th, mats, e, sig, er, conc), doses)))
    return np.asarray(f(ER, EPS_E))


res = {}
for name, (th, mats, doses) in designs.items():
    th, mats, doses = jnp.asarray(th, jnp.float32), jnp.asarray(mats), jnp.asarray(doses, jnp.float32)
    r = dict(th=np.asarray(th).round(3).tolist(), mats=np.asarray(mats).tolist())
    for key, sig, conc in [("nominal", 0.0, True), ("bath_0.05", 0.05, True), ("bath_0.15", 0.15, True),
                           ("metered_0.15", 0.15, False)]:
        C = draws(th, mats, doses, sig, conc)
        Lr = L.loss_np(C, Ct[None]); F = L.f2_np(C, Ct[None])
        r[key] = dict(mean=float(Lr.mean()), pass_=float((F >= 50).all(-1).mean()))
    for key, sig, conc in [("eaters", 0.0, True), ("eaters_bath_0.15", 0.15, True), ("eaters_metered_0.15", 0.15, False)]:
        C = eat(th, mats, doses, sig, conc)
        Lr = L.loss_np(C, Cte); F = L.f2_np(C, Cte); ok = (F >= 50).all(-1)
        r[key] = dict(median=float(np.median(Lr)), pass_=float(ok.mean()), passed=ok.astype(int).tolist())
    res[name] = r
    print(name, {k: v for k, v in r.items() if isinstance(v, dict) and "passed" not in v},
          {k: v["pass_"] for k, v in r.items() if isinstance(v, dict) and "passed" in v}, flush=True)
# paired bootstrap of eater pass share vs the recipe
rng = np.random.default_rng(7)
for name in res:
    if name == "recipe_e30":
        continue
    for key in ("eaters", "eaters_bath_0.15", "eaters_metered_0.15"):
        a = np.array(res[name][key]["passed"]); b = np.array(res["recipe_e30"][key]["passed"])
        bs = [np.mean(a[i] - b[i]) for i in (rng.integers(0, 256, 256) for _ in range(2000))]
        res[name][key]["diff_vs_recipe"] = [float(np.mean(a - b)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
json.dump(res, open("runs/v2/novelty/r2_tol.json", "w"), indent=1)
