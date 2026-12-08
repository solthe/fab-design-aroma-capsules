"""E32a: does CMA-ES (cmaes_bl, E30 core) leave loss on the table? Exhaustive material enumeration + exact-gradient
thickness polish on the exact solver.

Input -> output: target, K (t_min 0.3, nominal eater, one uniform dose per coat as in the E30 recipes) ->
for EVERY material sequence (3^K): 64 Sobol starts of the K-1 thickness logits (exact_bl mapping), batched;
the best starts are polished by L-BFGS-B with the EXACT gradient (e32_lib: implicit-function bite clock;
Danskin: the optimal doses are held fixed when differentiating the QP value) -> best design per sequence and
overall. Baselines: the 10 E30 cmaes_bl seeds (3500 designs each), re-scored with the same dose QP, and the same
10 designs polished by L-BFGS with their materials fixed. K <= 3 also gets a dense thickness grid (exhaustive
up to the grid step) as an independent check of the polish.
usage: python e32_gap.py TARGET K  ->  runs/v2/e32/gap/{t3}_K{K}.json"""
import itertools, json, sys, time, glob, os
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from scipy.optimize import minimize
from scipy.stats import qmc
import optimize as O
import e32_lib as L

tn, K = sys.argv[1], int(sys.argv[2])
TMIN, R = 0.3, L.BASE.R_cap
N1 = 64
t3 = L.SHORT[tn]
os.makedirs("runs/v2/e32/gap", exist_ok=True)
OUTF = f"runs/v2/e32/gap/{t3}_K{K}.json"
if os.path.exists(OUTF) or os.path.exists(OUTF + ".running"):      # a second queue runs the list backwards
    sys.exit(0)
open(OUTF + ".running", "w").write(str(os.getpid()))
er = {k: jnp.asarray(v) for k, v in L.eater_rates(L.BASE).items()}
Ct = jnp.asarray(L.Ct_of(tn))


def loss_of(th, mats):
    G = L.G_mats(th, mats, er)
    m, _ = L.dose_qp(jax.lax.stop_gradient(G)[None], Ct[None], iters=1500)
    m = jax.lax.stop_gradient(m)
    return O.curve_loss(jnp.einsum("kta,ka->ta", G, m), Ct, L.DT), m


val_z = lambda z, mats: loss_of(L.depths_from_logits(z, K, R, TMIN), mats)[0]
vb = jax.jit(jax.vmap(val_z))
vg = jax.jit(jax.value_and_grad(val_z))
th_m = jax.jit(lambda z, mats: loss_of(L.depths_from_logits(z, K, R, TMIN), mats))


def polish(z0, mats, maxiter=200):
    mats_j = jnp.asarray(mats)
    f = lambda z: tuple(np.asarray(a, np.float64) for a in vg(jnp.asarray(z), mats_j))
    r = minimize(f, np.asarray(z0, np.float64), jac=True, method="L-BFGS-B", bounds=[(-9, 9)] * (K - 1),
                 options=dict(maxiter=maxiter, ftol=1e-12, gtol=1e-9))
    return r.x, float(r.fun), int(r.nfev)


def z_of_th(th):
    frac = np.clip((np.asarray(th) - TMIN) / (R - K * TMIN), 1e-7, None)
    return np.clip(np.log(frac[:-1]) - np.log(frac[-1]), -9, 9)


t0 = time.time()
seqs = np.array(list(itertools.product(range(3), repeat=K)))
Z = (qmc.Sobol(K - 1, seed=0).random(N1) - 0.5) * 6.0 if K > 1 else np.zeros((N1, 0))
# stage 1: Sobol scan of every sequence
allz = np.repeat(Z[None], len(seqs), 0).reshape(-1, K - 1); allm = np.repeat(seqs, N1, 0)
V = np.empty(len(allz))
for i in range(0, len(allz), 512):
    zb, mb = allz[i:i + 512], allm[i:i + 512]; pad = 512 - len(zb)
    if pad:
        zb = np.concatenate([zb, np.repeat(zb[-1:], pad, 0)]); mb = np.concatenate([mb, np.repeat(mb[-1:], pad, 0)])
    V[i:i + 512] = np.asarray(vb(jnp.asarray(zb), jnp.asarray(mb)))[:512 - pad]
V = V.reshape(len(seqs), N1)
s1 = V.min(1)
print(f"stage 1 done {time.time() - t0:.0f}s  best {s1.min():.5f}", flush=True)
# stage 2: polish (top 20% of sequences: 6 starts; the rest: 2 starts)
order = np.argsort(s1); top = set(order[:max(1, len(seqs) // 5)].tolist())
per_seq = []; nfev = 0
for si, mats in enumerate(seqs):
    starts = np.argsort(V[si])[:6 if si in top else 2]
    best = (np.inf, None)
    for j in starts:
        z, f, ne = polish(Z[j], mats); nfev += ne
        if f < best[0]:
            best = (f, z)
    per_seq.append(dict(mats=mats.tolist(), sobol=float(s1[si]), polished=best[0], z=best[1].tolist()))
print(f"stage 2 done {time.time() - t0:.0f}s nfev {nfev}", flush=True)
ib = int(np.argmin([p["polished"] for p in per_seq]))
gb = per_seq[ib]
th_b = np.asarray(L.depths_from_logits(jnp.asarray(gb["z"]), K, R, TMIN))
l_b, m_b = th_m(jnp.asarray(gb["z"]), jnp.asarray(gb["mats"]))
res = dict(target=tn, K=K, t_min=TMIN, n_seq=len(seqs), N1=N1, wall_s=time.time() - t0, nfev_polish=nfev,
           enum_best=float(l_b), enum_design=L.to_desc(th_b, gb["mats"], np.asarray(m_b)),
           per_seq=per_seq)
# dense grid for K <= 3 (exhaustive up to the step), thicknesses directly
if K in (2, 3):
    step = 0.01 if K == 2 else 0.04
    vth = jax.jit(jax.vmap(lambda th, mats: loss_of(th, mats)[0]))
    a = np.arange(TMIN, R - (K - 1) * TMIN + 1e-9, step)
    if K == 2:
        TH = np.stack([a, R - a], 1)
    else:
        A1, A2 = np.meshgrid(a, a, indexing="ij"); ok = (R - A1 - A2) >= TMIN - 1e-9
        TH = np.stack([A1[ok], A2[ok], R - A1[ok] - A2[ok]], 1)
    gbest = (np.inf, None, None)
    for mats in seqs:
        vals = []
        for i in range(0, len(TH), 1024):
            tb = TH[i:i + 1024]; pad = 1024 - len(tb)
            if pad:
                tb = np.concatenate([tb, np.repeat(tb[-1:], pad, 0)])
            vals.append(np.asarray(vth(jnp.asarray(tb), jnp.asarray(np.repeat(mats[None], 1024, 0))))[:1024 - pad])
        vals = np.concatenate(vals); j = int(np.argmin(vals))
        if vals[j] < gbest[0]:
            gbest = (float(vals[j]), TH[j].tolist(), mats.tolist())
    res["grid"] = dict(step=step, n_points=int(len(TH) * len(seqs)), best=gbest[0], th=gbest[1], mats=gbest[2])
    print(f"grid done {time.time() - t0:.0f}s best {gbest[0]:.5f}", flush=True)
# baselines: the E30 cmaes_bl seeds, rescored and polished
base = []
for f in sorted(glob.glob(f"runs/v2/e30/core/{t3}_K{K}_t0.3_n1_s*.json")):
    r = json.load(open(f))
    th, mats, _ = L.desc_arrays(r["design"])
    z0 = z_of_th(th)
    l0 = float(th_m(jnp.asarray(z0), jnp.asarray(mats))[0])
    z, f1, _ = polish(z0, mats)
    base.append(dict(seed=r["seed"], stored=r["loss"], rescored=l0, polished=f1, mats=mats.tolist()))
res["cmaes"] = base
if base:
    res["summary"] = dict(enum_best=res["enum_best"], cmaes_best=min(b["rescored"] for b in base),
                          cmaes_median=float(np.median([b["rescored"] for b in base])),
                          polished_best=min(b["polished"] for b in base),
                          polished_median=float(np.median([b["polished"] for b in base])),
                          grid_best=res.get("grid", {}).get("best"))
    print(json.dumps(res["summary"]), flush=True)
json.dump(res, open(OUTF, "w"), indent=1); os.remove(OUTF + ".running")
print(f"done {time.time() - t0:.0f}s", flush=True)
