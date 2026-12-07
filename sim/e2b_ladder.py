"""E2b: refinement that cannot lose the built design (fix for the E2 snap collapse).

Same as E2 (warm start from the best 6-coat cmaes_bl design, Adam in a bead grid or free voxels), plus:
  * straight-through hardening for the last 30% of the steps: the forward pass simulates the HARD
    (one material, one aroma per cell) design WITHOUT the filter, i.e. what gets built; the gradient
    flows through the soft design;
  * every 10 steps the built design is simulated and the best one is kept, starting with the snapped
    warm start itself, so the result is never worse than where refinement began.
"""
import json, sys, time, dataclasses
import numpy as np, jax, jax.numpy as jnp, optax
import common as Cm, designspaces as DS, optimize as O, aroma_sim as A
from e2_ladder import pool

STEPS, ST_FRAC, CHECK = 300, 0.3, 10


def refine_safe(pr, rep, p0, seed):
    g, cfg = pr.grid, pr.cfg
    if rep == "voxel":
        th = dict(p0); mk = lambda th: th
    else:
        br_mm, bz_mm = (0.8, 0.4) if rep == "bead08" else (1.2, 0.6)
        _, (cr, cz) = DS.bead_shape(g, cfg.dx, br_mm, bz_mm)
        th = dict(m=pool(p0["mat_logits"], cr, cz, g["nr"], g["nz"]),
                  a=pool(p0["aroma_logits"], cr, cz, g["nr"], g["nz"]))
        mk = lambda th: DS.bead_params(th, g, cfg.dx, br_mm, bz_mm)
    sim_soft, _ = A.make_simulator(cfg if rep == "voxel" else dataclasses.replace(cfg, filter_radius=0.0))
    sim_hard, _ = A.make_simulator(dataclasses.replace(cfg, filter_radius=0.0))
    st = lambda p: jax.tree_util.tree_map(lambda x: x + jax.lax.stop_gradient(10.0 * jax.nn.one_hot(
        jnp.argmax(x, 0), x.shape[0], axis=0) - x), p)
    L_soft = lambda th, b: O.curve_loss(sim_soft(mk(th), b)["C"], pr.Ct, pr.dt)
    L_st = lambda th, b: O.curve_loss(sim_hard(st(mk(th)), 8.0)["C"], pr.Ct, pr.dt)
    vg_soft, vg_st = jax.jit(jax.value_and_grad(L_soft)), jax.jit(jax.value_and_grad(L_st))
    built = jax.jit(lambda th: O.curve_loss(sim_hard(DS.hard(mk(th)), 8.0)["C"], pr.Ct, pr.dt))
    th = jax.tree_util.tree_map(lambda x: x + 0.05 * jax.random.normal(jax.random.PRNGKey(seed), x.shape), th)
    best = (float(built(th)), th, 0); start = best[0]
    opt = optax.adam(optax.cosine_decay_schedule(0.05, STEPS)); s_ = opt.init(th)
    n_soft = int(STEPS * (1 - ST_FRAC))
    for k in range(STEPS):
        if k < n_soft:
            _, gr = vg_soft(th, 1.0 * 8.0 ** (k / (n_soft - 1)))
        else:
            _, gr = vg_st(th, 8.0)
        u, s_ = opt.update(gr, s_, th); th = optax.apply_updates(th, u)
        if (k + 1) % CHECK == 0:
            lb = float(built(th))
            if lb < best[0]:
                best = (lb, th, k + 1)
    return DS.hard(mk(best[1])), best[0], start, best[2]


if __name__ == "__main__":
    reps = sys.argv[1].split(",") if len(sys.argv) > 1 else ["bead08", "bead12", "voxel"]
    targets = sys.argv[2].split(",") if len(sys.argv) > 2 else Cm.TARGETS
    res = []
    out = f"runs/v2/e2b_{'_'.join(reps)}_{'_'.join(t[:3] for t in targets)}.json"
    for tn in targets:
        pr = Cm.Problem(tn)
        for s in (0, 1, 2):
            warm = {k: jnp.asarray(v) * 8.0 for k, v in np.load(f"runs/v2/bench/cmaes_bl_K6_{tn}_s{s}.npz").items()}
            for rep in reps:
                t0 = time.time()
                hard, loss, start, kbest = refine_safe(pr, rep, warm, s)
                met = Cm.Problem.metrics(pr, hard); met.pop("C")
                rec = dict(rep=rep, init="warm_shells_safe", target=tn, seed=s, start_built=start, best_step=kbest,
                           wall_s=time.time() - t0, **met)
                res.append(rec)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                                  if k in ("rep", "target", "seed", "loss", "start_built", "best_step", "wall_s")}), flush=True)
                json.dump(res, open(out, "w"), indent=1)
