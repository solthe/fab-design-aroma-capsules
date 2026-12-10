"""E2: does freedom beyond concentric shells help?  (global -> local, course L9)

For each target/seed, start from the best K=6 shell design found by cmaes_bl in E3
(runs/v2/bench/cmaes_bl_K6_<target>_s<seed>.npz) and refine by Adam in a freer representation:
  bead08  printable bead grid 0.8 x 0.4 mm (multi-nozzle extrusion, one aroma per bead)
  bead12  1.2 x 0.6 mm
  voxel   free voxels, 0.45 mm filter (checkpoint E; not directly buildable)
plus the same three from the checkpoint's random-layer initialization (no shell warm start).
All final designs are snapped to one material and one aroma per cell/bead and re-simulated.
"""
import json, sys, time
import numpy as np, jax, jax.numpy as jnp, optax
import common as Cm, designspaces as DS, optimize as O

STEPS = 300


def pool(x, cr, cz, nr, nz):
    """average logits over each bead block (inverse of upsample)."""
    C = x.shape[0]
    br, bz = -(-nr // cr), -(-nz // cz)
    xp = jnp.pad(x, ((0, 0), (0, br * cr - nr), (0, bz * cz - nz)), mode="edge")
    return xp.reshape(C, br, cr, bz, cz).mean((2, 4))


def refine(pr, rep, p0, seed):
    g, cfg = pr.grid, pr.cfg
    if rep == "voxel":
        th = jax.tree_util.tree_map(lambda x: x, p0)
        mk = lambda th: th
        cfg_f = cfg
    else:
        br_mm, bz_mm = (0.8, 0.4) if rep == "bead08" else (1.2, 0.6)
        _, (cr, cz) = DS.bead_shape(g, cfg.dx, br_mm, bz_mm)
        th = dict(m=pool(p0["mat_logits"], cr, cz, g["nr"], g["nz"]),
                  a=pool(p0["aroma_logits"], cr, cz, g["nr"], g["nz"]))
        mk = lambda th: DS.bead_params(th, g, cfg.dx, br_mm, bz_mm)
    # filter only for voxels (beads are buildable by construction)
    import dataclasses, aroma_sim as A
    cfg_use = cfg if rep == "voxel" else dataclasses.replace(cfg, filter_radius=0.0)
    sim, _ = A.make_simulator(cfg_use)
    L = lambda th, b: O.curve_loss(sim(mk(th), b)["C"], pr.Ct, pr.dt)
    vg = jax.jit(jax.value_and_grad(L))
    opt = optax.adam(optax.cosine_decay_schedule(0.05, STEPS)); st = opt.init(th)
    th = jax.tree_util.tree_map(lambda x: x + 0.05 * jax.random.normal(jax.random.PRNGKey(seed), x.shape), th)
    for k in range(STEPS):
        b = 1.0 * 8.0 ** (k / (STEPS - 1))
        l, gr = vg(th, b)
        u, st = opt.update(gr, st, th); th = optax.apply_updates(th, u)
    hard = DS.hard(mk(th))
    C = sim(hard, 8.0)["C"]
    return hard, float(O.curve_loss(C, pr.Ct, pr.dt)), sim


if __name__ == "__main__":
    reps = sys.argv[1].split(",") if len(sys.argv) > 1 else ["bead08", "bead12", "voxel"]
    res = []
    for tn in Cm.TARGETS:
        pr = Cm.Problem(tn)
        for s in (0, 1, 2):
            warm = dict(np.load(f"runs/v2/bench/cmaes_bl_K6_{tn}_s{s}.npz"))
            # graded aroma -> logits at the simulator's beta scale (softmax(8 x) = P)
            warm = {k: jnp.asarray(v) * 8.0 for k, v in warm.items()}
            rng = np.random.default_rng(s)
            cold = O.init_params(pr.cfg, pr.grid, "layers", s)
            for rep in reps:
                for init_name, p0 in (("warm_shells", warm), ("cold_layers", cold)):
                    t0 = time.time()
                    hard, loss, sim = refine(pr, rep, p0, s)
                    met = Cm.Problem.metrics(pr, hard); met.pop("C")
                    rec = dict(rep=rep, init=init_name, target=tn, seed=s, wall_s=time.time() - t0, **met)
                    res.append(rec)
                    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                                      if k in ("rep", "init", "target", "seed", "loss", "onset_err", "wall_s")}), flush=True)
                    json.dump(res, open(f"runs/v2/e2_ladder_{'_'.join(reps)}.json", "w"), indent=1)
