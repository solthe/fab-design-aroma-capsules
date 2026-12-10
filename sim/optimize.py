"""Topology optimizer: sketch target release curves -> capsule design.

    python optimize.py targets/sequential.json --out runs/sequential

Target file (JSON, from sketch.html or by hand). Time in s, y in any units (only the shape matters):
    {"lime":     [[0,0],[3,0],[5,1],[9,0],[60,0]],
     "lavender": [[0,0],[15,0],[20,1],[28,0],[60,0]],
     "amount":   [1.0, 1.0]}          # optional: relative aroma mass (lime, lavender) -> relative intensity

Each curve is rescaled so its area equals what the aroma amount can deliver (mass conservation), so the
curve controls WHEN and the amounts control HOW MUCH. Loss = cumulative-curve mismatch (smooth even when
curves do not overlap) + pointwise mismatch (sharpens shape). Design is annealed from soft to binary
(beta continuation) and the final answer is re-simulated with a hard 0/1 design.
"""
import argparse
import dataclasses
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

import aroma_sim as A

NAMES = ("lime", "lavender")


# ------------------------------------------------------------------ targets
def target_curves(spec, cfg, t):
    """(T, 2) target mouth-air curves from sketched points."""
    amounts = np.asarray(spec.get("amount", [1.0, 1.0]), float)
    out = []
    for i, name in enumerate(NAMES):
        pts = np.asarray(spec[name], float)
        y = np.clip(np.interp(t, pts[:, 0], pts[:, 1]), 0, None)
        area = max(np.trapezoid(y, t), 1e-12)
        # fully released aroma gives  integral C dt = amount / (V * lam)
        out.append(y / area * amounts[i] / (cfg.V_mouth * cfg.lam))
    return np.stack(out, 1)


def curve_loss(C, Ct, dt):
    """Normalized cumulative + pointwise curve mismatch, summed over aromas."""
    cum, cumt = jnp.cumsum(C, 0) * dt, jnp.cumsum(Ct, 0) * dt
    sc = cumt.max(0) + 1e-9
    sp = Ct.max(0) + 1e-9
    return (jnp.mean(((cum - cumt) / sc) ** 2, 0) + 0.5 * jnp.mean(((C - Ct) / sp) ** 2, 0)).sum()


# ------------------------------------------------------------------ design helpers
def init_params(cfg, grid, kind, seed):
    rng = np.random.default_rng(seed)
    if kind == "layers":      # random concentric layering, then free to change
        n = 4
        radii = np.sort(rng.uniform(0.2, 1.0, n - 1)) * cfg.R_cap
        radii = list(radii) + [cfg.R_cap]
        p = A.layered_params(cfg, radii, list(rng.integers(0, cfg.n_mat, n)),
                             list(rng.integers(-1, 2, n)), grid)
        p = jax.tree_util.tree_map(lambda x: 0.5 * x, p)
    else:                     # smooth noise
        p = dict(mat_logits=jnp.zeros((cfg.n_mat, grid["nr"], grid["nz"])),
                 aroma_logits=jnp.zeros((3, grid["nr"], grid["nz"])))
    return jax.tree_util.tree_map(lambda x: x + 0.1 * jnp.asarray(rng.standard_normal(x.shape)), p)


def binarize(params):
    """Hard one-hot design (what you would actually fabricate)."""
    return jax.tree_util.tree_map(
        lambda x: 10.0 * jax.nn.one_hot(jnp.argmax(x, 0), x.shape[0], axis=0), params)


# ------------------------------------------------------------------ optimizer
def optimize(spec, cfg, steps=200, seeds=(0,), init="layers", lr=0.08, beta0=1.0, beta1=8.0, log=print):
    sim, grid = A.make_simulator(cfg)
    t = np.arange(1, cfg.n_out + 1) * cfg.T / cfg.n_out
    dt = t[1] - t[0]
    Ct = jnp.asarray(target_curves(spec, cfg, t))

    def loss_fn(p, beta):
        return curve_loss(sim(p, beta)["C"], Ct, dt)

    vg = jax.jit(jax.value_and_grad(loss_fn))
    hard_loss = jax.jit(lambda p: loss_fn(binarize(p), 8.0))
    best = None
    for seed in seeds:
        p = init_params(cfg, grid, init, seed)
        opt = optax.adam(optax.cosine_decay_schedule(lr, steps))
        st = opt.init(p)
        t0 = time.time()
        for it in range(steps):
            beta = beta0 * (beta1 / beta0) ** (it / max(steps - 1, 1))      # geometric continuation
            l, g = vg(p, beta)
            up, st = opt.update(g, st, p)
            p = optax.apply_updates(p, up)
            if it % 25 == 0 or it == steps - 1:
                log("seed %d it %3d beta %.1f loss %.4f  (%.0fs)" % (seed, it, beta, float(l), time.time() - t0))
        hl = float(hard_loss(p))
        log("seed %d hard-binary loss %.4f" % (seed, hl))
        if best is None or hl < best[0]:
            best = (hl, binarize(p), p, seed)
    hl, hard, soft, seed = best
    return dict(loss=hl, params=hard, soft=soft, seed=seed, t=t, target=np.asarray(Ct), sim=sim, grid=grid)


# ------------------------------------------------------------------ reporting
MAT_NAMES = ("isomalt", "gelatin", "cocoa butter")


def report(res, cfg, outdir, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    out = res["sim"](res["params"], 8.0)
    C = np.asarray(out["C"])
    t, Ct, g = res["t"], res["target"], res["grid"]
    on_t = [float(t[np.argmax(Ct[:, i] >= 0.1 * Ct[:, i].max())]) for i in range(2)]
    on_s = [float(t[np.argmax(C[:, i] >= 0.1 * C[:, i].max())]) for i in range(2)]

    mat = np.argmax(np.asarray(res["params"]["mat_logits"]), 0)
    aro = np.argmax(np.asarray(res["params"]["aroma_logits"]), 0)
    mask = np.asarray(g["phi0"]) > 0.5
    ext = [0, float(g["R"].max()), float(g["Z"].min()), float(g["Z"].max())]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for i, c in enumerate(("tab:green", "tab:purple")):
        ax[0].plot(t, Ct[:, i], "--", c=c, label=NAMES[i] + " target")
        ax[0].plot(t, C[:, i], c=c, label=NAMES[i] + " design")
    ax[0].set(xlabel="t (s)", ylabel="mouth-air conc. (a.u.)", title=title or "release")
    ax[0].legend(fontsize=7)
    cm = np.where(mask, mat, np.nan)
    ax[1].imshow(cm.T, origin="lower", extent=ext, cmap="Pastel1", vmin=0, vmax=8)
    ax[1].set(title="material: " + ", ".join("%d=%s" % (k, n) for k, n in enumerate(MAT_NAMES)), xlabel="r (mm)")
    am = np.where(mask, aro, np.nan)
    ax[2].imshow(am.T, origin="lower", extent=ext, cmap=matplotlib.colors.ListedColormap(["#dddddd", "#4caf50", "#9c27b0"]), vmin=0, vmax=2)
    ax[2].set(title="aroma: gray=none, green=lime, purple=lavender", xlabel="r (mm)")
    for a in ax[1:]:
        a.title.set_fontsize(8)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "design.png"), dpi=120)
    plt.close(fig)
    np.savez(os.path.join(outdir, "design.npz"), **{k: np.asarray(v) for k, v in res["params"].items()})
    summary = dict(loss=res["loss"], seed=res["seed"], onset_target_s=on_t, onset_design_s=on_s,
                   overlap=float(A.overlap(out)))
    json.dump(summary, open(os.path.join(outdir, "summary.json"), "w"), indent=1)
    return summary


def fast_config(**kw):
    """Coarser grid for optimization (cheap forward+backward)."""
    return A.Config(dx=0.15, dt=0.05, n_out=60, **kw)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--out", default="runs/out")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--init", default="layers", choices=["layers", "noise"])
    a = ap.parse_args()
    spec = json.load(open(a.target))
    cfg = fast_config(amounts=tuple(spec.get("amount", [1.0, 1.0])))
    res = optimize(spec, cfg, a.steps, seeds=range(a.seeds), init=a.init)
    print(json.dumps(report(res, cfg, a.out, os.path.basename(a.target)), indent=1))
