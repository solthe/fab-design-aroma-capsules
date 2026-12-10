"""E17: can a PRINTED bead design with DILUTION INKS make the burst target pass f2?

Coats never pass f2 on burst_then_sustain (E4); E2b's safe bead refinement reached loss 0.030 but
lime f2 stayed at 43-45 (one full-strength aroma per bead). Here each bead carries one material and
one aroma at one of L concentration levels (an ink = material + aroma + dilution):
    L = 1: {1}            (E2b, full strength only)
    L = 2: {1/2, 1}
    L = 3: {1/3, 2/3, 1}
Parameters per bead: material logits m (3), aroma choice logits c (none/lime/lavender), level logits
l (2 aromas x L). Soft phase: expected dose p_i = P(aroma i) * E[level]; last 30% of the steps
straight-through on the HARD (argmax) design; every 10 steps the built design is simulated and the
best kept (never worse than the snapped warm start), exactly as e2b_ladder.refine_safe.
Warm start: the best 6-coat cmaes_bl design of each seed, pooled to beads, levels snapped to the
nearest available level of each bead's relative concentration.
Scored: nominal loss and f2; held-out pass share on a FRESH set RB.sample_cfgs(256, 2027).
"""
import argparse, json, os, time, dataclasses, math
import numpy as np, jax, jax.numpy as jnp, optax
import common as Cm, designspaces as DS, optimize as O, aroma_sim as A, bench as Bn, robust as RB
from e2_ladder import pool
from scipy.optimize import nnls

STEPS, ST_FRAC, CHECK = 300, 0.3, 10
TN = "burst_then_sustain"
REPS = {"bead08": (0.8, 0.4), "bead06": (0.6, 0.3)}


def levels_of(L):
    return jnp.arange(1, L + 1) / L


def make_mk(g, dx, br_mm, bz_mm, L):
    _, (cr, cz) = DS.bead_shape(g, dx, br_mm, bz_mm)
    up = lambda x: jnp.repeat(jnp.repeat(x, cr, axis=-2), cz, axis=-1)[..., :g["nr"], :g["nz"]]
    lev = levels_of(L)

    def doses(th, b):
        s = jax.nn.softmax(b * th["c"], 0)                                    # (3, br, bz)
        lv = jnp.einsum("ilxy,l->ixy", jax.nn.softmax(b * th["l"], 1), lev)  # (2, br, bz)
        p = s[1:] * lv
        return jnp.concatenate([1.0 - p.sum(0, keepdims=True), p], 0)

    def mk(th, b):
        """params for the simulator run at beta = b: aroma logits log(p)/b reproduce p exactly."""
        p = jnp.clip(doses(th, b), 1e-7, 1.0)
        return dict(mat_logits=up(th["m"]), aroma_logits=up(jnp.log(p) / b))
    return mk, doses, (cr, cz)


def hardify(th):
    oh = lambda x, ax: 10.0 * jax.nn.one_hot(jnp.argmax(x, ax), x.shape[ax], axis=ax)
    return dict(m=oh(th["m"], 0), c=oh(th["c"], 0), l=oh(th["l"], 1))


def warm_start(pr, s, cr, cz, L):
    g = pr.grid
    p0 = {k: jnp.asarray(v) for k, v in np.load(f"runs/v2/bench/cmaes_bl_K6_{TN}_s{s}.npz").items()}
    m = pool(p0["mat_logits"] * 8.0, cr, cz, g["nr"], g["nz"])
    pv = jax.nn.softmax(8.0 * p0["aroma_logits"], 0)                          # voxel dose fractions
    w = (g["phi0"] * g["Vw"])[None]
    pb = pool(pv * w, cr, cz, g["nr"], g["nz"]) / (pool(w, cr, cz, g["nr"], g["nz"]) + 1e-12)
    c = jnp.log(pb + 1e-3)
    rel = pb[1:] / (pb[1:].max((1, 2), keepdims=True) + 1e-12)                # relative concentration
    lev = levels_of(L)
    l = -((lev[None, :, None, None] - rel[:, None]) ** 2) / 0.02             # nearest level dominates
    return dict(m=m, c=c, l=l)


def refine(pr, rep, L, s):
    g, cfg = pr.grid, pr.cfg
    br_mm, bz_mm = REPS[rep]
    mk, doses, (cr, cz) = make_mk(g, cfg.dx, br_mm, bz_mm, L)
    sim, _ = A.make_simulator(dataclasses.replace(cfg, filter_radius=0.0))
    st = lambda th: jax.tree_util.tree_map(lambda x, h: x + jax.lax.stop_gradient(h - x), th, hardify(th))
    L_soft = lambda th, b: O.curve_loss(sim(mk(th, b), b)["C"], pr.Ct, pr.dt)
    L_st = lambda th, b: O.curve_loss(sim(mk(st(th), 8.0), 8.0)["C"], pr.Ct, pr.dt)
    vg_soft, vg_st = jax.jit(jax.value_and_grad(L_soft)), jax.jit(jax.value_and_grad(L_st))
    built = jax.jit(lambda th: O.curve_loss(sim(mk(hardify(th), 8.0), 8.0)["C"], pr.Ct, pr.dt))
    th = warm_start(pr, s, cr, cz, L)
    snapped = float(built(th))
    th = jax.tree_util.tree_map(lambda x: x + 0.05 * jax.random.normal(jax.random.PRNGKey(s), x.shape), th)
    best = (float(built(th)), th, 0)
    if snapped < best[0]:
        best = (snapped, warm_start(pr, s, cr, cz, L), 0)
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
    thh = hardify(best[1])
    params = mk(thh, 8.0)
    mat = np.asarray(jnp.argmax(thh["m"], 0)); aro = np.asarray(jnp.argmax(thh["c"], 0))
    lvl = np.asarray(jnp.argmax(thh["l"], 1))                                 # (2, br, bz)
    lv_map = np.where(aro == 1, lvl[0], np.where(aro == 2, lvl[1], 0))
    return params, dict(snapped=snapped, best=best[0], best_step=best[2]), (mat, aro, lv_map)


def gcode(mat, aro, lvl, L, bead_r, bead_z, R=6.0, feed=600):
    """Ring G-code with dilution inks (same path logic as fabricate.bead_gcode; ink = material +
    aroma + level). Bead maps index (ring j, layer k) over the full sphere height."""
    MATS = ("isomalt", "gelatin", "cocoa_butter"); AROS = ("none", "lime", "lavender")
    nr, nz = mat.shape
    key = lambda j, k: (int(mat[j, k]), int(aro[j, k]), int(lvl[j, k]) if aro[j, k] else 0)
    used = set()
    for k in range(nz):
        zc = -R + (k + 0.5) * bead_z
        for j in range(nr):
            if ((j + 0.5) * bead_r) ** 2 + zc ** 2 <= R * R:
                used.add(key(j, k))
    inks = sorted(used); tool_of = {kk: i for i, kk in enumerate(inks)}
    name = lambda m, a, l: f"{MATS[m]}+{AROS[a]}" + (f"@{(l + 1)}/{L}" if a else "")
    lines = ["; aroma capsule (burst), bead-ring print with dilution inks, generated by e17_bead_burst.py",
             f"; bead {bead_r} mm x {bead_z} mm; inks: " + ", ".join(f"T{i}={name(*kk)}" for kk, i in tool_of.items()),
             "G21 ; mm", "G90 ; absolute", "M83 ; relative extrusion"]
    tool, length, changes, rings = None, 0.0, 0, 0
    for half, zs in (("bottom", range(nz // 2 - 1, -1, -1)), ("top", range(nz // 2, nz))):
        lines.append(f"; ---- {half} hemisphere, printed flat side down")
        for layer_k, k in enumerate(zs):
            zc = -R + (k + 0.5) * bead_z
            lines.append(f"G1 Z{(layer_k + 1) * bead_z:.3f} F300 ; layer {layer_k + 1} (capsule z = {zc:+.2f} mm)")
            for j in range(nr - 1, -1, -1):
                r = (j + 0.5) * bead_r
                if r * r + zc * zc > R * R:
                    continue
                if tool != tool_of[key(j, k)]:
                    tool = tool_of[key(j, k)]; changes += 1; lines.append(f"T{tool}")
                if j == 0:
                    lines += [f"G1 X0 Y0 F{feed}", "G1 E0.2 ; center dot"]; continue
                circ = 2 * math.pi * r
                e = circ * bead_r * bead_z / (math.pi * 0.875 ** 2)
                lines += [f"G0 X{r:.3f} Y0", f"G2 X{r:.3f} Y0 I{-r:.3f} J0 E{e:.4f} F{feed} ; ring r={r:.2f}"]
                length += circ; rings += 1
    stats = dict(inks=len(inks), tool_changes=changes, rings=rings, path_mm=round(length, 1),
                 print_min=round(length / feed + changes * 0.25, 1))
    return "\n".join(lines) + "\nM2\n", stats


# ------------------------------------------------------------------ physical bound (mode --bound)
# Best achievable lime f2 when the shortest release 'note' lasts Tr s: release profiles are
# non-negative combinations of boxes of width Tr (a layer of thickness l eroding at v releases over
# l / v), passed through the mouth's first-order clearance lam; NNLS on the f2 points with the
# total-mass constraint. Tr = 0: instantaneous release (pure clearance bound).
def bound(Tr, lam, sub=10):
    pr = Cm.Problem("burst_then_sustain", dataclasses.replace(Cm.lit_fast(), lam=lam))
    t, dt, Ct = pr.t, pr.dt, np.asarray(pr.Ct)
    h = dt / sub; tf = np.arange(0, t[-1] + 1e-9, h)
    starts = np.arange(0, t[-1], dt / 2)
    cols = []
    for s0 in starts:
        r = ((tf >= s0) & (tf < s0 + max(Tr, h))).astype(float); r /= r.sum()        # unit mass
        C = np.zeros_like(tf); c = 0.0
        for k in range(len(tf)):
            c = c * np.exp(-lam * h) + r[k] / h * h
            C[k] = c
        cols.append(np.interp(t, tf, C))
    G = np.array(cols).T
    sel = np.arange(len(t))[(np.abs(t / 5 - np.round(t / 5)) < 1e-6)]
    cumt = np.cumsum(Ct[:, 0]) * dt
    M = np.cumsum(G, 0) * dt * 100 / cumt[-1]; b = 100 * cumt / cumt[-1]
    A = np.vstack([M[sel], 1e3 * M[-1:]]); y = np.concatenate([b[sel], 1e3 * b[-1:]])
    x, _ = nnls(A, y); d = M[sel] @ x - b[sel]
    return float(50 * np.log10(100 / np.sqrt(1 + np.mean(d ** 2))))




def run_bound():
    vmax = 0.08                                   # gelatin, the fastest coat material before the bite
    rows = []
    for ell in (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.8):
        Tr = ell / vmax
        row = dict(ell_mm=ell, Tr_s=Tr, f2_nominal=bound(Tr, 0.2), f2_lam=[bound(Tr, l) for l in (0.1, 0.3, 0.5)])
        rows.append(row); print(json.dumps(row), flush=True)
    json.dump(rows, open("runs/v2/e17_bound.json", "w"), indent=1)


def run_heldout():
    """Fresh held-out set RB.sample_cfgs(256, 2027): bead designs (all runs) vs coat baselines."""
    import glob, e15_design_space as E15
    pr = Cm.Problem(TN)
    names, plist = [], []
    for f in sorted(glob.glob("runs/v2/e17_bead0*_L*_s*.npz")):
        z = np.load(f); names.append(os.path.basename(f)[4:-4])
        plist.append(dict(mat_logits=jnp.asarray(z["mat_logits"]), aroma_logits=jnp.asarray(z["aroma_logits"])))
    for s in (0, 1, 2):
        names.append(f"coats_cmaes_bl_K6_s{s}")
        plist.append({k: jnp.asarray(v) for k, v in np.load(f"runs/v2/bench/cmaes_bl_K6_{TN}_s{s}.npz").items()})
    names.append("coats_recipe_K5")
    plist.append(E15.desc_to_params(json.load(open(f"runs/v2/recipes/{TN}_K5.json"))["design"], pr.grid))
    L0, F0 = RB.evaluate(plist, TN, [Cm.lit_fast()])
    L, F = RB.evaluate(plist, TN, RB.sample_cfgs(256, 2027))
    P = (F >= 50).all(-1)
    out = {n: dict(nominal_loss=float(L0[i, 0]), nominal_f2=F0[i, 0].tolist(), heldout_p50=float(np.median(L[i])),
                   heldout_pass=float(P[i].mean()), heldout_pass_lime=float((F[i, :, 0] >= 50).mean()))
           for i, n in enumerate(names)}
    for n, r in out.items():
        print(n, json.dumps({k: (round(v, 4) if isinstance(v, float) else [round(u, 1) for u in v]) for k, v in r.items()}), flush=True)
    json.dump(out, open("runs/v2/e17_heldout.json", "w"), indent=1)


if __name__ == "__main__":
    import sys
    if "--bound" in sys.argv:
        run_bound(); sys.exit()
    if "--heldout" in sys.argv:
        run_heldout(); sys.exit()
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", default="bead08")
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    pr = Cm.Problem(TN)
    res = []
    out = f"runs/v2/e17_{a.rep}_L{a.L}.json"
    for s in a.seeds:
        t0 = time.time()
        params, info, (mat, aro, lvl) = refine(pr, a.rep, a.L, s)
        met = Bn.metrics_from_out(pr, pr.sim_j(params)); met.pop("C")
        rec = dict(rep=a.rep, L=a.L, seed=s, wall_s=time.time() - t0, **info, **met,
                   n_inks=int(len({(int(m), int(x), int(l)) for m, x, l in zip(mat.ravel(), aro.ravel(), lvl.ravel())})))
        np.savez(f"runs/v2/e17_{a.rep}_L{a.L}_s{s}.npz", mat=mat, aro=aro, lvl=lvl,
                 **{k: np.asarray(v) for k, v in params.items()})
        res.append(rec)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                          if k in ("rep", "L", "seed", "snapped", "loss", "f2", "best_step", "wall_s", "n_inks")}), flush=True)
        json.dump(res, open(out, "w"), indent=1)
