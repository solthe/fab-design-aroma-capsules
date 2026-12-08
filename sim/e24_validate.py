"""E24 validation of the 3D simulator (aroma3d.py).

  1. analytic spheres: released fraction vs closed form (no bite, smooth bite, two materials);
     symmetry check (octant vs full domain)
  2. grid convergence of 3D concentric multi-coat capsules (5-coat recipes) at 5 resolutions
  3. agreement with the axisymmetric aroma_sim on the SAME concentric designs (5-coat recipes and the
     unique cmaes_bl 6-coat designs of runs/v2/bench_fast6.jsonl): loss, f2, onsets, runtime

usage: python e24_validate.py [--quick]   -> runs/v2/e24/validate.json
"""
import argparse, dataclasses, json, os, sys, time
import numpy as np
import jax, jax.numpy as jnp

import aroma_sim as A
import common as Cm
import bench as B
import aroma3d as A3

OUT = "runs/v2/e24"


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ 1. analytic
def analytic(dxs):
    rows = []
    cfgL = Cm.lit_fast()
    for case in ("gelatin_nobite", "gelatin_bite", "gelatin_over_cocoa_bite"):
        for dx in dxs:
            chew = (1.0, 1.0, 1.0) if case == "gelatin_nobite" else cfgL.chew
            cfg = A3.Config3D(dx=dx, chew=chew, T=60.0)
            sim, g = A3.make_simulator(cfg)
            mat = np.full(g["shape"], 1, np.int32)
            L1 = 1.5
            if case == "gelatin_over_cocoa_bite":
                mat[g["depth"] >= L1] = 2
            load = np.ones((2,) + g["shape"], np.float32)
            t0 = time.time(); o = sim(mat, load); jax.block_until_ready(o["C"]); wall = time.time() - t0
            t0 = time.time(); o = sim(mat, load); jax.block_until_ready(o["C"]); wall = time.time() - t0
            tf = o["tfine"]; M = np.asarray(o["Mfine"])[:, 0]
            R = cfg.R_cap
            Wg = np.asarray(A3.warp(jnp.asarray(tf), cfg.chew[1], cfg))
            xg = cfg.speeds[1] * Wg                                    # front depth in gelatin
            if case == "gelatin_over_cocoa_bite":
                # time the front reaches L1, then continue in cocoa butter with its own warp
                t1 = float(A3.warp_inv(jnp.float32(L1 / cfg.speeds[1]), cfg.chew[1], cfg))
                Wc = np.asarray(A3.warp(jnp.asarray(tf), cfg.chew[2], cfg))
                Wc1 = float(A3.warp(jnp.float32(t1), cfg.chew[2], cfg))
                x = np.where(xg <= L1, xg, L1 + cfg.speeds[2] * (Wc - Wc1))
            else:
                x = xg
            ex = 1 - (1 - np.clip(x / R, 0, 1)) ** 3
            err = np.abs(M - ex)
            rows.append(dict(case=case, dx=dx, shape=list(g["shape"]), iters=int(o["iters"]), wall_s=wall,
                             max_err=float(err.max()), mean_err=float(err.mean()),
                             M60=float(M[-1]), M60_exact=float(ex[-1])))
            log("analytic", rows[-1])
    # symmetry: octant vs full domain at dx 0.2 on a 5-coat recipe
    rec = json.load(open("runs/v2/recipes/sequential_K5.json"))
    Cs = []
    for sym in ((True, True, True), (False, False, False)):
        cfg = A3.Config3D.from_2d(cfgL, dx=0.2, sym=sym)
        sim, g = A3.make_simulator(cfg)
        mat, load = A3.shells_fields(rec["design"], g)
        Cs.append(np.asarray(sim(mat, load)["C"]))
    sym_err = float(np.abs(Cs[0] - Cs[1]).max() / np.abs(Cs[1]).max())
    log("symmetry octant vs full, max rel diff", sym_err)
    return rows, sym_err


def buried_exact(tf, cfg, a=1.25, b=1.75, R=6.0):
    """All-gelatin sphere, lime only in depths [a, b]: exact released fraction of lime (smooth bite)."""
    W = np.asarray(A3.warp(jnp.asarray(tf, jnp.float32), cfg.chew[1], cfg))
    x = cfg.speeds[1] * W
    vol = lambda d: (R - np.clip(d, 0, R)) ** 3          # volume (x 4pi/3) deeper than d
    return (vol(a) - vol(np.clip(x, a, b))) / (vol(a) - vol(b))


def t10(tf, M):
    return float(np.interp(0.1, M, tf))


def analytic_buried(dx3, dx2):
    """Buried lime layer at 1.25-1.75 mm in an all-gelatin sphere, literature bite: 3D and 2D vs exact."""
    rows = []
    cfgL = Cm.lit_fast()
    for dx in dx3:
        cfg = A3.Config3D.from_2d(cfgL, dx=dx)
        sim, g = A3.make_simulator(cfg)
        mat = np.full(g["shape"], 1, np.int32)
        load = np.zeros((2,) + g["shape"], np.float32)
        d = g["depth"]; load[0][(d >= 1.25) & (d < 1.75)] = 1.0; load[1] = 1.0
        o = sim(mat, load); tf = o["tfine"]; M = np.asarray(o["Mfine"])[:, 0]
        ex = buried_exact(tf, cfg)
        rows.append(dict(solver="3D", dx=dx, max_err=float(np.abs(M - ex).max()), t10=t10(tf, M), t10_exact=t10(tf, ex),
                         t50=float(np.interp(0.5, M, tf)), t50_exact=float(np.interp(0.5, ex, tf))))
        log("buried", rows[-1])
    for dx in dx2:
        cfg = dataclasses.replace(cfgL, dx=dx, filter_radius=0.0, dt=min(0.05, dx / 2), n_out=600)
        sim, grid = A.make_simulator(cfg)
        layer = (cfg.R_cap - np.asarray(grid["rho"]))
        lay = ((layer >= 1.25) & (layer < 1.75)).astype(np.float32)
        ml = np.zeros((3,) + lay.shape, np.float32); ml[1] = 10.0
        al = np.zeros((3,) + lay.shape, np.float32)
        al[1] = np.log(np.clip(lay, 1e-6, 1)) / 8.0; al[0] = np.log(np.clip(1 - lay, 1e-6, 1)) / 8.0
        al[2] = -1e3
        o = jax.jit(lambda p: sim(p, 8.0))(dict(mat_logits=jnp.asarray(ml), aroma_logits=jnp.asarray(al)))
        tt = np.concatenate([[0.0], np.asarray(o["t"])]); M = np.concatenate([[0.0], np.asarray(o["M"])[:, 0]])
        ex = buried_exact(tt, A3.Config3D.from_2d(cfgL))
        rows.append(dict(solver="2D aroma_sim", dx=dx, max_err=float(np.abs(M - ex).max()), t10=t10(tt, M),
                         t10_exact=t10(tt, ex), t50=float(np.interp(0.5, M, tt)), t50_exact=float(np.interp(0.5, ex, tt))))
        log("buried", rows[-1])
    return rows


def run_eikonal2d(D, probs, nrs=(60, 120)):
    import check_independent as CI
    from indep import eikonal as EK
    res = {}
    for nr in nrs:
        p = EK.Params(nr=nr); g = EK.Grid(p)
        for d in D:
            pr = probs[d["target"]]
            pm, pa = CI.maps_from_design(d["design"], g)
            t0 = time.time(); o = EK.simulate(pm, pa, g); I = np.asarray(o["I"]).T / pr.cfg.lam; w = time.time() - t0
            te = np.arange(I.shape[0]) * p.dt_out
            C = np.stack([np.interp(pr.t, te, I[:, k]) for k in range(2)], 1)
            m = B.metrics_from_out(pr, dict(C=jnp.asarray(C)))
            res[(d["name"], 6.0 / nr)] = dict(summ(m), wall_s=w)
            log("EK2D", d["name"], nr, round(m["loss"], 5), [round(x, 2) for x in m["f2"]], [round(x, 2) for x in m["onset"]])
    return res


# ------------------------------------------------------------------ designs
def designs():
    out = []
    for tn in Cm.TARGETS:
        r = json.load(open(f"runs/v2/recipes/{tn}_K5.json"))
        out.append(dict(name=f"{tn}/recipe_K5", target=tn, design=r["design"], ref_loss=r["loss"]))
    seen = set()
    for l in open("runs/v2/bench_fast6.jsonl"):
        r = json.loads(l)
        if r["method"] != "cmaes_bl":
            continue
        key = (r["target"], json.dumps(r["design"]))
        if key in seen:
            continue
        seen.add(key)
        out.append(dict(name=f"{r['target']}/cmaes_bl_s{r['seed']}", target=r["target"], design=r["design"],
                        ref_loss=r["loss"]))
    return out


def summ(m):
    return dict(loss=m["loss"], f2=m["f2"], onset=m["onset"], released_air=m["released_air"], C=m["C"])


def run_2d(D, dxs, probs):
    res = {}
    for dx in dxs:
        cfg = dataclasses.replace(Cm.lit_fast(), dx=dx, filter_radius=0.0, dt=min(0.05, dx / 2))
        sim, grid = A.make_simulator(cfg)
        sj = jax.jit(lambda p: sim(p, 8.0)["C"])
        for d in D:
            p = A3.params2d_from_design(d["design"], cfg, grid)
            t0 = time.time(); C = np.asarray(sj(p)); w1 = time.time() - t0
            t0 = time.time(); C = np.asarray(sj(p)); w = time.time() - t0
            m = B.metrics_from_out(probs[d["target"]], dict(C=jnp.asarray(C)))
            res[(d["name"], dx)] = dict(summ(m), wall_s=w)
            log("2D", d["name"], dx, round(m["loss"], 5), [round(x, 2) for x in m["f2"]],
                [round(x, 2) for x in m["onset"]], "%.3fs" % w)
    return res


def run_3d(D, dxs, probs):
    res = {}
    cfgL = Cm.lit_fast()
    for dx in dxs:
        cfg = A3.Config3D.from_2d(cfgL, dx=dx)
        sim, g = A3.make_simulator(cfg)
        first = True
        for d in D:
            mat, load = A3.shells_fields(d["design"], g)
            if first:
                o = sim(mat, load); jax.block_until_ready(o["C"]); first = False
            t0 = time.time(); o = sim(mat, load); C = np.asarray(o["C"]); w = time.time() - t0
            m = B.metrics_from_out(probs[d["target"]], dict(C=jnp.asarray(C)))
            res[(d["name"], dx)] = dict(summ(m), wall_s=w, iters=int(o["iters"]), cells=int(np.prod(g["shape"])))
            log("3D", d["name"], dx, g["shape"], round(m["loss"], 5), [round(x, 2) for x in m["f2"]],
                [round(x, 2) for x in m["onset"]], "%.3fs it %d" % (w, int(o["iters"])))
        del sim, g
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = jax.devices()[0]
    log("device", dev)
    dx3 = [0.2, 0.1, 0.05] if a.quick else [0.2, 0.15, 0.1, 0.075, 0.05, 0.035, 0.025]
    dx2 = [0.15, 0.05] if a.quick else [0.15, 0.1, 0.05, 0.025, 0.0125]
    rows, sym_err = analytic([0.2, 0.1, 0.05] if a.quick else [0.2, 0.1, 0.05, 0.025])
    buried = analytic_buried([0.2, 0.1, 0.05] if a.quick else [0.2, 0.1, 0.05, 0.025],
                             [0.15, 0.05] if a.quick else [0.15, 0.1, 0.05, 0.025, 0.0125])
    D = designs()
    log("designs", len(D), [d["name"] for d in D])
    probs = {tn: Cm.Problem(tn) for tn in Cm.TARGETS}
    r2 = run_2d(D, dx2, probs)
    rek = run_eikonal2d(D, probs)
    r3 = run_3d(D, dx3, probs)
    out = dict(analytic=rows, buried=buried, symmetry_rel_err=sym_err,
               resek={f"{k[0]}@{k[1]}": v for k, v in rek.items()}, dx2=dx2, dx3=dx3,
               designs=[dict(name=d["name"], target=d["target"], ref_loss=d["ref_loss"], design=d["design"]) for d in D],
               res2d={f"{k[0]}@{k[1]}": v for k, v in r2.items()},
               res3d={f"{k[0]}@{k[1]}": v for k, v in r3.items()})
    fn = f"{OUT}/validate{'_quick' if a.quick else ''}.json"
    json.dump(out, open(fn, "w"))
    log("wrote", fn)
