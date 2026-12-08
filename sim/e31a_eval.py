"""E31a evaluation: exact optimum vs. robust re-dosing vs. robust coat designs, on training, held-out (blind) and
held-out brittle-only fracture sets at dx 0.1, and on 64 fresh eaters (dx 0.15, nominal + 12 held-out scenarios).

usage: python e31a_eval.py TARGET [--eaters 64]  -> runs/v2/e31/a_eval_<target>.json
"""
import argparse, glob, json, os, time
import numpy as np
import jax, jax.numpy as jnp

import common as Cm, optimize as O, robust as RB, shell_exact as SE
import e31_core as E
import e31a_robust as RA


def log(*a):
    print(*a, flush=True)


def metrics(G, m, Ct, t, dt):
    C = np.asarray(jnp.einsum("srta,ra->sta", G, m))
    Ct = np.broadcast_to(np.asarray(Ct), C.shape)
    L = np.asarray(E.curve_losses(G, m, jnp.asarray(Ct), dt))
    F = np.stack([RB.f2_of(C[s], Ct[s], t, dt) for s in range(len(C))])
    on = np.array([[float(np.interp(0.1 * C[s, :, i].max(), np.maximum.accumulate(C[s, :, i]), t)) for i in range(2)]
                   for s in range(len(C))])
    return L, F, on, C


def summary(L, F, w, ns):
    w = np.asarray(w) / np.sum(w)
    out = dict(expected=float((w * L).sum()), nominal=float(L[0]),
               pass_expected=float((w * ((F[:, 0] >= 50) & (F[:, 1] >= 50))).sum()))
    for n in (1, 2, 3):
        sel = ns == n
        if sel.any():
            out[f"mean_n{n}"] = float(L[sel].mean())
            out[f"pass_n{n}"] = float(((F[sel, 0] >= 50) & (F[sel, 1] >= 50)).mean())
    return out


def subset(scen, w, ns, k_per_n=4):
    idx = [0] + [i for n in (1, 2, 3) for i in np.where(ns == n)[0][:k_per_n]]
    ww = np.array([E.P_N[0]] + [E.P_N[ns[i]] / k_per_n for i in idx[1:]], np.float32)
    return {k: v[idx] for k, v in scen.items()}, ww, ns[idx], idx


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("target"); ap.add_argument("--eaters", type=int, default=64)
    ap.add_argument("--dx", type=float, default=0.1)
    a = ap.parse_args()
    tn = a.target
    pr = Cm.Problem(tn); cfg = pr.cfg; rates = E.rates_of(cfg)
    sets = {}
    sets["train"] = E.scenario_set(RA.TRAIN["per_n"], RA.TRAIN["seed"])
    sets["held"] = E.scenario_set(RA.HELD["per_n"], RA.HELD["seed"])
    sets["held_brittle"] = E.scenario_set(RA.HELD["per_n"], RA.HELD["seed"], brittle=True)
    base = RA.baseline(tn)
    rec_files = sorted(glob.glob(f"runs/v2/e31/a/{tn}_s*.json"))
    if rec_files:                                   # pair with the baseline the robust runs started from
        bf = json.load(open(rec_files[0]))["baseline_file"]
        base = json.load(open(bf)); base["file"] = bf
    th0, mats0, d0 = SE.from_desc(base["design"]); d0 = d0 / d0.sum(0, keepdims=True)
    designs = {"exact": (th0, mats0, d0)}
    # robust re-dosing of the exact coats, at the training resolution (as the optimiser does)
    S2 = E.Solver(E.Geom(dx=0.2), n_reg=len(th0))
    mat, reg = E.coat_fields(th0, mats0, S2.depth)
    sc, w, ns = sets["train"]
    G2, _ = S2.responses(mat, reg, sc, rates)
    mr, _ = E.place_aroma_multi(G2, jnp.asarray(w), pr.Ct, pr.dt, jnp.asarray(cfg.amounts))
    designs["exact_redosed"] = (th0, mats0, np.asarray(mr))
    for f in sorted(glob.glob(f"runs/v2/e31/a/{tn}_s*.json")):
        r = json.load(open(f))
        th, mats, dd = SE.from_desc(r["design"])
        designs[os.path.basename(f)[len(tn) + 1:-5].replace("s", "robust_s", 1)] = (th, mats, dd / dd.sum(0, keepdims=True))
    log(tn, "designs", list(designs))
    S = {}
    res = dict(target=tn, baseline_file=base["file"], dx=a.dx, sets={}, designs={})
    for name, (th, mats, dd) in designs.items():
        K = len(th)
        if K not in S:
            S[K] = E.Solver(E.Geom(dx=a.dx), n_reg=K)
        mat, reg = E.coat_fields(th, mats, S[K].depth)
        R = dict(design=dict(th=np.asarray(th).tolist(), mats=np.asarray(mats).tolist(), doses=np.asarray(dd).tolist()))
        # exact nominal (grid-free) for reference
        R["exact_nominal_loss"] = float(O.curve_loss(SE.curves(th, mats, dd, cfg), pr.Ct, pr.dt))
        t0 = time.time()
        for sname, (sc, w, ns) in sets.items():
            G, _ = S[K].responses(mat, reg, sc, rates)
            L, F, on, C = metrics(G, jnp.asarray(dd, jnp.float32), pr.Ct, pr.t, pr.dt)
            R[sname] = dict(summary(L, F, w, ns), losses=L.tolist(), f2=F.tolist(), onset=on.tolist())
            if sname == "held":
                R["C_held"] = C[:9].tolist()
        log(f"{tn} {name}: exact-nominal {R['exact_nominal_loss']:.4f} | " + " | ".join(
            f"{s}: nom {R[s]['nominal']:.4f} exp {R[s]['expected']:.4f} n1 {R[s]['mean_n1']:.4f} n2 {R[s]['mean_n2']:.4f} "
            f"n3 {R[s]['mean_n3']:.4f} pass {R[s]['pass_expected']:.2f}" for s in sets) + f"  ({time.time() - t0:.0f}s)")
        res["designs"][name] = R
    # eaters
    if a.eaters:
        cfgs = RB.sample_cfgs(256, 2027)[:a.eaters]
        sc, w, ns = sets["held"]
        sc13, w13, ns13, idx = subset(sc, w, ns)
        res["eater_scen_idx"] = [int(i) for i in idx]
        S15 = {}
        for name, (th, mats, dd) in designs.items():
            K = len(th)
            if K not in S15:
                S15[K] = E.Solver(E.Geom(dx=0.15), n_reg=K)
            mat, reg = E.coat_fields(th, mats, S15[K].depth)
            EL, EN, EP, EPN = [], [], [], []
            t0 = time.time()
            for ce in cfgs:
                Ct = O.target_curves(pr.spec, ce, pr.t)
                G, _ = S15[K].responses(mat, reg, sc13, E.rates_of(ce))
                L, F, on, C = metrics(G, jnp.asarray(dd, jnp.float32), Ct, pr.t, pr.dt)
                s = summary(L, F, w13, ns13)
                EL.append(s["expected"]); EN.append(s["nominal"]); EP.append(s["pass_expected"])
                EPN.append(float((F[0] >= 50).all()))
            res["designs"][name]["eaters"] = dict(expected=EL, nominal=EN, pass_expected=EP, pass_nominal=EPN)
            log(f"{tn} {name} eaters: median expected {np.median(EL):.4f} median nominal {np.median(EN):.4f} "
                f"pass(nominal) {np.mean(EPN):.2f} pass(expected) {np.mean(EP):.2f} ({time.time() - t0:.0f}s)")
    json.dump(res, open(f"runs/v2/e31/a_eval_{tn}.json", "w"))
    log("wrote", f"runs/v2/e31/a_eval_{tn}.json")
