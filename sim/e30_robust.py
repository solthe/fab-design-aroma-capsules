"""E30b step 1: E9 single-capsule objectives and E13/E13b/E15b size charts, re-optimized on the EXACT solver.

Mirrors chance.py (E9, `e9t03_*`: K 6, t_min 0.3, budget 1500, 3 seeds; training draws
RB.sample_cfgs(8 or 16, 1000 + seed) or the nominal eater) and e13_sizes.py (bands on log v_gel [x clearance],
8 training draws per variant from band_draws with rng 1000 seed + 10 B + b + 100 c, optional anchor, budget 1500,
t_min 0.3, kind lossrobust). The only change is the solver (e30_lib.design_shells: exact responses).
Each record also carries the old held-out score (the 64 draws of seed 777 with measurement noise seeds 55/56)
so the old E9/E13 tables can be compared; the real test is e30_fresh.py (256 fresh eaters).

Usage:  python e30_robust.py e9  TARGET KIND SEED
        python e30_robust.py e13 TARGET B BLAM ANCHOR SEED
Writes runs/v2/e30/eaters/e9_{t3}_{kind}_s{seed}.json or e13_{t3}_B{B}[x{Blam}][a]_s{seed}.json."""
import dataclasses, json, sys, time
import numpy as np
import common as Cm, robust as RB, e11_measure as E11, e13_sizes as E13, e30_lib as L

OUT = "runs/v2/e30/eaters/"
BUDGET, TMIN = 1500, 0.3


def heldout(desc_of, tn, test, band=None):
    """Scores on the 64 old held-out eaters; desc_of(j) gives the design for eater j."""
    Lj = np.zeros(len(test)); Fj = np.zeros((len(test), 2))
    groups = {}
    for j in range(len(test)):
        groups.setdefault(json.dumps(desc_of(j)), []).append(j)
    for key, idx in groups.items():
        l, f, _, _ = L.score(json.loads(key), tn, [test[i] for i in idx])
        Lj[idx] = l; Fj[idx] = f
    P = (Fj >= 50).all(-1)
    return dict(test_mean=float(Lj.mean()), test_p50=float(np.median(Lj)), test_p90=float(np.percentile(Lj, 90)),
                f2_pass=float(P.mean()), f2_pass_each=np.mean(Fj >= 50, 0).tolist(), test_losses=Lj.tolist())


def run_e9(tn, kind, seed):
    t0 = time.time()
    desc, obj = L.design_shells(tn, kind, K=6, budget=BUDGET, seed=seed, t_min=TMIN)
    nom = Cm.lit_fast()
    ln, fn, _, _ = L.score(desc, tn, [nom])
    test = RB.sample_cfgs(64, 777)
    rec = dict(target=tn, seed=seed, kind=kind, t_min=TMIN, budget=BUDGET, solver="exact", train_obj=obj,
               nominal_loss=float(ln[0]), nominal_f2=fn[0].tolist(), **heldout(lambda j: desc, tn, test),
               wall_s=time.time() - t0, design=desc)
    json.dump(rec, open(f"{OUT}e9_{tn[:3]}_{kind}_s{seed}.json", "w"), indent=1)
    return rec


def run_e13(tn, B, Blam, anchor, seed):
    t0 = time.time()
    test = RB.sample_cfgs(64, 777)
    vg_meas = np.array([c.speeds[1] for c in test]) * np.exp(E13.SIG * np.random.default_rng(55).standard_normal(len(test)))
    lo, hi = RB.RANGES["v_gel"]
    edges = np.exp(np.linspace(np.log(lo), np.log(hi), B + 1))
    band = np.clip(np.searchsorted(edges, vg_meas, side="right") - 1, 0, B - 1)
    ll, lh = RB.RANGES["lam"]
    ledges = np.exp(np.linspace(np.log(ll), np.log(lh), Blam + 1))
    lam_meas = np.array([c.lam for c in test]) * np.exp(E13.SIG * np.random.default_rng(56).standard_normal(len(test)))
    lband = np.clip(np.searchsorted(ledges, lam_meas, side="right") - 1, 0, Blam - 1)
    designs = []; dmap = {}
    for b in range(B):
        for c in range(Blam):
            lb = (ledges[c], ledges[c + 1]) if Blam > 1 else None
            draws = E13.band_draws(edges[b], edges[b + 1], 8, np.random.default_rng(1000 * seed + 10 * B + b + 100 * c), lb)
            cfgs = [E11.cfg_from(v) for v in draws]
            if anchor:
                nom = Cm.lit_fast()
                lam_c = float(np.sqrt(lb[0] * lb[1])) if lb else nom.lam
                cfgs[0] = dataclasses.replace(nom, speeds=(nom.speeds[0], float(np.sqrt(edges[b] * edges[b + 1])), nom.speeds[2]), lam=lam_c)
            desc, obj = L.design_shells(tn, "lossrobust", seed=seed, budget=BUDGET, t_min=TMIN, cfgs=cfgs)
            dmap[(b, c)] = desc
            designs.append(dict(band=[float(edges[b]), float(edges[b + 1])], lam_band=[float(ledges[c]), float(ledges[c + 1])],
                                n_eaters=int(((band == b) & (lband == c)).sum()), train_obj=obj, design=desc))
    ho = heldout(lambda j: dmap[(int(band[j]), int(lband[j]))], tn, test)
    rec = dict(target=tn, B=B, Blam=Blam, anchor=anchor, seed=seed, budget=BUDGET, solver="exact", **ho,
               wall_s=time.time() - t0, designs=designs)
    tag = f"B{B}{'' if Blam == 1 else f'x{Blam}'}{'a' if anchor else ''}"
    json.dump(rec, open(f"{OUT}e13_{tn[:3]}_{tag}_s{seed}.json", "w"), indent=1)
    return rec


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "e9":
        r = run_e9(a[1], a[2], int(a[3]))
    else:
        r = run_e13(a[1], int(a[2]), int(a[3]), int(a[4]), int(a[5]))
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                      if k not in ("design", "designs", "test_losses")}), flush=True)
