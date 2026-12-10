"""E13: a capsule 'size chart' (mass customization): B variants, one per band of gelatin sucking speed.

E9: no single design passes f2 for more than about 28% of eaters; E10: the gelatin dissolution speed
v_gel explains most of the spread. So: split the v_gel range into B equiprobable bands (log scale),
design one robust capsule per band (mean loss over 8 draws with v_gel inside the band, all other
parameters over their full ranges), and give each eater the variant of the band their MEASURED v_gel
falls in (a 1-minute calibration: a gelatin disc in the mouth; 10% log-normal error). Judged on the
same 64 held-out eaters as E5/E9. B = 1 is the E9 robust design.
"""
import argparse, dataclasses, json, time
import numpy as np
import common as Cm, robust as RB, chance as CH, e11_measure as E11

SIG = 0.1
KEYS = E11.KEYS
IV = KEYS.index("v_gel")
IL = KEYS.index("lam")


def band_draws(lo_v, hi_v, S, rng, lam_band=None):
    lo = np.log([RB.RANGES[k][0] for k in KEYS]); hi = np.log([RB.RANGES[k][1] for k in KEYS])
    out = []
    for _ in range(S):
        x = rng.uniform(lo, hi); x[IV] = rng.uniform(np.log(lo_v), np.log(hi_v))
        if lam_band is not None:
            x[IL] = rng.uniform(np.log(lam_band[0]), np.log(lam_band[1]))
        out.append(np.exp(x))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="sequential")
    ap.add_argument("--B", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=1500)
    ap.add_argument("--Blam", type=int, default=1, help="also band the clearance (2D size chart, E13b)")
    ap.add_argument("--anchor", type=int, default=0, help="E15b: make 1 of the 8 training draws the typical "
                    "eater (nominal rates, gelatin speed / clearance at the band center)")
    a = ap.parse_args()
    test = RB.sample_cfgs(64, 777)
    vg_true = np.array([c.speeds[1] for c in test])
    vg_meas = vg_true * np.exp(SIG * np.random.default_rng(55).standard_normal(len(test)))
    lo, hi = RB.RANGES["v_gel"]
    edges = np.exp(np.linspace(np.log(lo), np.log(hi), a.B + 1))
    band = np.clip(np.searchsorted(edges, vg_meas, side="right") - 1, 0, a.B - 1)
    ll, lh = RB.RANGES["lam"]
    ledges = np.exp(np.linspace(np.log(ll), np.log(lh), a.Blam + 1))
    lam_meas = np.array([c.lam for c in test]) * np.exp(SIG * np.random.default_rng(56).standard_normal(len(test)))
    lband = np.clip(np.searchsorted(ledges, lam_meas, side="right") - 1, 0, a.Blam - 1)
    L = np.zeros(len(test)); P = np.zeros(len(test), bool); designs = []
    t0 = time.time()
    for b in range(a.B):
        for c in range(a.Blam):
            lb = (ledges[c], ledges[c + 1]) if a.Blam > 1 else None
            draws = band_draws(edges[b], edges[b + 1], 8, np.random.default_rng(1000 * a.seed + 10 * a.B + b + 100 * c), lb)
            cfgs = [E11.cfg_from(v) for v in draws]
            if a.anchor:
                nom = Cm.lit_fast()
                lam_c = float(np.sqrt(lb[0] * lb[1])) if lb else nom.lam
                cfgs[0] = dataclasses.replace(nom, speeds=(nom.speeds[0], float(np.sqrt(edges[b] * edges[b + 1])), nom.speeds[2]), lam=lam_c)
            p, desc, _ = CH.design_shells(a.target, "lossrobust", seed=a.seed, budget=a.budget, t_min=0.3, cfgs=cfgs)
            idx = np.where((band == b) & (lband == c))[0]
            if len(idx):
                Lb, Fb = RB.evaluate([p], a.target, [test[i] for i in idx])
                L[idx] = Lb[0]; P[idx] = (Fb[0] >= 50).all(-1)
            designs.append(dict(band=[float(edges[b]), float(edges[b + 1])],
                                lam_band=[float(ledges[c]), float(ledges[c + 1])], n_eaters=int(len(idx)), design=desc))
    rec = dict(target=a.target, B=a.B, Blam=a.Blam, anchor=a.anchor, seed=a.seed, test_mean=float(L.mean()), test_p50=float(np.median(L)),
               test_p90=float(np.percentile(L, 90)), f2_pass=float(P.mean()), wall_s=time.time() - t0,
               designs=designs, test_losses=L.tolist())
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                      if k not in ("designs", "test_losses")}), flush=True)
    json.dump(rec, open(f"runs/v2/e13_{a.target[:3]}_B{a.B}{'' if a.Blam == 1 else f'x{a.Blam}'}{'a' if a.anchor else ''}_s{a.seed}.json", "w"), indent=1)
