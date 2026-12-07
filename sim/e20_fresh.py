"""E20: re-test every final design on FRESH held-out eaters, with confidence intervals and an
FDA-rule f2.

Why: the 64 held-out draws (seed 777) were used both to choose between objectives (E9) and size
charts (E13, E13b, E15b) and to report them, so the reported winners were selected on the test set,
and with 64 eaters a pass share has a standard error of about 6 points.
Here: 256 new eaters (seed 2027), new measurement noise for the size-chart calibration (seeds
2055/2056, same 10% log-normal error). Every design is frozen; nothing is re-optimised.

Two f2 versions per aroma:
  f2_all  as before: cumulative mouth-air release every 5 s from t = 0 (includes the plateau)
  f2_fda  FDA dissolution-guidance rules: drop t = 0, keep points only up to the first time BOTH the
          design and the target have released 85% (one point after 85% at most)
Usage: python e20_fresh.py TARGET CHUNK NCHUNK   (writes runs/v2/e20/TARGET_CHUNK.json)
"""
import json, os, sys
import numpy as np, jax.numpy as jnp
import common as Cm, robust as RB, optimize as O
from e15_design_space import desc_to_params

N_TEST, TEST_SEED, SIG = 256, 2027, 0.1
KINDS = ("lossnominal", "f2nominal", "lossrobust", "f2pass")


def f2_both(C, Ct, t, dt):
    cum, cumt = np.cumsum(C, 0) * dt, np.cumsum(Ct, 0) * dt
    tot = cumt[-1]
    sel = np.arange(len(t))[(np.abs(t / 5 - np.round(t / 5)) < 1e-6)]
    pc, pt = 100 * cum[sel] / tot, 100 * cumt[sel] / tot
    d = pc - pt
    f_all = 50 * np.log10(100 / np.sqrt(1 + np.mean(d ** 2, 0)))
    f_fda = []
    for i in range(2):
        keep = t[sel] > 0
        both = np.where((pc[:, i] >= 85) & (pt[:, i] >= 85) & keep)[0]
        if len(both):
            keep = keep & (np.arange(len(sel)) <= both[0])
        f_fda.append(50 * np.log10(100 / np.sqrt(1 + np.mean(d[keep, i] ** 2))))
    return f_all, np.array(f_fda)


def products(tn):
    """name -> list over seeds of (assign(eater_index) -> design desc). Single designs ignore the eater."""
    t3 = tn[:3]
    P = {}
    rec = f"runs/v2/recipes/{tn}_K5.json"
    if os.path.exists(rec):
        d = json.load(open(rec))["design"]
        P["recipe K5 (nominal)"] = [dict(kind="single", design=d)]
    for k in KINDS:
        f = f"runs/v2/e9t03_{t3}_{k}.json"
        if os.path.exists(f):
            P[f"E9 {k}"] = [dict(kind="single", design=r["design"], seed=r["seed"]) for r in json.load(open(f))]
    for tag in ("B1", "B2", "B3", "B4", "B3x2", "B3a"):
        rows = []
        for s in range(3):
            f = f"runs/v2/e13_{t3}_{tag}_s{s}.json"
            if os.path.exists(f):
                r = json.load(open(f))
                if tag[1:].isdigit() and r.get("Blam", 1) != 1:
                    continue
                rows.append(dict(kind="chart", designs=r["designs"], seed=s))
        if rows:
            P[f"E13 {tag}"] = rows
    return P


def assign(designs, vg_meas, lam_meas):
    """Same rule as e13_sizes.py: band index by the measured value, clipped to the first/last band."""
    vlo = sorted({d["band"][0] for d in designs}); llo = sorted({d.get("lam_band", (0.0, 1e9))[0] for d in designs})
    bv = int(np.clip(np.searchsorted(vlo, vg_meas, side="right") - 1, 0, len(vlo) - 1))
    bl = int(np.clip(np.searchsorted(llo, lam_meas, side="right") - 1, 0, len(llo) - 1))
    for d in designs:
        if d["band"][0] == vlo[bv] and d.get("lam_band", (0.0, 1e9))[0] == llo[bl]:
            return d["design"]
    raise ValueError("no band")


if __name__ == "__main__":
    tn, ch, nch = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    test = RB.sample_cfgs(N_TEST, TEST_SEED)
    vg_meas = np.array([c.speeds[1] for c in test]) * np.exp(SIG * np.random.default_rng(2055).standard_normal(N_TEST))
    lam_meas = np.array([c.lam for c in test]) * np.exp(SIG * np.random.default_rng(2056).standard_normal(N_TEST))
    P = products(tn)
    idx = list(range(ch, N_TEST, nch))
    out = {name: [dict(seed=v.get("seed"), L={}, f2_all={}, f2_fda={}) for v in vs] for name, vs in P.items()}
    cache = {}
    pr0 = Cm.Problem(tn)
    for j in idx:
        pr = Cm.Problem(tn, test[j])
        Ct = np.asarray(pr.Ct)
        for name, vs in P.items():
            for k, v in enumerate(vs):
                desc = v["design"] if v["kind"] == "single" else assign(v["designs"], vg_meas[j], lam_meas[j])
                key = json.dumps(desc, sort_keys=True)
                if key not in cache:
                    cache[key] = desc_to_params(desc, pr0.grid)
                C = np.asarray(pr.sim_j(cache[key])["C"])
                fa, ff = f2_both(C, Ct, pr.t, pr.dt)
                o = out[name][k]
                o["L"][j] = float(O.curve_loss(jnp.asarray(C), pr.Ct, pr.dt))
                o["f2_all"][j] = fa.tolist(); o["f2_fda"][j] = ff.tolist()
        print(j, flush=True)
    os.makedirs("runs/v2/e20", exist_ok=True)
    json.dump(out, open(f"runs/v2/e20/{tn[:3]}_{ch}.json", "w"))
