"""E19b: does a better calibration candy improve the size chart?

Held-out eaters RB.sample_cfgs(256, 2027). Each eater "tastes" a probe; the probe's noisy on/off times
give posterior means of log v_gel and log lam (bank of 8192 prior draws, as in e19_probe.score). The eater
gets the E13b 3x2 variant (gelatin speed x clearance bands, seeds 0-2) of those posterior means, and we
score that variant at the eater's TRUE rates. Compared assignments:
  oracle        true v_gel and lam
  assumed 10%   E13b's assumption: each rate read with 10% log-normal error
  probe: <name> posterior means from the probe (gelatin disc, naive 2-coat, best optimized)
Usage: python e19_propagate.py [--bank 8192]
"""
import argparse, glob, json
import numpy as np
import common as Cm, robust as RB, e18_evppi as E18, e15_design_space as E15, e19_probe as P

IV, IL = P.IV, P.IL


def band_index(x, edges):
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", type=int, default=8192)
    ap.add_argument("--targets", nargs="+", default=["sequential", "lavender_first", "alternating"])
    a = ap.parse_args()
    test = RB.sample_cfgs(256, 2027)
    TH = np.stack([E18.cfg_to_theta(c) for c in test]).astype(np.float32)
    PM = P.ProbeModel(seed=0, bank=a.bank)
    PM.true = TH                                                   # held-out eaters are the "truths"
    PM.noise = np.random.default_rng(99).standard_normal((len(TH), 4)).astype(np.float32) * P.SIGMA_T
    probes = dict(P.baselines())
    opt = []
    for f in glob.glob("runs/v2/e19_opt_s*.json"):
        r = json.load(open(f)); opt.append((r["objective"], f, r["desc"]))
    if opt:
        opt.sort(key=lambda z: z[0]); probes["optimized (" + opt[0][1].split("_")[-1][:-5] + ")"] = opt[0][2]
    est = {"oracle": TH[:, [IV, IL]].copy()}
    rng = np.random.default_rng(55)
    est["assumed 10%"] = TH[:, [IV, IL]] + 0.1 * rng.standard_normal((len(TH), 2))
    sds = {}
    for name, desc in probes.items():
        s = PM.score(desc)
        est["probe: " + name] = np.stack([s["v_gel_postmean"], s["lam_postmean"]], 1)
        sds["probe: " + name] = dict(v_gel_sd=s["v_gel_sd"], lam_sd=s["lam_sd"], v_gel_rmse=s["v_gel_rmse"],
                                     lam_rmse=s["lam_rmse"])
        print(name, sds["probe: " + name], flush=True)
    out = dict(n=len(TH), bank=a.bank, probe_sd=sds, rows=[])
    for tn in a.targets:
        t3 = tn[:3]
        grid = Cm.Problem(tn).grid
        for f in sorted(glob.glob(f"runs/v2/e13_{t3}_B3x2_s*.json")):
            rec = json.load(open(f))
            ds = rec["designs"]
            vedges = np.log(sorted({d["band"][0] for d in ds} | {d["band"][1] for d in ds}))
            ledges = np.log(sorted({d["lam_band"][0] for d in ds} | {d["lam_band"][1] for d in ds}))
            params = [E15.desc_to_params(d["design"], grid) for d in ds]
            L, F = E18.eval_pool(tn, params, TH)                    # every variant at every eater (V, N)
            key = {(band_index(np.log(d["band"][0] * 1.0001), vedges), band_index(np.log(d["lam_band"][0] * 1.0001), ledges)): i
                   for i, d in enumerate(ds)}
            for name, e in est.items():
                vi = band_index(e[:, 0], vedges); li = band_index(e[:, 1], ledges)
                idx = np.array([key[(int(v), int(l))] for v, l in zip(vi, li)])
                Ls = L[idx, np.arange(len(TH))]; Ps = (F[idx, np.arange(len(TH))] >= 50).all(-1)
                row = dict(target=tn, seed=rec["seed"], assign=name, p50=float(np.median(Ls)),
                           p90=float(np.percentile(Ls, 90)), mean=float(Ls.mean()), passed=float(Ps.mean()),
                           correct_band=float(np.mean(idx == np.array([key[(int(v), int(l))] for v, l in
                                               zip(band_index(TH[:, IV], vedges), band_index(TH[:, IL], ledges))]))))
                out["rows"].append(row); print(json.dumps(row), flush=True)
    json.dump(out, open("runs/v2/e19_propagate.json", "w"), indent=1)
