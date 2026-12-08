"""E33 helper: release timing to compare a built capsule against, and the build tolerance per coat boundary.

For each 5-coat exact recipe (runs/v2/recipes_exact/{target}_K5.json):
  1. nominal onset (10% of peak) and peak per aroma, loss and f2, with the exact solver
     (e30_checkup.metrics, the same function that wrote runs/v2/e30/checkup.json);
  2. the spread over E20's 256 fresh eaters (RB.sample_cfgs(256, 2027)), p10/p50/p90 of onset and peak;
  3. tolerance: every coat boundary (and the outer radius) is moved by +-delta, one at a time, with the coat
     aroma masses fixed. tolerance_mm = the largest delta in DELTAS for which both onsets move by <= 1 s (half
     the +-2 s lab criterion of docs/LAB_PROTOCOL.md stage C); tolerance_onset_and_f2_mm additionally requires
     that neither f2 drops by more than 5 points (much tighter: f2 is very sensitive to coat geometry). The caliper tolerance of a build stage is +-2 x that delta on its diameter.
Writes runs/v2/printkit/predictions.json.  usage: JAX_PLATFORMS=cpu python e33_predict.py
"""
import copy, dataclasses, json, os
import numpy as np
import common as Cm, robust as RB, e30_lib as L
from e30_checkup import metrics

TARGETS = ("sequential", "lavender_first", "burst_then_sustain", "alternating")
DELTAS = (0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3)
R = 6.0


def load(tn):
    p = f"runs/v2/recipes_exact/{tn}_K5.json"
    if os.path.exists(p):
        return json.load(open(p)), p, "exact"
    p = f"runs/v2/recipes/{tn}_K5.json"
    return json.load(open(p)), p, "OLD SOLVER (recipes_exact missing)"


def move_boundary(design, b, delta):
    """Boundary b: 0 = outer surface (capsule radius changes), k = between coat k-1 and k (depth grows by delta)."""
    d = copy.deepcopy(design)
    if b == 0:            # capsule radius R + delta: the outer coat gets thicker; depths stay measured from the surface
        d[0]["thickness_mm"] += delta
        for c in d:
            c["depth_mm"] = list(c["depth_mm"])
        return d, R + delta
    d[b - 1]["thickness_mm"] += delta; d[b]["thickness_mm"] -= delta
    if d[b]["thickness_mm"] <= 0.01 or d[b - 1]["thickness_mm"] <= 0.01:
        return None, R
    return d, R


def main():
    pr_out = {}
    eaters = RB.sample_cfgs(256, 2027)
    for tn in TARGETS:
        rec, path, solver = load(tn)
        des = rec["design"]
        pr = Cm.Problem(tn); cfg, Ct, t, dt = pr.cfg, pr.Ct, pr.t, pr.dt
        nom = metrics(des, cfg, Ct, t, dt)
        # fresh eaters
        C = L.curves_many(des, eaters)
        on = np.array([[float(np.interp(0.1 * X[:, i].max(), np.maximum.accumulate(X[:, i]), L.T_AX)) for i in range(2)] for X in C])
        pk = np.array([[float(L.T_AX[np.argmax(X[:, i])]) for i in range(2)] for X in C])
        Ls, F, _, _ = L.score(des, tn, eaters)
        band = dict(onset_lime=np.percentile(on[:, 0], [10, 50, 90]).tolist(), onset_lav=np.percentile(on[:, 1], [10, 50, 90]).tolist(),
                    peak_lime=np.percentile(pk[:, 0], [10, 50, 90]).tolist(), peak_lav=np.percentile(pk[:, 1], [10, 50, 90]).tolist(),
                    pass_share_f2_both=float(np.mean((F >= 50).all(1))))
        # tolerance per boundary
        tol = []
        for b in range(len(des)):
            rows, ok_max = [], 0.0
            for dl in DELTAS:
                worst = dict(d_onset=0.0, f2_drop=0.0)
                ok = True
                for s in (+1, -1):
                    d2, Rc = move_boundary(des, b, s * dl)
                    if d2 is None:
                        ok = False; continue
                    cfg2 = cfg if Rc == R else dataclasses.replace(cfg, R_cap=Rc)
                    m = metrics(d2, cfg2, Ct, t, dt)
                    don = max(abs(a - c) for a, c in zip(m["onset"], nom["onset"]))
                    fdr = max(a - c for a, c in zip(nom["f2"], m["f2"]))
                    worst = dict(d_onset=max(worst["d_onset"], don), f2_drop=max(worst["f2_drop"], fdr))
                    ok &= don <= 1.0 and fdr <= 5.0
                rows.append(dict(delta_mm=dl, ok=bool(ok), **{k: round(v, 3) for k, v in worst.items()}))
                if all(r["ok"] for r in rows):
                    ok_max = dl
            depth = 0.0 if b == 0 else des[b]["depth_mm"][0]
            t_on = 0.0
            for r in rows:                       # onset-only criterion (the lab protocol's criterion is on onsets)
                if r["d_onset"] > 1.0:
                    break
                t_on = r["delta_mm"]
            tol.append(dict(boundary=b, depth_mm=depth, diameter_mm=round(2 * (R - depth), 3),
                            tolerance_mm=t_on, tolerance_onset_and_f2_mm=ok_max, scan=rows))
        pr_out[tn] = dict(recipe=path, solver=solver, nominal=dict(onset_s=nom["onset"], peak_s=nom["peak"], loss=nom["loss"],
                          f2=nom["f2"], onset_target_s=nom["onset_target"], peak_target_s=nom["peak_target"]),
                          eaters_p10_p50_p90=band, tolerance=tol)
        print(tn, json.dumps(pr_out[tn]["nominal"]), [(x["tolerance_mm"], x["tolerance_onset_and_f2_mm"]) for x in tol], flush=True)
    os.makedirs("runs/v2/printkit", exist_ok=True)
    json.dump(dict(note="E33: e33_predict.py; exact solver; tolerance_mm = largest boundary shift (one at a time, both signs) "
                        "keeping both onsets within 1 s of nominal; tolerance_onset_and_f2_mm also keeps f2 within 5 points; coat aroma masses fixed.",
                   eaters="RB.sample_cfgs(256, 2027) (E20 fresh eaters)", targets=pr_out),
              open("runs/v2/printkit/predictions.json", "w"), indent=1)


if __name__ == "__main__":
    main()
