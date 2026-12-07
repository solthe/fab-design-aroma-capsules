"""Predictions for docs/LAB_PROTOCOL.md stage C (sequential 5-coat recipe): onset (10% of peak) and
peak times per aroma at nominal rates, across 128 of the E20 fresh eaters (seed 2027), and vs gelatin
speed (0.75x / 1x / 1.25x, other rates nominal). Writes runs/v2/lab_predictions.json."""
import dataclasses, json, numpy as np, common as Cm, robust as RB
from e15_design_space import desc_to_params

def onsets(pr, p):
    C = np.asarray(pr.sim_j(p)["C"]); t = pr.t
    on = [float(np.interp(0.1 * C[:, i].max(), np.maximum.accumulate(C[:, i]), t)) for i in range(2)]
    return on, [float(t[np.argmax(C[:, i])]) for i in range(2)]

if __name__ == "__main__":
    tn = "sequential"; pr = Cm.Problem(tn)
    p = desc_to_params(json.load(open(f"runs/v2/recipes/{tn}_K5.json"))["design"], pr.grid)
    Ct = np.asarray(pr.Ct)
    out = dict(nominal=dict(zip(("onset_s", "peak_s"), onsets(pr, p))),
               target_onset_s=[float(np.interp(0.1 * Ct[:, i].max(), np.maximum.accumulate(Ct[:, i]), pr.t)) for i in range(2)])
    O, P = zip(*[onsets(Cm.Problem(tn, c), p) for c in RB.sample_cfgs(256, 2027)[:128]])
    O, P = np.array(O), np.array(P)
    out["eaters_p10_p50_p90"] = dict(onset_lime=np.percentile(O[:, 0], [10, 50, 90]).tolist(), onset_lav=np.percentile(O[:, 1], [10, 50, 90]).tolist(),
                                     peak_lime=np.percentile(P[:, 0], [10, 50, 90]).tolist(), peak_lav=np.percentile(P[:, 1], [10, 50, 90]).tolist())
    b = Cm.lit_fast(); out["vs_v_gel"] = {}
    for f in (0.75, 1.0, 1.25):
        c = dataclasses.replace(b, speeds=(b.speeds[0], b.speeds[1] * f, b.speeds[2]))
        out["vs_v_gel"][str(f)] = dict(zip(("onset_s", "peak_s"), onsets(Cm.Problem(tn, c), p)))
    json.dump(out, open("runs/v2/lab_predictions.json", "w"), indent=1); print(json.dumps(out))
