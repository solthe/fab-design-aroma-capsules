"""E23b: can calibration absorb the missing mechanisms?
For each mechanism, the 'calibrated' model is the BASE simulator with constant effective rates (what a
lab fit of v_gel and lam would return): v_eff = v_gel * time-average of the swelling factor over 0-60 s,
lam_eff = lam0 * time-average of the saliva factor. Compare design rankings: truth (mechanism) vs
calibrated base model. Also a shape-only loss (target rescaled to the design's area per aroma), which
removes the amplitude change caused by faster clearance. Usage: python e23b_calib.py TARGET"""
import dataclasses, json, sys
import numpy as np, jax.numpy as jnp
from scipy.stats import kendalltau
import common as Cm, optimize as O
from e23_modelform import FORMS, TAU_S, make_curve, designs

def shape_loss(C, Ct, dt):
    C = jnp.asarray(C); s = Ct.sum(0) / jnp.maximum(C.sum(0), 1e-12)
    return float(O.curve_loss(C * s, Ct, dt))

tn = sys.argv[1]
pr = Cm.Problem(tn); cfg0 = dataclasses.replace(pr.cfg, filter_radius=0.0)
D = designs(tn); T = cfg0.T; t = np.linspace(0, T, 6001)
out = {}
for form, (a, b) in FORMS.items():
    if form == "base": continue
    sw = np.mean(1 + a * (1 - np.exp(-t / TAU_S)))
    sal = np.mean(1 + b / (1 + np.exp(-(t - cfg0.t_bite))))
    cfg_c = dataclasses.replace(cfg0, speeds=(cfg0.speeds[0], cfg0.speeds[1] * sw, cfg0.speeds[2]), lam=cfg0.lam * sal)
    truth, calib = make_curve(cfg0, a, b), make_curve(cfg_c, 0.0, 0.0)
    pc = Cm.Problem(tn, cfg_c)                                            # target area for the calibrated clearance
    Lt = np.array([shape_loss(truth(p), pr.Ct, pr.dt) for _, _, p in D])
    Lc = np.array([shape_loss(calib(p), pr.Ct, pr.dt) for _, _, p in D])
    Lb = np.array([shape_loss(make_curve(cfg0, 0, 0)(p), pr.Ct, pr.dt) for _, _, p in D]) if not out else out["_base"]
    out.setdefault("_base", Lb)
    out[form] = dict(v_factor=float(sw), lam_factor=float(sal), tau_base_vs_truth_shape=float(kendalltau(Lb, Lt)[0]),
                     tau_calibrated_vs_truth_shape=float(kendalltau(Lc, Lt)[0]),
                     median_shape_loss_truth=float(np.median(Lt)), median_shape_loss_calibrated=float(np.median(Lc)))
    print(tn, form, {k: round(v, 3) for k, v in out[form].items()}, flush=True)
out.pop("_base")
json.dump(out, open(f"runs/v2/e23/{tn[:3]}_calib.json", "w"), indent=1)
