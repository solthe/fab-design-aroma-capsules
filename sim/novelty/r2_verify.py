"""R2-2 check: re-score the polished designs independently.
Input -> output: runs/v2/novelty/r2_round_*.json -> per design: doses by an exact simplex-constrained least
squares (scipy NNLS with a heavy equality row, float64, on shell_exact responses) and the loss of the
shell_exact curves (float32, the reference solver) -> runs/v2/novelty/r2_verify.json"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax.numpy as jnp
from scipy.optimize import nnls
import shell_exact as SE, e30_lib as E30, e32_lib as L, common as Cm

BASE = Cm.lit_fast(); DT = L.DT
SH = dict(seq="sequential", lav="lavender_first", bur="burst_then_sustain", alt="alternating")


def exact_doses(G, ct):
    out = []
    for a in range(2):
        g = np.asarray(G[:, :, a], float); c = np.asarray(ct[:, a], float)
        cumt = np.cumsum(c) * DT; sc = cumt.max() + 1e-9; sp = c.max() + 1e-9
        Phi = np.concatenate([np.cumsum(g, 1) * DT / sc, np.sqrt(.5) * g / sp], 1)
        y = np.concatenate([cumt / sc, np.sqrt(.5) * c / sp])
        w = 1e4; A = np.vstack([Phi.T, w * np.ones((1, g.shape[0]))]); b = np.concatenate([y, [w * BASE.amounts[a]]])
        m, _ = nnls(A, b, maxiter=10000); out.append(m)
    return np.stack(out, 1)


res = {}
for t3, tn in SH.items():
    f = f"runs/v2/novelty/r2_round_{t3}.json"
    if not os.path.exists(f):
        continue
    ct = E30.Ct_of(tn, BASE)
    for run in json.load(open(f))["runs"]:
        p = run["polished"]; th = np.asarray(p["th"], np.float32); mats = np.asarray(p["mats"])
        G = np.asarray(SE.responses(jnp.asarray(th), jnp.asarray(mats), BASE))
        m = exact_doses(G, ct)
        C = np.asarray(SE.curves(jnp.asarray(th), jnp.asarray(mats), jnp.asarray(m, jnp.float32), BASE))
        loss = float(L.loss_np(C, ct)); f2 = [float(x) for x in L.f2_np(C, ct)]
        res[f"{t3}_K{run['K']}"] = dict(loss_shell_exact=loss, loss_reported=p["loss"], enum_best=run["enum_best"],
                                         ratio=loss / run["enum_best"], f2=f2, th=p["th"], mats=p["mats"],
                                         doses=m.tolist(), min_th=float(min(p["th"])))
        print(t3, run["K"], "shell_exact %.5f reported %.5f enum %.5f ratio %.3f min th %.3f" %
              (loss, p["loss"], run["enum_best"], loss / run["enum_best"], min(p["th"])), flush=True)
json.dump(res, open("runs/v2/novelty/r2_verify.json", "w"), indent=1)
