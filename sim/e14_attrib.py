"""E14a: does diffusion.py capture the diffusion effect seen by the independent CA solver?
For the E8 designs: CA with and without diffusion (indep/hifi_ca.py, D patched to 0), and our
transport model with and without diffusion. Diffusion effect = loss(D) - loss(D=0) in each solver."""
import json, dataclasses
import numpy as np, jax, jax.numpy as jnp
import common as Cm, optimize as O, designspaces as DS, diffusion as DF
import check_independent as CI
from indep import hifi_ca as HF, eikonal as EK

rows = []
for l in open("runs/v2/e8_inputs.jsonl"):
    r = json.loads(l); tn = r["target"]
    pr = Cm.Problem(tn); cfg0 = dataclasses.replace(pr.cfg, filter_radius=0.0)
    p = {k: jnp.asarray(v) for k, v in np.load(f"runs/v2/bench/{r['method']}_K6_{tn}_s{r['seed']}.npz").items()}
    if not r["method"].endswith("_bl"):
        p = DS.hard(p)
    out = dict(method=r["method"], target=tn, seed=r["seed"])
    for D, key in ((DF.D_MAT, "ours_D"), ((0.0, 0.0, 0.0), "ours_0")):
        tr, g = DF.make_transport(cfg0, D)
        C = DF.design_curve(tr, g, cfg0, p)
        out[key] = float(O.curve_loss(C, pr.Ct, pr.dt))
    ep = EK.Params(nr=60); eg = EK.Grid(ep)
    pm, pa = CI.maps_from_design(r["design"], eg)
    for D, key in ((HF.D_MAT, "ca_D"), ((0.0, 0.0, 0.0), "ca_0")):
        old = HF.D_MAT; HF.D_MAT = D
        I = np.asarray(HF.simulate_hifi(pm, pa, eg, dt=0.025)["I"]).T / pr.cfg.lam
        HF.D_MAT = old
        te = np.arange(I.shape[0]) * ep.dt_out
        C = np.stack([np.interp(pr.t, te, I[:, k]) for k in range(2)], 1)
        out[key] = float(O.curve_loss(jnp.asarray(C), pr.Ct, pr.dt))
    rows.append(out); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}), flush=True)
json.dump(rows, open("runs/v2/e14_attrib.json", "w"), indent=1)
