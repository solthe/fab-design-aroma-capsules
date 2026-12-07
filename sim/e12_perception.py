"""E12: design for what is SMELLED, not for what is in the air (perceptual pre-compensation).

Perception model (time-intensity of odours; typical forms from flavour science, parameters approximate):
    adaptation state   a' = (C - a) / tau            (habituation to continuous exposure)
    perceived          P  = max(C - beta * a, 0) ** n    (Stevens power law, n about 0.3-0.7 for odours)
It is positively homogeneous in C (P(kC) = k^n P(C)), so curve SHAPES do not depend on absolute dose.
It is exactly invertible:  C = P^(1/n) + beta * a,  integrated forward in time.

The sketched targets are read as the desired PERCEIVED curves. Pre-compensation turns them into the
mouth-air target that produces them; the exact convex dosing (cmaes_bl) then runs unchanged.
Compared: the design for the raw target vs the design for the pre-compensated target, both judged by
the perceived-curve loss (each perceived curve rescaled to the target's area: units of P are arbitrary).
Robustness to the perception parameters: judged also under (n, tau, beta) different from the design's.
"""
import json, sys
import numpy as np, jax.numpy as jnp
import common as Cm, optimize as O, bench as Bn, designspaces as DS

PERC = dict(n=0.5, tau=20.0, beta=0.6)
ALT = [dict(n=0.35, tau=20.0, beta=0.6), dict(n=0.7, tau=20.0, beta=0.6), dict(n=0.5, tau=10.0, beta=0.6),
       dict(n=0.5, tau=40.0, beta=0.6), dict(n=0.5, tau=20.0, beta=0.3), dict(n=0.5, tau=20.0, beta=0.8)]
SUB = 8


def perceive(C, dt, n, tau, beta):
    C = np.asarray(C, float); P = np.zeros_like(C); a = np.zeros(C.shape[1]); h = dt / SUB
    for k in range(C.shape[0]):
        c0 = C[k - 1] if k else np.zeros(C.shape[1])
        for j in range(SUB):                                            # substeps, C linear in between
            c = c0 + (C[k] - c0) * (j + 1) / SUB
            a = a + h / tau * (c - a)
        P[k] = np.maximum(C[k] - beta * a, 0.0) ** n
    return P


def invert(P, dt, n, tau, beta):
    P = np.asarray(P, float); C = np.zeros_like(P); a = np.zeros(P.shape[1]); h = dt / SUB; cprev = np.zeros(P.shape[1])
    for k in range(P.shape[0]):
        # C[k] = P^(1/n) + beta * a(t_k), where a(t_k) depends on C[k] through the last substeps:
        # solve the scalar fixed point (contraction since beta*h/tau < 1)
        ck = P[k] ** (1.0 / n) + beta * a
        for _ in range(50):
            aa = a.copy()
            for j in range(SUB):
                aa = aa + h / tau * (cprev + (ck - cprev) * (j + 1) / SUB - aa)
            ck = P[k] ** (1.0 / n) + beta * aa
        a = aa; C[k] = ck; cprev = ck
    return C


def perceived_loss(C, Pt, dt, perc):
    P = perceive(C, dt, **perc)
    P = P * (Pt.sum(0) / np.maximum(P.sum(0), 1e-12))                  # same area per aroma
    return float(O.curve_loss(jnp.asarray(P), jnp.asarray(Pt), dt))


def spec_from(curves, t):
    return {"lime": [[float(a), float(b)] for a, b in zip(t, curves[:, 0])],
            "lavender": [[float(a), float(b)] for a, b in zip(t, curves[:, 1])]}


if __name__ == "__main__":
    targets = sys.argv[1:] or Cm.TARGETS
    res = []
    for tn in targets:
        pr = Cm.Problem(tn); t, dt = pr.t, pr.dt
        Pt = np.asarray(pr.Ct)                                           # desired PERCEIVED shape
        Cpre = invert(Pt, dt, **PERC)
        assert np.allclose(perceive(Cpre, dt, **PERC), Pt, rtol=1e-3, atol=1e-6 * Pt.max())
        pre = Cm.Problem(spec_from(Cpre, t))
        for s in (0, 1, 2):
            designs = {"raw target": {k: jnp.asarray(v) for k, v in np.load(f"runs/v2/bench/cmaes_bl_K6_{tn}_s{s}.npz").items()}}
            ev = Bn.VecEvalBL(pre, 6)
            x = Bn.m_cmaes(ev, 3500, s)
            designs["pre-compensated"], th, mass = ev.params_of(x)
            for name, p in designs.items():
                C = np.asarray(pr.sim_j(p)["C"])
                rec = dict(target=tn, seed=s, design=name, conc_loss=float(O.curve_loss(jnp.asarray(C), pr.Ct, dt)),
                           perc_loss=perceived_loss(C, Pt, dt, PERC),
                           perc_loss_alt=[perceived_loss(C, Pt, dt, q) for q in ALT],
                           C=C.tolist(), P=perceive(C, dt, **PERC).tolist())
                if name == "pre-compensated":
                    rec["shells"] = DS.describe_shells(th, 6.0, masses=np.asarray(mass))
                res.append(rec)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                                  if k in ("target", "seed", "design", "conc_loss", "perc_loss")}), flush=True)
        json.dump(dict(perc=PERC, alt=ALT, rows=res, Cpre={}), open(f"runs/v2/e12_perception_{'_'.join(t[:3] for t in targets)}.json", "w"))
