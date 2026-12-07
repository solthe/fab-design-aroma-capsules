"""E23: are the conclusions robust to model FORM (mechanisms the simulator leaves out)?

Same erosion as aroma_sim (validated: the 'base' form reproduces it), plus two time-varying mechanisms:
  swelling   gelatin hydrates as it is sucked: its erosion speed becomes v_gel * (1 + a (1 - exp(-t / 10 s)))
             a = +0.5 (softening, faster) or a = -0.3 (a swollen gel skin, slower)
  saliva     chewing stimulates saliva flow and swallowing: clearance lam(t) = lam0 (1 + b sigmoid((t - t_bite) / 1 s)),
             b = 1 (doubles after the bite)
Every benchmark design (E3: 7 methods x 4 targets x up to 5 seeds) is re-scored under each form.
Criterion: Kendall tau between design rankings (per target) with and without each mechanism >= 0.8,
and whether the method ranking (mean over seeds) changes.
Usage: python e23_modelform.py TARGET
"""
import dataclasses, glob, json, os, sys
import numpy as np, jax, jax.numpy as jnp
from scipy.stats import kendalltau
import aroma_sim as A, common as Cm, optimize as O, designspaces as DS

FORMS = {"base": (0.0, 0.0), "swell+": (0.5, 0.0), "swell-": (-0.3, 0.0), "saliva": (0.0, 1.0), "swell+ & saliva": (0.5, 1.0)}
TAU_S = 10.0


def make_curve(cfg, a_sw, b_sal):
    grid = A.build_grid(cfg)
    n_in = int(round(cfg.T / cfg.dt / cfg.n_out)); dt = cfg.T / (cfg.n_out * n_in); dx, Vw = cfg.dx, grid["Vw"]

    def curve(params, beta=8.0):
        m = jax.nn.softmax(beta * params["mat_logits"], axis=0)
        v = jnp.tensordot(jnp.asarray(cfg.speeds), m, axes=1)
        gel = m[1]
        chew_m = jnp.tensordot(jnp.asarray(cfg.chew), m, axes=1)
        kap = jnp.tensordot(jnp.asarray(cfg.kappa).T, m, axes=1)
        a = jax.nn.softmax(beta * params["aroma_logits"], axis=0)[1:]
        load = a * grid["phi0"] * Vw
        Am0 = jnp.asarray(cfg.amounts)[:, None, None] * load / (load.sum((1, 2), keepdims=True) + 1e-12)

        def step(state, t):
            phi, Am, C = state
            chew = 1.0 + (chew_m - 1.0) * jax.nn.sigmoid((t - cfg.t_bite) / cfg.chew_width)
            sw = 1.0 + gel * a_sw * (1.0 - jnp.exp(-t / TAU_S))
            g = A.erosion_gradient(phi, dx)
            dphi = jnp.minimum(dt * chew * sw * v * g, phi)
            frac = jnp.where(phi > 1e-9, dphi / jnp.maximum(phi, 1e-9), 0.0)
            rel = Am * frac
            Am = Am - rel; phi = phi - dphi
            dair = jnp.einsum("cij,cij->c", rel, kap)
            lam = cfg.lam * (1.0 + b_sal * jax.nn.sigmoid(t - cfg.t_bite))
            C = C * jnp.exp(-lam * dt) + dair / cfg.V_mouth
            return (phi, Am, C), None

        def chunk(state, k):
            state, _ = jax.lax.scan(step, state, (k * n_in + jnp.arange(n_in)) * dt)
            return state, state[2]

        _, Cs = jax.lax.scan(chunk, (grid["phi0"], Am0, jnp.zeros(2)), jnp.arange(cfg.n_out))
        return Cs
    return jax.jit(curve)


def designs(tn):
    out = []
    for f in sorted(glob.glob(f"runs/v2/bench/*_K[46]_{tn}_s[0-4].npz")):
        meth = os.path.basename(f).split(f"_K")[0]
        p = {k: jnp.asarray(v) for k, v in np.load(f).items()}
        if not meth.endswith("_bl"):
            p = DS.hard(p)
        out.append((os.path.basename(f)[:-4], meth, p))
    return out


if __name__ == "__main__":
    tn = sys.argv[1]
    pr = Cm.Problem(tn); cfg0 = dataclasses.replace(pr.cfg, filter_radius=0.0)
    D = designs(tn)
    res = {name: {} for name, _, _ in D}
    for form, (a_sw, b_sal) in FORMS.items():
        cv = make_curve(cfg0, a_sw, b_sal)
        for name, meth, p in D:
            C = cv(p)
            res[name][form] = float(O.curve_loss(C, pr.Ct, pr.dt))
    # validation: base form vs the main simulator
    err = max(abs(res[n]["base"] - float(O.curve_loss(pr.sim_j(p)["C"], pr.Ct, pr.dt))) for n, _, p in D[:5])
    meths = sorted({m for _, m, _ in D})
    summary = dict(target=tn, validation_max_abs_err=err, n_designs=len(D), forms={})
    base = np.array([res[n]["base"] for n, _, _ in D])
    for form in FORMS:
        x = np.array([res[n][form] for n, _, _ in D])
        mm = {m: float(np.mean([res[n][form] for n, mt, _ in D if mt == m])) for m in meths}
        summary["forms"][form] = dict(tau_designs=float(kendalltau(base, x)[0]), method_mean=mm,
                                      method_rank=sorted(mm, key=mm.get), median_loss=float(np.median(x)))
    os.makedirs("runs/v2/e23", exist_ok=True)
    json.dump(dict(summary=summary, losses=res), open(f"runs/v2/e23/{tn[:3]}.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
