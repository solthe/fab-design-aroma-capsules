"""E27/E28 helper: the aroma simulator with the EATER parameters as traced inputs.

aroma_sim.make_simulator bakes the Config into the compiled function, so every eater (and every bite
time) costs a fresh compile. Here the 10 uncertain rates of robust.RANGES (order = e11_measure.KEYS:
v_iso v_gel v_cb c_iso c_gel c_cb k_lime k_lav lam t_bite) are a vector argument, so one compiled,
vmapped function scores a design for many eaters x bite times. Everything else is Cm.lit_fast().
Checked against Problem.sim_j / curve_loss in e27_sim.py's __main__ (must agree to float precision).
"""
import dataclasses, json
import numpy as np
import jax, jax.numpy as jnp
import aroma_sim as A, common as Cm, optimize as O, robust as RB

KEYS = list(RB.RANGES)
BASE = Cm.lit_fast()
NOM = np.array([BASE.speeds[0], BASE.speeds[1], BASE.speeds[2], *BASE.chew,
                BASE.kappa[2][0], BASE.kappa[2][1], BASE.lam, BASE.t_bite], float)


def theta_of(cfg):
    return np.array([*cfg.speeds, *cfg.chew, cfg.kappa[2][0], cfg.kappa[2][1], cfg.lam, cfg.t_bite], float)


def cfg_of(th):
    th = [float(x) for x in th]
    return dataclasses.replace(BASE, speeds=tuple(th[0:3]), chew=tuple(th[3:6]),
                               kappa=((1.0, 1.0), (1.0, 1.0), (th[6], th[7])), lam=th[8], t_bite=th[9])


class PSim:
    """loss/f2 of one design (params dict) at a batch of eater vectors theta (n, 10)."""

    def __init__(self, target):
        cfg = BASE
        self.cfg = cfg
        self.grid = A.build_grid(cfg)
        g = self.grid
        n_in = int(round(cfg.T / cfg.dt / cfg.n_out)); dt = cfg.T / (cfg.n_out * n_in)
        self.t = np.arange(1, cfg.n_out + 1) * cfg.T / cfg.n_out
        self.dto = float(self.t[1] - self.t[0])
        spec = Cm.load_spec(target)
        self.Ct1 = jnp.asarray(O.target_curves(spec, dataclasses.replace(cfg, lam=1.0), self.t))  # x 1/lam
        Vw, dx, beta = g["Vw"], cfg.dx, 8.0
        amounts = jnp.asarray(cfg.amounts)

        def simulate(params, th):
            m = jax.nn.softmax(beta * params["mat_logits"], axis=0)          # filter_radius = 0 (evaluation)
            a = jax.nn.softmax(beta * params["aroma_logits"], axis=0)
            v = jnp.tensordot(th[0:3], m, axes=1)
            chew_m = jnp.tensordot(th[3:6], m, axes=1)
            kapM = jnp.array([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]]).at[2].set(th[6:8])
            kap = jnp.tensordot(kapM.T, m, axes=1)
            p = a[1:]
            mass = (p * (g["phi0"] * Vw)).sum((1, 2)) + 1e-12
            q0 = amounts[:, None, None] * p / mass[:, None, None]
            lam, tb = th[8], th[9]

            def step(state, t):
                phi, q, C = state
                s_b = jax.nn.sigmoid((t - tb) / cfg.chew_width)
                chew = 1.0 + (chew_m - 1.0) * s_b
                gr = A.erosion_gradient(phi, dx)
                dphi = jnp.minimum(dt * chew * v * gr, phi)
                rel = q * dphi * Vw
                C2 = C * jnp.exp(-lam * dt) + (rel * kap).sum((1, 2)) / cfg.V_mouth
                return (phi - dphi, q, C2), None

            def chunk(state, k):
                ts = (k * n_in + jnp.arange(n_in)) * dt
                state, _ = jax.lax.scan(step, state, ts)
                return state, state[2]

            _, Cs = jax.lax.scan(chunk, (g["phi0"], q0, jnp.zeros(2)), jnp.arange(cfg.n_out))
            return Cs

        sel = np.arange(len(self.t))[(np.abs(self.t / 5 - np.round(self.t / 5)) < 1e-6)]

        def score(params, th):
            C = simulate(params, th)
            Ct = self.Ct1 / th[8]
            L = O.curve_loss(C, Ct, self.dto)
            cum, cumt = jnp.cumsum(C, 0) * self.dto, jnp.cumsum(Ct, 0) * self.dto
            d = 100 * (cum[sel] - cumt[sel]) / cumt[-1]
            f2 = 50 * jnp.log10(100 / jnp.sqrt(1 + jnp.mean(d ** 2, 0)))
            return L, f2, C

        self.score1 = jax.jit(score)
        self.scoreN = jax.jit(jax.vmap(score, in_axes=(None, 0)))
        self.lossN = jax.jit(jax.vmap(lambda p, th: score(p, th)[0], in_axes=(None, 0)))

    def ct(self, th):
        return np.asarray(self.Ct1) / th[8]


def load_desc_params(desc, grid):
    from e15_design_space import desc_to_params
    return desc_to_params(desc, grid)


if __name__ == "__main__":
    import time, sys
    from e15_design_space import desc_to_params
    from e20_fresh import f2_both
    tn = sys.argv[1] if len(sys.argv) > 1 else "sequential"
    ps = PSim(tn)
    desc = json.load(open(f"runs/v2/recipes/{tn}_K5.json"))["design"]
    p = desc_to_params(desc, ps.grid)
    test = RB.sample_cfgs(4, 2027)
    TH = np.array([theta_of(c) for c in test])
    t0 = time.time(); L, F, C = ps.scoreN(p, jnp.asarray(TH)); L.block_until_ready(); print("first call", time.time() - t0)
    t0 = time.time(); L2 = ps.lossN(p, jnp.asarray(np.repeat(TH, 4, 0))); L2.block_until_ready(); print("16 eaters", time.time() - t0)
    for j, c in enumerate(test):
        pr = Cm.Problem(tn, c)
        Cr = np.asarray(pr.sim_j(p)["C"])
        Lr = float(O.curve_loss(jnp.asarray(Cr), pr.Ct, pr.dt))
        fa, _ = f2_both(Cr, np.asarray(pr.Ct), pr.t, pr.dt)
        print(j, "ref", round(Lr, 6), fa.round(3), "psim", round(float(L[j]), 6), np.asarray(F[j]).round(3),
              "maxdiff C", float(np.abs(Cr - np.asarray(C[j])).max()))


# ------------------------------------------------------------------ region responses with traced eater rates
def make_presp(sub=4):
    """presp(ml, reg, th) -> G (R, n_out, 2): bilevel.response with the eater vector th traced.
    Stores only the per-region dissolved fraction (not the phi history), so it can be vmapped over
    many candidates x eaters."""
    cfg = BASE
    g = A.build_grid(cfg)
    n_out = cfg.n_out * sub
    n_in = int(round(cfg.T / cfg.dt / n_out)); dt = cfg.T / (n_out * n_in)
    Vw, dx = g["Vw"], cfg.dx
    w0 = g["phi0"] * Vw

    def presp(ml, reg, th):
        m = jax.nn.softmax(8.0 * ml, axis=0)
        v = jnp.tensordot(th[0:3], m, axes=1)
        chew_m = jnp.tensordot(th[3:6], m, axes=1)
        lam, tb = th[8], th[9]
        vol_r = jnp.einsum("rnz,nz->r", reg, w0) + 1e-12

        def step(phi, t):
            s_b = jax.nn.sigmoid((t - tb) / cfg.chew_width)
            chew = 1.0 + (chew_m - 1.0) * s_b
            gr = A.erosion_gradient(phi, dx)
            return phi - jnp.minimum(dt * chew * v * gr, phi), None

        def chunk(phi, k):
            ts = (k * n_in + jnp.arange(n_in)) * dt
            phi, _ = jax.lax.scan(step, phi, ts)
            return phi, jnp.einsum("rnz,nz->r", reg, (g["phi0"] - phi) * Vw) / vol_r

        _, F = jax.lax.scan(chunk, g["phi0"], jnp.arange(n_out))          # (n_out, R)
        F = jnp.concatenate([jnp.zeros((1, F.shape[1])), F], 0)
        dF = jnp.diff(F, axis=0).T                                         # (R, n_out)
        kapM = jnp.array([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]]).at[2].set(th[6:8])
        kap_r = jnp.einsum("rnz,cnz,ca->ra", reg * w0, m, kapM) / vol_r[:, None]
        a = jnp.exp(-lam * (cfg.T / n_out))

        def st(c, u):
            c = c * a + u / cfg.V_mouth
            return c, c
        Cu = jax.lax.scan(st, jnp.zeros(dF.shape[0]), dF.T)[1].T[:, sub - 1::sub]
        return Cu[..., None] * kap_r[:, None, :]
    return presp, g
