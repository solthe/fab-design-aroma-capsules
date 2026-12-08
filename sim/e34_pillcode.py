"""E34-SOTA: the closest state-of-the-art method, transplanted onto our exact physics.

PILL-CoDe (Padhy et al. 2026, CAD) designs a pill as a continuous multi-material density (phase) field and
optimises it with gradients (autodiff + Adam) for a target release curve. Our checkpoint method (Nov 17) was the
same family (density field, softmax sharpening, Adam). Here the field is radial: N = 20 shells of 0.3 mm (the
minimum coat), each with a soft material mix p_k = softmax(beta * a_k) and soft aroma shares (softmax over shells
per aroma). Mixed properties are interpolated linearly (speed, chew factor, fat retention), as density methods do.
Gradients: the exact solver's bisection inverse W^-1 has no useful gradient, so it is wrapped with one Newton step
around a stop_gradient solution (implicit-function gradient dT/du = 1/W'(T)).
Schedule: beta 1 -> 64 (geometric), Adam lr 0.1 (tuned: beta_max 16 / lr 0.05 left a 0.2-0.4 hardening gap,
see runs/v2/e34/pill_b16_lr005 and E34 notes), S steps, R restarts; final design = argmax material per shell
(adjacent equal shells merged), aroma shares kept; scored with the exact hard solver.
Budget: each step = 1 forward + 1 backward solve; we count 1 step = 1 evaluation (generous to this method).
argv: target seed [steps=1150] [restarts=3]  -> 3450 evaluations, the cmaes_bl budget is 3500.
Output: runs/v2/e34/pillcode_{target}_s{seed}.json"""
import json, os, sys, time
import numpy as np, jax, jax.numpy as jnp, optax
import common as Cm, shell_exact as SE, optimize as O, robust as RB

N, H = 20, 0.3
LR, BMAX = 0.1, 64.0
OUT = "runs/v2/e34"


def W_inv_d(u, c, tb, w):
    T0 = jax.lax.stop_gradient(SE._W_inv(u, c, tb, w))
    Wp = 1.0 + (c - 1.0) * jax.nn.sigmoid((T0 - tb) / w)
    return T0 - (SE._W(T0, c, tb, w) - u) / Wp


def soft_responses(v, c, kap, rates, cfg):
    R = cfg.R_cap; w = cfg.chew_width; tb = rates["t_bite"]; K = v.shape[0]
    D = jnp.minimum(jnp.arange(K + 1) * H, R).at[-1].set(R)
    def cross(T_in, k):
        return W_inv_d(SE._W(T_in, c[k], tb, w) + (D[k + 1] - D[k]) / v[k], c[k], tb, w), T_in
    _, T_in = jax.lax.scan(cross, jnp.float32(0.0), jnp.arange(K))
    n = cfg.n_out * SE.SUB; dt = cfg.T / n; t = (jnp.arange(n) + 1) * dt
    def depth(k):
        prog = v[k] * (SE._W(t, c[k], tb, w) - SE._W(T_in[k], c[k], tb, w))
        return jnp.clip(D[k] + jnp.where(t > T_in[k], prog, 0.0), D[k], D[k + 1])
    d = jax.vmap(depth)(jnp.arange(K))
    vol = lambda x: R ** 3 - (R - x) ** 3
    share = (vol(d) - vol(D[:-1, None])) / (vol(D[1:, None]) - vol(D[:-1, None]) + 1e-12)
    rel = jnp.diff(jnp.concatenate([jnp.zeros((K, 1)), share], 1), axis=1)
    rel = rel[:, :, None] * kap[:, None, :] / cfg.V_mouth
    decay = jnp.exp(-rates["lam"] * dt)
    _, Cs = jax.lax.scan(lambda Cp, r: (Cp * decay + r, Cp * decay + r), jnp.zeros((K, 2)), jnp.moveaxis(rel, 1, 0))
    return jnp.moveaxis(Cs[SE.SUB - 1::SE.SUB], 1, 0)


def main():
    tn, seed = sys.argv[1], int(sys.argv[2])
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 1150
    restarts = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    os.makedirs(OUT, exist_ok=True); path = f"{OUT}/pillcode_{tn}_s{seed}.json"
    if os.path.exists(path): print("exists", path); return
    pr = Cm.Problem(tn); cfg = pr.cfg; rates = SE.rates_of(cfg); Ct = jnp.asarray(pr.Ct); dt = pr.dt
    amounts = jnp.asarray(cfg.amounts)

    def loss_fn(p, beta):
        P = jax.nn.softmax(beta * p["a"], 1)                                  # (N, 3)
        v = P @ rates["speeds"]; c = P @ rates["chew"]; kap = P @ rates["kappa"]
        m = jax.nn.softmax(p["d"], 0) * amounts[None]                         # (N, 2)
        G = soft_responses(v, c, kap, rates, cfg)
        return O.curve_loss(jnp.einsum("kta,ka->ta", G, m), Ct, dt)

    opt = optax.adam(LR)
    @jax.jit
    def step(p, s, beta):
        L, g = jax.value_and_grad(loss_fn)(p, beta)
        up, s = opt.update(g, s, p); return optax.apply_updates(p, up), s, L

    def hard_eval(p):
        mats = np.asarray(jnp.argmax(p["a"], 1)); m = np.asarray(jax.nn.softmax(p["d"], 0) * amounts[None])
        th = np.full(N, H, np.float32)
        C = np.asarray(jnp.einsum("kta,ka->ta", SE.responses(th, mats, cfg), m))
        return float(O.curve_loss(jnp.asarray(C), Ct, dt)), C, mats, m

    rng = np.random.default_rng(seed); t0 = time.time(); trace = []; best = None; nev = 0
    betas = np.geomspace(1.0, BMAX, steps); soft_last = []
    for r in range(restarts):
        p = dict(a=jnp.asarray(rng.normal(0, 0.5, (N, 3)), jnp.float32), d=jnp.asarray(rng.normal(0, 0.5, (N, 2)), jnp.float32))
        s = opt.init(p)
        for i in range(steps):
            p, s, L = step(p, s, jnp.float32(betas[i])); nev += 1
            if i == steps - 1: soft_last.append(float(L))
            if i % 25 == 0 or i == steps - 1:
                Lh = hard_eval(p)[0]
                bl = Lh if best is None else min(best[0], Lh)
                trace.append((nev, bl))
                if best is None or Lh < best[0]: best = (Lh, p)
    Lh, C, mats, m = hard_eval(best[1])
    # merge adjacent shells of equal material into coats (description, surface -> core)
    desc = []
    for k in range(N):
        if desc and desc[-1]["material"] == SE.MATS[mats[k]]:
            desc[-1]["thickness_mm"] += H; desc[-1]["lime_mass"] += float(m[k, 0]); desc[-1]["lavender_mass"] += float(m[k, 1])
        else:
            desc.append(dict(thickness_mm=H, material=SE.MATS[mats[k]], lime_mass=float(m[k, 0]), lavender_mass=float(m[k, 1])))
    f2 = [float(x) for x in RB.f2_of(C, np.asarray(Ct), pr.t, dt)]
    json.dump(dict(method="pillcode", target=tn, seed=seed, budget=steps * restarts, evals=nev, loss=Lh, f2=f2, soft_loss_last=soft_last, lr=LR, beta_max=BMAX,
                   n_coats=len(desc), design=desc, wall_s=time.time() - t0,
                   trace_idx=[a for a, _ in trace], trace=[b for _, b in trace]), open(path, "w"), indent=1)
    print("pillcode", tn, seed, "loss", round(Lh, 5), "coats", len(desc), "f2", np.round(f2, 1), "s", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
