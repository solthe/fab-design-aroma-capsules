import jax
jax.config.update("jax_enable_x64", True)

import dataclasses
import numpy as np
import jax.numpy as jnp
import aroma_sim as A


def uniform(cfg, grid, mat=0, aroma=0):
    """Whole capsule one material, one aroma."""
    return A.layered_params(cfg, [cfg.R_cap], [mat], [aroma], grid)


def test_volume():
    cfg = A.Config(R_cap=3.0)
    g = A.build_grid(cfg)
    vol = float((g["phi0"] * g["Vw"]).sum())
    assert abs(vol / (4 / 3 * np.pi * 3.0**3) - 1) < 0.01


def test_shrinking_sphere_analytic():
    # single material, uniform lime, no chew boost: M/A = 1 - (1 - v t / R)^3
    cfg = A.Config(R_cap=3.0, T=18.0, dt=0.02, n_out=36, chew_boost=1.0, speeds=(0.15, 0.08, 0.02))
    sim_fn, g = A.make_simulator(cfg)
    out = sim_fn(uniform(cfg, g))
    t = np.asarray(out["t"])
    exact = 1 - np.clip(1 - 0.15 * t / 3.0, 0, 1) ** 3
    err = np.abs(np.asarray(out["M"][:, 0]) - exact).max()
    assert err < 0.03, err
    # (lavender is not asserted zero: by design its tiny softmax residue is renormalized to the full amount)


def test_mass_conservation():
    cfg = A.Config(R_cap=3.0, T=20.0, n_out=20, leak=(0.05, 0.02, 0.01))
    sim_fn, g = A.make_simulator(cfg)
    p = A.layered_params(cfg, [1.0, 1.5, 2.2, 3.0], [1, 2, 1, 0], [1, -1, 0, -1], g)
    out = sim_fn(p)
    total = np.asarray(out["M"][-1] + out["remaining"])
    np.testing.assert_allclose(total, np.asarray(out["total"]), rtol=1e-9)


def test_dt_convergence():
    base = A.Config(R_cap=3.0, T=20.0, n_out=80)
    onsets = []
    for dt in (0.04, 0.02):
        cfg = dataclasses.replace(base, dt=dt)
        sim_fn, g = A.make_simulator(cfg)
        p = A.layered_params(cfg, [1.0, 1.5, 2.2, 3.0], [1, 2, 1, 0], [1, -1, 0, -1], g)
        onsets.append(np.asarray(A.onset_times(sim_fn(p), sharp=1e-3)))
    assert np.abs(onsets[0] - onsets[1]).max() < 0.5, onsets


def test_gradient_matches_finite_difference():
    cfg = A.Config(R_cap=2.0, T=10.0, dt=0.04, n_out=20, leak=(0.02, 0.02, 0.02))
    sim_fn, g = A.make_simulator(cfg)
    p0 = A.layered_params(cfg, [0.7, 1.2, 2.0], [1, 2, 0], [1, -1, 0], g)
    rng = np.random.default_rng(0)
    p0 = jax.tree_util.tree_map(lambda x: x + 0.05 * jnp.asarray(rng.standard_normal(x.shape)), p0)
    target = A.pulse(jnp.arange(1, 21) * 0.5, 4.0, 1.5)

    def loss(p):
        out = sim_fn(p)
        return ((out["C"][:, 0] - target) ** 2).sum() + ((out["C"][:, 1] - 0.5 * target) ** 2).sum()

    gr = jax.grad(loss)(p0)
    flat = np.asarray(gr["mat_logits"]).ravel()
    idx = np.argsort(-np.abs(flat))[[0, 5, 20, 60, 120]]      # voxels that matter
    for i in idx:
        e = np.zeros(flat.shape); e[i] = 1e-6
        e = jnp.asarray(e).reshape(p0["mat_logits"].shape)
        fd = (loss({**p0, "mat_logits": p0["mat_logits"] + e}) -
              loss({**p0, "mat_logits": p0["mat_logits"] - e})) / 2e-6
        assert abs(fd - flat[i]) < 1e-4 * max(1.0, abs(fd)), (i, float(fd), flat[i])
