"""Design spaces for the fabricability ladder, all producing the simulator's parameter format
{mat_logits (3, nr, nz), aroma_logits (3, nr, nz)}.

  voxel     per-cell logits + 0.45 mm filter (checkpoint method E)          -> not directly buildable
  bead      one logit per printed bead ring (nozzle width x layer height)   -> multi-nozzle extrusion
  shells    K concentric shells, free thicknesses >= t_min                  -> panning / dip coating / moulding
  vec       a flat vector x in [0,1]^d of a K-shell design for gradient-free methods

For shells the r-z map depends only on the distance to the centre, so every design is a
sequence of coatings; thicknesses are continuous, so gradients flow through the boundaries.
"""
import math
import jax
import jax.numpy as jnp
import numpy as np

MATS = ("isomalt", "gelatin", "cocoa_butter")
AROS = ("none", "lime", "lavender")


# ------------------------------------------------------------------ bead grid
def bead_shape(grid, dx, bead_r, bead_z):
    cr, cz = max(1, int(round(bead_r / dx))), max(1, int(round(bead_z / dx)))
    return (math.ceil(grid["nr"] / cr), math.ceil(grid["nz"] / cz)), (cr, cz)


def bead_init(grid, dx, key, bead_r=0.8, bead_z=0.4, scale=0.1):
    (br, bz), _ = bead_shape(grid, dx, bead_r, bead_z)
    k1, k2 = jax.random.split(key)
    return dict(m=scale * jax.random.normal(k1, (3, br, bz)), a=scale * jax.random.normal(k2, (3, br, bz)))


def bead_params(th, grid, dx, bead_r=0.8, bead_z=0.4):
    _, (cr, cz) = bead_shape(grid, dx, bead_r, bead_z)
    up = lambda x: jnp.repeat(jnp.repeat(x, cr, axis=1), cz, axis=2)[:, :grid["nr"], :grid["nz"]]
    return dict(mat_logits=up(th["m"]), aroma_logits=up(th["a"]))


# ------------------------------------------------------------------ concentric shells
def shells_init(key, K=6, scale=0.1):
    k1, k2, k3 = jax.random.split(key, 3)
    return dict(t=scale * jax.random.normal(k1, (K - 1,)),
                m=scale * jax.random.normal(k2, (K, 3)), a=scale * jax.random.normal(k3, (K, 3)))


def shell_depths(t_raw, R, t_min=0.5):
    """Depths from the surface of the K-1 internal boundaries; every shell and the core >= t_min."""
    K = t_raw.shape[0] + 1
    frac = jax.nn.softmax(jnp.concatenate([t_raw, jnp.zeros(1)]))
    th = t_min + (R - K * t_min) * frac[:-1]
    return jnp.cumsum(th)


def shells_params(th, grid, R, dx, t_min=0.5, edge=None):
    edge = 0.25 * dx if edge is None else edge
    b = shell_depths(th["t"], R, t_min)                       # (K-1,)
    d = (R - grid["rho"])[None]                               # depth below the surface
    s = jax.nn.sigmoid((d - b[:, None, None]) / edge)         # beyond boundary k
    one = jnp.ones_like(d); zero = jnp.zeros_like(d)
    w = jnp.concatenate([one, s], 0) - jnp.concatenate([s, zero], 0)   # (K, nr, nz) membership
    return dict(mat_logits=jnp.einsum("knz,kc->cnz", w, th["m"]),
                aroma_logits=jnp.einsum("knz,kc->cnz", w, th["a"]))


# ------------------------------------------------------------------ flat vectors (gradient-free methods)
def vec_dim(K):
    return (K - 1) + 6 * K


def vec_to_shells(x, K):
    x = jnp.asarray(x)
    t = (x[:K - 1] - 0.5) * 6.0
    m = jax.nn.one_hot(jnp.argmax(x[K - 1:4 * K - 1].reshape(K, 3), 1), 3) * 10.0
    a = jax.nn.one_hot(jnp.argmax(x[4 * K - 1:].reshape(K, 3), 1), 3) * 10.0
    return dict(t=t, m=m, a=a)


def shells_to_vec(shells, R=6.0, t_min=0.5):
    """Human-readable list (outside -> core) of dict(t mm, m, a) -> x."""
    K = len(shells)
    th = np.array([s["t"] for s in shells], float)
    th = th * R / th.sum()
    frac = np.clip(th - t_min, 1e-3, None) / (R - K * t_min)
    t = np.log(frac[:-1] / frac[-1])
    x = np.zeros(vec_dim(K))
    x[:K - 1] = np.clip(t / 6.0 + 0.5, 0, 1)
    for k, s in enumerate(shells):
        x[K - 1 + 3 * k + MATS.index(s["m"])] = 1.0
        x[4 * K - 1 + 3 * k + AROS.index(s["a"])] = 1.0
    return x


def describe_shells(th, R, t_min=0.5, masses=None):
    b = np.asarray(shell_depths(jnp.asarray(th["t"]), R, t_min))
    e = np.concatenate([[0.0], b, [R]])
    m = np.argmax(np.asarray(th["m"]), 1)
    rows = []
    for k in range(len(m)):
        r = dict(depth_mm=[round(float(e[k]), 3), round(float(e[k + 1]), 3)],
                 thickness_mm=round(float(e[k + 1] - e[k]), 3), material=MATS[m[k]])
        if masses is not None:
            r["lime_mass"], r["lavender_mass"] = [round(float(v), 4) for v in masses[k]]
        else:
            r["aroma"] = AROS[int(np.argmax(np.asarray(th["a"])[k]))]
        rows.append(r)
    return rows


def hard(params):
    """One material and one aroma per cell (what gets fabricated)."""
    return jax.tree_util.tree_map(lambda x: 10.0 * jax.nn.one_hot(jnp.argmax(x, 0), x.shape[0], axis=0), params)
