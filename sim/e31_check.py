"""E31: checks of e31_core (vs shell_exact nominal, vs aroma3d axis-aligned crack), timing and dx accuracy."""
import json, time, sys
import numpy as np, jax, jax.numpy as jnp
import common as Cm, shell_exact as SE, aroma3d as A3, optimize as O
import e31_core as E

def log(*a): print(*a, flush=True)
cfg = Cm.lit_fast(); rates = E.rates_of(cfg)
rec = json.load(open("runs/v2/e30/core/bur_K5_t0.3_n1_s2.json"))
th, mats, doses = SE.from_desc(rec["design"])
pr = Cm.Problem("burst_then_sustain")
doses = doses / doses.sum(0, keepdims=True)
Cex = np.asarray(SE.curves(th, mats, doses, cfg))
lex = float(O.curve_loss(jnp.asarray(Cex), pr.Ct, pr.dt))
log("exact nominal loss", lex, "recorded", rec["loss"])
scen_axis = E.nominal_scenario(); scen_axis["active"][0] = True     # plane z = 0, full
sc2 = E.stack_scen([E.nominal_scenario(), scen_axis])
out = {}
for dx in (0.2, 0.15, 0.1, 0.075):
    S = E.Solver(E.Geom(dx=dx), n_reg=len(th))
    mat, reg = E.coat_fields(th, mats, S.depth)
    G, it = S.responses(mat, reg, sc2, rates); jax.block_until_ready(G)
    t0 = time.time(); G, it = S.responses(mat, reg, sc2, rates); jax.block_until_ready(G); w = time.time() - t0
    L = np.asarray(E.curve_losses(G, jnp.asarray(doses), pr.Ct, pr.dt))
    out[dx] = np.asarray(G)
    log(f"dx {dx} shape {S.shape} 2 scen {w:.2f}s it {np.asarray(it)} loss nominal {L[0]:.4f} (exact {lex:.4f}) half-crack {L[1]:.4f}")
# aroma3d E24 reference for the half crack at dx 0.05 octant
cfg3 = A3.Config3D.from_2d(cfg, dx=0.05)
sim, g = A3.make_simulator(cfg3)
desc = rec["design"]
m3, l3 = A3.shells_fields(desc, g)
C3 = np.asarray(sim(m3, l3, planes=((2, 0.0, 3.0),))["C"])
log("aroma3d dx0.05 half-crack loss", float(O.curve_loss(jnp.asarray(C3), pr.Ct, pr.dt)))
# random oblique scenario set accuracy vs dx
scen, w, ns = E.scenario_set((2, 2, 2), 7)
res = {}
for dx in (0.2, 0.15, 0.1, 0.075):
    S = E.Solver(E.Geom(dx=dx), n_reg=len(th))
    mat, reg = E.coat_fields(th, mats, S.depth)
    t0 = time.time(); G, it = S.responses(mat, reg, scen, rates); jax.block_until_ready(G); w1 = time.time() - t0
    t0 = time.time(); G, it = S.responses(mat, reg, scen, rates); jax.block_until_ready(G); w2 = time.time() - t0
    L = np.asarray(E.curve_losses(G, jnp.asarray(doses), pr.Ct, pr.dt))
    m, lq = E.place_aroma_multi(G, jnp.asarray(w), pr.Ct, pr.dt, jnp.asarray(cfg.amounts))
    res[dx] = L
    log(f"dx {dx}: 7 scen {w2:.2f}s (first {w1:.1f}) losses {np.round(L,4)} exp {float((w/w.sum()*L).sum()):.4f} robust-QP {float(lq)/w.sum():.4f}")
for dx in (0.2, 0.15, 0.1):
    log(f"dx {dx} max |dL| vs 0.075: {np.abs(res[dx]-res[0.075]).max():.4f}")
