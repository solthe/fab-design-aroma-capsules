"""E25: proposal checkup. Tests the success criteria of the original proposal (proposal/proposal.tex, section 4)
with the current (v2, literature) simulator, on the proposal's own goal: lime at 5 s, lavender at 20 s
(= targets/sequential.json, whose curves PEAK at 5 s and 20 s; their onsets at 10% of peak are 1.0 s and 11.4 s).

1. Hits the target: lime first, then lavender, each within 3 s; less overlap than the proposal's baselines
   (a) mixed matrix, (b) coated particle, (c) trial and error (best of 20 random 4-layer designs, 5 seeds),
   (d) ours: the 5-coat dip-coating recipe (E6/E13) and cmaes_bl K6 (E3).
   Two readings of "start time": onset (10% of peak, the proposal's definition) vs. the target's onsets, and
   peak time vs. 5 s / 20 s.
2. Holds up: every single +-10% change of each literature rate (11 rates); lime still first, both within 3 s.
3. Trust: time-step convergence of the onsets (< 0.5 s criterion), dt 0.05 / 0.025 / 0.0125.
4. Timing map (proposal step 3): onset and peak pairs reachable by 2000 random designs of the proposal's own
   4-layer space (layers >= 0.5 mm), and by 2000 random 5-coat designs at 0.3 mm.
Writes runs/v2/e25_proposal_check.json and figs/e25_timing_map.png.
"""
import dataclasses, json, sys, time
import numpy as np
import common as Cm, baselines as BA, designspaces as DS, robust as RB
from e15_design_space import desc_to_params

TN = "sequential"


def curves_metrics(pr, p):
    C = np.asarray(pr.sim_j(p)["C"]); Ct = np.asarray(pr.Ct); t = pr.t
    on = lambda X: [float(np.interp(0.1 * X[:, i].max(), np.maximum.accumulate(X[:, i]), t)) for i in range(2)]
    pk = lambda X: [float(t[np.argmax(X[:, i])]) for i in range(2)]
    import optimize as O, aroma_sim as A, jax.numpy as jnp
    out = pr.sim_j(p)
    return dict(loss=float(O.curve_loss(jnp.asarray(C), pr.Ct, pr.dt)), onset=on(C), onset_target=on(Ct),
                peak=pk(C), peak_target=pk(Ct), overlap=float(A.overlap(out)),
                f2=[float(x) for x in RB.f2_of(C, Ct, t, pr.dt)])


def hits(m, tol=3.0):
    on_ok = all(abs(a - b) <= tol for a, b in zip(m["onset"], m["onset_target"]))
    pk_ok = all(abs(a - b) <= tol for a, b in zip(m["peak"], m["peak_target"]))
    return dict(order=m["onset"][0] < m["onset"][1], onsets_within_3s=on_ok, peaks_within_3s=pk_ok)


def main():
    t0 = time.time(); R = {}
    pr = Cm.Problem(TN); spec = pr.spec
    ev = BA.Evaluator(spec, pr.cfg)
    # ---- 1. comparison
    designs = {"(a) mixed matrix": BA.run_A(ev), "(b) coated particle": BA.run_B(ev)}
    for s in range(5):
        designs[f"(c) trial and error s{s}"] = BA.run_C(ev, seed=s, n=20)
    designs["(d) 5-coat recipe (0.3 mm)"] = desc_to_params(json.load(open(f"runs/v2/recipes/{TN}_K5.json"))["design"], pr.grid)
    for s in (0, 1):
        d = np.load(f"runs/v2/bench/cmaes_bl_K6_{TN}_s{s}.npz")
        designs[f"(d) cmaes_bl K6 s{s}"] = {k: np.asarray(d[k]) for k in d}
    R["compare"] = {}
    for k, p in designs.items():
        m = curves_metrics(pr, p); m.update(hits(m)); R["compare"][k] = m
        print(f"{k:30s} loss {m['loss']:.3f} onset {m['onset'][0]:5.1f}/{m['onset'][1]:5.1f} (tgt {m['onset_target'][0]:.1f}/{m['onset_target'][1]:.1f}) "
              f"peak {m['peak'][0]:4.0f}/{m['peak'][1]:4.0f} overlap {m['overlap']:.2f} f2 {m['f2'][0]:.0f}/{m['f2'][1]:.0f} "
              f"order {m['order']} on3 {m['onsets_within_3s']} pk3 {m['peaks_within_3s']}", flush=True)
    # ---- 2. +-10% one at a time on the recipe
    p = designs["(d) 5-coat recipe (0.3 mm)"]; b = pr.cfg
    def rep(name, f):
        sp, ch = list(b.speeds), list(b.chew); ka = [list(x) for x in b.kappa]; lam, tb = b.lam, b.t_bite
        if name.startswith("v_"): sp["iso gel cb".split().index(name[2:])] *= f
        elif name.startswith("c_"): ch["iso gel cb".split().index(name[2:])] *= f
        elif name == "k_lime": ka[2][0] = min(1.0, ka[2][0] * f)
        elif name == "k_lav": ka[2][1] = min(1.0, ka[2][1] * f)
        elif name == "lam": lam *= f
        elif name == "t_bite": tb *= f
        return dataclasses.replace(b, speeds=tuple(sp), chew=tuple(ch), kappa=tuple(tuple(x) for x in ka), lam=lam, t_bite=tb)
    R["pm10"] = {}
    for name in ["v_iso", "v_gel", "v_cb", "c_iso", "c_gel", "c_cb", "k_lime", "k_lav", "lam", "t_bite"]:
        for f in (0.9, 1.1):
            m = curves_metrics(Cm.Problem(TN, rep(name, f)), p); m.update(hits(m)); R["pm10"][f"{name} x{f}"] = m
            print(f"  {name} x{f}: onset {m['onset'][0]:.1f}/{m['onset'][1]:.1f} peak {m['peak'][0]:.0f}/{m['peak'][1]:.0f} "
                  f"f2 {m['f2'][0]:.0f}/{m['f2'][1]:.0f} order {m['order']} on3 {m['onsets_within_3s']} pk3 {m['peaks_within_3s']}", flush=True)
    # ---- 3. dt convergence (onsets)
    R["dt"] = {}
    for dt in (0.05, 0.025, 0.0125):
        m = curves_metrics(Cm.Problem(TN, dataclasses.replace(b, dt=dt)), p); R["dt"][str(dt)] = m
        print(f"  dt {dt}: onset {m['onset']} peak {m['peak']} loss {m['loss']:.4f}", flush=True)
    json.dump(R, open("runs/v2/e25_proposal_check.json", "w"), indent=1)
    # ---- 4. timing map
    rng = np.random.default_rng(0); maps = {"proposal 4-layer (>= 0.5 mm)": [], "5 coats (>= 0.3 mm)": []}
    for i in range(2000):
        m = curves_metrics(pr, BA.layered_from_x(ev, rng.random(8)))
        maps["proposal 4-layer (>= 0.5 mm)"].append(m["onset"] + m["peak"])
    import jax
    for i in range(2000):
        K = 5; th = rng.random(K); mats = rng.integers(0, 3, K); lime = rng.integers(0, K); lav = rng.integers(0, K)
        depth = np.cumsum(0.3 + th * 1.2)   # coats 0.3-1.5 mm thick from the surface; the last one fills the core
        desc, d0 = [], 0.0
        for k in range(K):
            desc.append(dict(depth_mm=[float(d0), float(depth[k])], thickness_mm=float(depth[k] - d0),
                             material=["isomalt", "gelatin", "cocoa_butter"][mats[k]],
                             lime_mass=float(k == lime), lavender_mass=float(k == lav)))
            d0 = depth[k]
        try:
            m = curves_metrics(pr, desc_to_params(desc, pr.grid)); maps["5 coats (>= 0.3 mm)"].append(m["onset"] + m["peak"])
        except Exception as e:
            print("skip", e); break
        if i % 500 == 0: print("map", i, time.time() - t0, flush=True)
    R["map"] = {k: np.asarray(v).tolist() for k, v in maps.items()}
    json.dump(R, open("runs/v2/e25_proposal_check.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, j, ttl, tgt in ((axs[0], 0, "onset (10% of peak)", R["compare"]["(d) 5-coat recipe (0.3 mm)"]["onset_target"]),
                            (axs[1], 2, "peak time", [5, 20])):
        for (k, v), c in zip(maps.items(), ("#9a9a9a", "#f47230")):
            v = np.asarray(v); v = v[np.isfinite(v).all(1)]
            ax.scatter(v[:, j], v[:, j + 1], s=4, alpha=0.4, color=c, label=k)
        ax.add_patch(plt.Rectangle((tgt[0] - 3, tgt[1] - 3), 6, 6, fill=False, lw=1.5, ec="k"))
        ax.plot(*tgt, "k+", ms=10)
        if j == 0: ax.plot([5], [20], "kx", ms=8); ax.annotate("proposal: start 5 s / 20 s", (5, 20), (8, 24), fontsize=8)
        for k, m in R["compare"].items():
            if k.startswith("(d) 5-coat"): ax.plot(m["onset" if j == 0 else "peak"][0], m["onset" if j == 0 else "peak"][1], "o", mfc="none", mec="k", ms=8)
        ax.set_xlabel(f"lime {ttl} (s)"); ax.set_ylabel(f"lavender {ttl} (s)"); ax.set_title(f"reachable {ttl} pairs", loc="left", fontsize=10)
        ax.set_xlim(0, 40); ax.set_ylim(0, 60)
    axs[0].legend(fontsize=7, frameon=False, loc="upper left", markerscale=3)
    plt.tight_layout(); plt.savefig("runs/v2/figs/e25_timing_map.png", dpi=130)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
