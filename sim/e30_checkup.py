"""E30 step 5: the proposal checkup (E25) and the lab predictions on the exact solver.
Same criteria and baselines as e25_proposal_check.py; every design is a concentric coat description, so the
exact solver applies to all of them:
  (a) mixed matrix = one coat of one material with both aromas (best of 3 materials);
  (b) coated particle = lavender core + lime shell or the reverse, hand grid (core radius 2-5 mm, 3 x 3 materials);
  (c) trial and error = best of 20 random 4-layer designs (core, barrier, aroma layer, shell; layers >= 0.5 mm),
      the same random draws as baselines.layered_from_x;
  (d) the new exact recipe (runs/v2/recipes_exact/sequential_K5.json) and the old recipe re-scored exactly.
Also: +-10% one-at-a-time robustness, the timing map (2000 + 2000 random designs), and the lab predictions
(docs/LAB_PROTOCOL.md stage C: onsets and peaks at nominal rates, across 256 fresh eaters, vs gelatin speed).
Writes runs/v2/e30/checkup.json, runs/v2/e30/lab_predictions_exact.json, figs/e30_timing_map.png."""
import dataclasses, itertools, json, sys
import numpy as np, jax, jax.numpy as jnp
import common as Cm, exact_bl as EB, optimize as O, robust as RB, baselines as BA, shell_exact as SE

TN = "sequential"; M = SE.MATS; MIN_T = 0.5


def coats(radii, mats, aros, R=6.0):
    """Layers given inside-out as outer radii (baselines convention) -> coat description from the surface."""
    rows = []; outer = R
    for k in range(len(radii) - 1, -1, -1):
        inner = radii[k - 1] if k > 0 else 0.0
        a = aros[k]
        rows.append(dict(depth_mm=[R - outer, R - inner], thickness_mm=outer - inner, material=M[mats[k]],
                         lime_mass=float(a == 0 or a == 2), lavender_mass=float(a == 1 or a == 2)))
        outer = inner
    return rows


def metrics(desc, cfg, Ct, t, dt):
    C = EB.exact_curves(desc, cfg); Ct = np.asarray(Ct)
    on = lambda X: [float(np.interp(0.1 * X[:, i].max(), np.maximum.accumulate(X[:, i]), t)) for i in range(2)]
    pk = lambda X: [float(t[np.argmax(X[:, i])]) for i in range(2)]
    cum = np.cumsum(C, 0); cum = cum / cum[-1]; ov = float(np.minimum(C[:, 0] / C[:, 0].sum(), C[:, 1] / C[:, 1].sum()).sum())
    m = dict(loss=float(O.curve_loss(jnp.asarray(C), jnp.asarray(Ct), dt)), onset=on(C), onset_target=on(Ct), peak=pk(C),
             peak_target=pk(Ct), overlap=ov, f2=[float(v) for v in RB.f2_of(C, Ct, t, dt)])
    m["order"] = m["onset"][0] < m["onset"][1]
    m["onsets_within_3s"] = all(abs(a - b) <= 3 for a, b in zip(m["onset"], m["onset_target"]))
    m["peaks_within_3s"] = all(abs(a - b) <= 3 for a, b in zip(m["peak"], m["peak_target"]))
    return m


def main():
    pr = Cm.Problem(TN); cfg, Ct, t, dt = pr.cfg, pr.Ct, pr.t, pr.dt
    L = lambda d: metrics(d, cfg, Ct, t, dt)["loss"]
    D = {}
    D["(a) mixed matrix"] = min((coats([6.0], [m], [2]) for m in range(3)), key=L)
    D["(b) coated particle"] = min((coats([r, 6.0], [mc, ms], a) for r, mc, ms, a in
                                    itertools.product([2.0, 3.0, 4.0, 5.0], range(3), range(3), [[1, 0], [0, 1]])), key=L)
    for s in range(5):
        rng = np.random.default_rng(s); best = None
        for _ in range(20):
            x = rng.random(8)
            d = coats(BA.radii_from_cuts(x[:3], 6.0), [min(int(v * 3), 2) for v in x[3:7]], [1, -1, 0, -1] if x[7] < 0.5 else [0, -1, 1, -1])
            if best is None or L(d) < L(best): best = d
        D[f"(c) trial and error s{s}"] = best
    D["(d) old recipe, exact physics"] = json.load(open(f"runs/v2/recipes/{TN}_K5.json"))["design"]
    D["(d) new exact recipe"] = json.load(open(f"runs/v2/recipes_exact/{TN}_K5.json"))["design"]
    out = dict(compare={k: metrics(d, cfg, Ct, t, dt) for k, d in D.items()})
    for k, m in out["compare"].items():
        print(f"{k:32s} loss {m['loss']:.4f} onset {m['onset'][0]:.1f}/{m['onset'][1]:.1f} (tgt {m['onset_target'][0]:.1f}/{m['onset_target'][1]:.1f}) "
              f"peak {m['peak'][0]:.0f}/{m['peak'][1]:.0f} overlap {m['overlap']:.2f} f2 {m['f2'][0]:.0f}/{m['f2'][1]:.0f} "
              f"order {m['order']} on3 {m['onsets_within_3s']} pk3 {m['peaks_within_3s']}")
    rec = D["(d) new exact recipe"]; b = cfg; out["pm10"] = {}
    names = ["v_iso", "v_gel", "v_cb", "c_iso", "c_gel", "c_cb", "k_lime", "k_lav", "lam", "t_bite"]
    for nm in names:
        for f in (0.9, 1.1):
            sp, ch = list(b.speeds), list(b.chew); ka = [list(x) for x in b.kappa]; lam, tb = b.lam, b.t_bite
            i = ["iso", "gel", "cb"].index(nm[2:]) if nm[:2] in ("v_", "c_") else None
            if nm.startswith("v_"): sp[i] *= f
            elif nm.startswith("c_"): ch[i] *= f
            elif nm == "k_lime": ka[2][0] = min(1, ka[2][0] * f)
            elif nm == "k_lav": ka[2][1] = min(1, ka[2][1] * f)
            elif nm == "lam": lam *= f
            else: tb *= f
            c2 = dataclasses.replace(b, speeds=tuple(sp), chew=tuple(ch), kappa=tuple(map(tuple, ka)), lam=lam, t_bite=tb)
            p2 = Cm.Problem(TN, c2); out["pm10"][f"{nm} x{f}"] = metrics(rec, c2, p2.Ct, p2.t, p2.dt)
    pm = out["pm10"].values()
    print("+-10%: all order", all(m["order"] for m in pm), "all onsets within 3 s", all(m["onsets_within_3s"] for m in pm),
          "all peaks within 3 s", all(m["peaks_within_3s"] for m in pm), "min f2", round(min(min(m["f2"]) for m in pm), 1))
    # timing map
    rng = np.random.default_rng(0); maps = {"proposal 4-layer (>= 0.5 mm)": [], "5 coats (>= 0.3 mm)": []}
    for _ in range(2000):
        x = rng.random(8)
        d = coats(BA.radii_from_cuts(x[:3], 6.0), [min(int(v * 3), 2) for v in x[3:7]], [1, -1, 0, -1] if x[7] < 0.5 else [0, -1, 1, -1])
        m = metrics(d, cfg, Ct, t, dt); maps["proposal 4-layer (>= 0.5 mm)"].append(m["onset"] + m["peak"])
    for _ in range(2000):
        th = 0.3 + rng.random(5) * 1.2; mats = rng.integers(0, 3, 5); li, la = rng.integers(0, 5, 2); d0 = 0.0; d = []
        for k in range(5):
            tk = th[k] if k < 4 else 6.0 - d0
            d.append(dict(depth_mm=[d0, d0 + tk], thickness_mm=float(tk), material=M[mats[k]], lime_mass=float(k == li), lavender_mass=float(k == la))); d0 += tk
        m = metrics(d, cfg, Ct, t, dt); maps["5 coats (>= 0.3 mm)"].append(m["onset"] + m["peak"])
    out["map"] = maps
    tgt_on = out["compare"]["(d) new exact recipe"]["onset_target"]
    for k, v in maps.items():
        v = np.array(v); on = (np.abs(v[:, 0] - tgt_on[0]) <= 3) & (np.abs(v[:, 1] - tgt_on[1]) <= 3)
        pk = (np.abs(v[:, 2] - 5) <= 3) & (np.abs(v[:, 3] - 20) <= 3)
        out.setdefault("map_share", {})[k] = dict(onset=float(on.mean()), peak=float(pk.mean()), both=float((on & pk).mean()))
        print(k, out["map_share"][k])
    # dt convergence is not applicable (no time stepping in the front); clearance sub-steps checked:
    json.dump(out, open("runs/v2/e30/checkup.json", "w"), indent=1)
    # lab predictions
    rates = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *[SE.rates_of(c) for c in RB.sample_cfgs(256, 2027)])
    th, mats, doses = SE.from_desc(rec)
    doses = doses / doses.sum(0, keepdims=True) * np.asarray(cfg.amounts)[None]
    G = jax.vmap(lambda r: SE.responses_r(th, mats, r, cfg))(rates)
    C = np.asarray(jnp.einsum("ekta,ka->eta", G, jnp.asarray(doses)))
    on = np.array([[np.interp(0.1 * c[:, i].max(), np.maximum.accumulate(c[:, i]), t) for i in range(2)] for c in C])
    pk = np.array([[t[np.argmax(c[:, i])] for i in range(2)] for c in C])
    lab = dict(solver="shell_exact", recipe=f"runs/v2/recipes_exact/{TN}_K5.json",
               nominal=dict(onset_s=out["compare"]["(d) new exact recipe"]["onset"], peak_s=out["compare"]["(d) new exact recipe"]["peak"]),
               eaters_p10_p50_p90=dict(onset_lime=np.percentile(on[:, 0], [10, 50, 90]).tolist(), onset_lav=np.percentile(on[:, 1], [10, 50, 90]).tolist(),
                                       peak_lime=np.percentile(pk[:, 0], [10, 50, 90]).tolist(), peak_lav=np.percentile(pk[:, 1], [10, 50, 90]).tolist()),
               vs_v_gel={})
    for f in (0.75, 1.0, 1.25):
        c2 = dataclasses.replace(cfg, speeds=(cfg.speeds[0], cfg.speeds[1] * f, cfg.speeds[2])); p2 = Cm.Problem(TN, c2)
        m = metrics(rec, c2, p2.Ct, p2.t, p2.dt); lab["vs_v_gel"][str(f)] = dict(onset_s=m["onset"], peak_s=m["peak"], f2=m["f2"])
    json.dump(lab, open("runs/v2/e30/lab_predictions_exact.json", "w"), indent=1); print(json.dumps(lab))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, j, ttl, tgt in ((axs[0], 0, "onset (10% of peak)", tgt_on), (axs[1], 2, "peak time", [5, 20])):
        for (k, v), c in zip(maps.items(), ("#9a9a9a", "#f47230")):
            v = np.asarray(v); ax.scatter(v[:, j], v[:, j + 1], s=4, alpha=0.4, color=c, label=k)
        ax.add_patch(plt.Rectangle((tgt[0] - 3, tgt[1] - 3), 6, 6, fill=False, lw=1.5, ec="k"))
        m = out["compare"]["(d) new exact recipe"]; ax.plot(m["onset" if j == 0 else "peak"][0], m["onset" if j == 0 else "peak"][1], "o", mfc="none", mec="k", ms=9)
        ax.set_xlabel(f"lime {ttl} (s)"); ax.set_ylabel(f"lavender {ttl} (s)"); ax.set_xlim(0, 40); ax.set_ylim(0, 60)
        ax.set_title(f"reachable {ttl} pairs (exact solver)", loc="left", fontsize=10)
    axs[0].legend(fontsize=7, frameon=False, loc="upper left", markerscale=3)
    plt.tight_layout(); plt.savefig("runs/v2/figs/e30_timing_map.png", dpi=130)


if __name__ == "__main__":
    main()
