/* Exact concentric-coat aroma simulator (JavaScript port of sim/shell_exact.py; E29).
   Input: coats from the surface inwards [{t: thickness mm, m: 0 isomalt | 1 gelatin | 2 cocoa butter,
   lime: dose share, lav: dose share}], eater rates {speeds[3] mm/s, chew[3], kappa[3][2], lam 1/s, tBite s}.
   Physics: the front advances inside a coat of material j at v_j (1 + (c_j - 1) sigmoid((t - tBite)/w));
   W_j(t) is its closed-form integral, so coat crossing times are exact. A sphere eroded to depth d has lost
   R^3 - (R - d)^3 (x 4/3 pi); each coat releases its dose in proportion to its eroded volume; fat retention
   kappa; mouth air dC/dt = release / V - lam C, integrated exactly per sub-step.
   Output: {t, C: [[lime, lav] per output time], depth: front depth per output time}. */
(function (root) {
  const CFG = { R: 6.0, T: 60, nOut: 60, sub: 40, w: 0.25, V: 1.0 };
  const LIT = { speeds: [0.005, 0.080, 0.015], chew: [10.0, 1.25, 2.5],
                kappa: [[1, 1], [1, 1], [0.2, 0.67]], lam: 0.2, tBite: 3.0 };
  const sp = x => (x > 30 ? x : Math.log1p(Math.exp(x)));
  const W = (t, c, tb, w) => t + (c - 1) * w * (sp((t - tb) / w) - sp(-tb / w));
  function Winv(u, c, tb, w) {
    let lo = 0, hi = Math.max(u / Math.min(1, c), u) + 1e-9;
    for (let i = 0; i < 60; i++) { const mid = 0.5 * (lo + hi); if (W(mid, c, tb, w) > u) hi = mid; else lo = mid; }
    return 0.5 * (lo + hi);
  }
  function simulate(coats, rates, cfg) {
    cfg = Object.assign({}, CFG, cfg || {}); rates = Object.assign({}, LIT, rates || {});
    const R = cfg.R, K = coats.length, tb = rates.tBite, w = cfg.w;
    const D = [0]; for (const c of coats) D.push(Math.min(R, D[D.length - 1] + c.t)); D[K] = R;
    const v = coats.map(c => rates.speeds[c.m]), ch = coats.map(c => rates.chew[c.m]);
    const Tin = []; let T = 0;
    for (let k = 0; k < K; k++) { Tin.push(T); T = Winv(W(T, ch[k], tb, w) + (D[k + 1] - D[k]) / v[k], ch[k], tb, w); }
    const totL = coats.reduce((s, c) => s + c.lime, 0) || 1, totV = coats.reduce((s, c) => s + c.lav, 0) || 1;
    const vol = x => R ** 3 - (R - x) ** 3;
    const n = cfg.nOut * cfg.sub, dt = cfg.T / n, decay = Math.exp(-rates.lam * dt);
    const prev = new Float64Array(K); let CL = 0, CV = 0;
    const out = { t: [], C: [], depth: [] };
    for (let i = 1; i <= n; i++) {
      const t = i * dt; let rL = 0, rV = 0, dep = 0;
      for (let k = 0; k < K; k++) {
        let d = D[k];
        if (t > Tin[k]) d = Math.min(D[k + 1], Math.max(D[k], D[k] + v[k] * (W(t, ch[k], tb, w) - W(Tin[k], ch[k], tb, w))));
        if (t > Tin[k]) dep = Math.max(dep, d);
        const share = (vol(d) - vol(D[k])) / (vol(D[k + 1]) - vol(D[k]) + 1e-12);
        const rel = share - prev[k]; prev[k] = share;
        const kap = rates.kappa[coats[k].m];
        rL += rel * coats[k].lime / totL * kap[0]; rV += rel * coats[k].lav / totV * kap[1];
      }
      CL = CL * decay + rL / cfg.V; CV = CV * decay + rV / cfg.V;
      if (i % cfg.sub === 0) { out.t.push(t); out.C.push([CL, CV]); out.depth.push(dep); }
    }
    return out;
  }
  root.CapsuleSim = { simulate, LIT, CFG };
  if (typeof module !== "undefined") module.exports = root.CapsuleSim;
})(typeof window !== "undefined" ? window : globalThis);
