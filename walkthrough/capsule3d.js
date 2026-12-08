/* In-browser 3D voxel simulator for the timed aroma capsule, with bite cracks (a light port of the ideas in
   sim/aroma3d.py and sim/e31_core.py; not the same code).
   Geometry: the capsule is voxelised (dx ~0.25 mm). Each voxel has the material and aroma doses of the coat its
   centre falls in.
   Arrival time of saliva at each voxel:
     - intact erosion from the surface is EXACT: the closed-form concentric arrival time at the voxel's depth
       (same physics as capsule-sim.js / shell_exact.py);
     - cracks: planes that open at the bite and let saliva in along them (a fast channel, 50 mm/s, through the
       materials allowed to crack, up to a chosen depth). Erosion away from a crack face is computed by a
       time-dependent Dijkstra on the 26-neighbour voxel graph, where each step advances in the warped clock of
       the material it crosses: t -> W^-1(W(t) + L / v). Arrival = the earliest of the two.
   Release: each voxel's dose leaves over the time the front needs to cross it; fat retention kappa; mouth air
   dC/dt = release / V - lambda C, as in the 1D solver.
   Output: {N, dx, arr, mat, coat, C (60 x 2), t}. */
(function (root) {
  const LIT = { speeds: [0.005, 0.080, 0.015], chew: [10.0, 1.25, 2.5], kappa: [[1, 1], [1, 1], [0.2, 0.67]], lam: 0.2, tBite: 3.0 };
  const CFG = { R: 6.0, T: 60, nOut: 60, sub: 40, w: 0.25, V: 1.0, vCrack: 50.0 };
  const sp = x => (x > 30 ? x : Math.log1p(Math.exp(x)));

  function clocks(rates, cfg) {
    // Tabulated warped clock W_m(t) per material on [0, Tmax] and its inverse (monotone).
    const h = 0.005, Tmax = 400, n = Math.ceil(Tmax / h) + 1, tb = rates.tBite, w = cfg.w;
    const tabs = rates.chew.map(c => { const a = new Float64Array(n); for (let i = 0; i < n; i++) { const t = i * h; a[i] = t + (c - 1) * w * (sp((t - tb) / w) - sp(-tb / w)); } return a; });
    const W = (m, t) => { const a = tabs[m]; const x = t / h; const i = Math.min(n - 2, Math.max(0, Math.floor(x))); return a[i] + (a[i + 1] - a[i]) * (x - i); };
    const Winv = (m, u) => { const a = tabs[m]; if (u >= a[n - 1]) return Tmax; let lo = 0, hi = n - 1; while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (a[mid] > u) hi = mid; else lo = mid; } return (lo + (u - a[lo]) / (a[hi] - a[lo])) * h; };
    return { W, Winv, Tmax };
  }

  function run(coats, rates, opts) {
    rates = Object.assign({}, LIT, rates || {}); opts = Object.assign({ dx: 0.25, cracks: [], crackDepth: 1.0, crackMats: [true, true, true], graphOnly: false }, opts || {});
    const cfg = CFG, R = cfg.R, dx = opts.dx, N = Math.round(2 * R / dx), K = coats.length;
    const { W, Winv, Tmax } = clocks(rates, cfg);
    const D = [0]; for (const c of coats) D.push(Math.min(R, D[D.length - 1] + c.t)); D[K] = R;
    const v = coats.map(c => rates.speeds[c.m]);
    const Tin = []; { let T = 0; for (let k = 0; k < K; k++) { Tin.push(T); T = Winv(coats[k].m, W(coats[k].m, T) + (D[k + 1] - D[k]) / v[k]); } Tin.push(T); }
    const radial = d => { let k = 0; while (k < K - 1 && d >= D[k + 1]) k++; const m = coats[k].m; return Winv(m, W(m, Tin[k]) + (d - D[k]) / v[k]); };
    const NN = N * N * N, arr = new Float32Array(NN).fill(Infinity), mat = new Uint8Array(NN), coat = new Int8Array(NN).fill(-1), crack = new Uint8Array(NN);
    const idx = (i, j, k) => (i * N + j) * N + k, pos = i => (i + 0.5) * dx - R;
    const cr = opts.cracks.map(c => { const l = Math.hypot(...c.n); return { n: c.n.map(x => x / l), o: c.o || 0 }; });
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) for (let k = 0; k < N; k++) {
      const x = pos(i), y = pos(j), z = pos(k), r = Math.hypot(x, y, z); if (r >= R) continue;
      const d = R - r; let c = 0; while (c < K - 1 && d >= D[c + 1]) c++;
      const q = idx(i, j, k); coat[q] = c; mat[q] = coats[c].m;
      if (!opts.graphOnly) arr[q] = radial(d);
      else if (r > R - dx * 0.9) arr[q] = radial(d);
      if (cr.length && d <= opts.crackDepth * R && opts.crackMats[coats[c].m]) for (const p of cr) if (Math.abs(p.n[0] * x + p.n[1] * y + p.n[2] * z - p.o) < dx * 0.55) { crack[q] = 1; break; }
    }
    // A crack opens at the bite where it reaches the surface: crack voxels connected to the outside.
    if (cr.length) {
      const tb = rates.tBite, vc = cfg.vCrack;
      const adv = (t, L, q) => { const m = mat[q]; const tn = Winv(m, W(m, t) + L / rates.speeds[m]); if (!crack[q]) return tn; return Math.min(tn, Math.max(t, tb) + L / vc); };
      // binary heap over (time, voxel)
      const hk = new Float64Array(NN * 2), hv = new Int32Array(NN * 2); let hn = 0;
      const push = (t, q) => { let i = hn++; while (i > 0) { const p = (i - 1) >> 1; if (hk[p] <= t) break; hk[i] = hk[p]; hv[i] = hv[p]; i = p; } hk[i] = t; hv[i] = q; };
      const pop = () => { const t = hk[0], q = hv[0]; const lt = hk[--hn], lq = hv[hn]; let i = 0; for (;;) { let c = 2 * i + 1; if (c >= hn) break; if (c + 1 < hn && hk[c + 1] < hk[c]) c++; if (hk[c] >= lt) break; hk[i] = hk[c]; hv[i] = hv[c]; i = c; } hk[i] = lt; hv[i] = lq; return [t, q]; };
      for (let q = 0; q < NN; q++) if (coat[q] >= 0 && arr[q] < Infinity) push(arr[q], q);
      // neighbour stencil: all offsets up to |2| per axis with no common divisor (98 directions; 26-neighbour
      // Dijkstra over-estimates oblique paths by up to ~13%, this stencil by a few %)
      const gcd = (x, y) => (y ? gcd(y, x % y) : Math.abs(x)), S2 = opts.stencil || 2, nb = [];
      for (let a = -S2; a <= S2; a++) for (let b = -S2; b <= S2; b++) for (let c = -S2; c <= S2; c++) if ((a || b || c) && gcd(gcd(a, b), c) === 1) nb.push([a, b, c, Math.hypot(a, b, c) * dx]);
      const done = new Uint8Array(NN), tStop = cfg.T + 5;
      while (hn) {
        const [t, q] = pop(); if (done[q] || t > arr[q]) continue; done[q] = 1; if (t > tStop) break;
        const i = (q / (N * N)) | 0, j = ((q / N) | 0) % N, k = q % N;
        for (const [a, b, c, L] of nb) {
          const ii = i + a, jj = j + b, kk = k + c; if (ii < 0 || jj < 0 || kk < 0 || ii >= N || jj >= N || kk >= N) continue;
          const p = idx(ii, jj, kk); if (coat[p] < 0 || done[p]) continue;
          let tn;
          if (L > 1.8 * dx) { const mq = idx(Math.round(i + a / 2), Math.round(j + b / 2), Math.round(k + c / 2)); const m = coat[mq] >= 0 ? mq : p; tn = adv(adv(adv(t, L / 4, q), L / 2, m), L / 4, p); }
          else tn = adv(adv(t, L / 2, q), L / 2, p);
          if (tn < arr[p]) { arr[p] = tn; push(tn, p); }
        }
      }
    } else if (opts.graphOnly) {
      // validation path: pure graph propagation from the surface shell (no radial shortcut)
      return run(coats, rates, Object.assign({}, opts, { cracks: [{ n: [1, 0, 0], o: 1e9 }] }));
    }
    // release
    const cnt = new Float64Array(K); for (let q = 0; q < NN; q++) if (coat[q] >= 0) cnt[coat[q]]++;
    const totL = coats.reduce((s, c) => s + c.lime, 0) || 1, totV = coats.reduce((s, c) => s + c.lav, 0) || 1;
    const n = cfg.nOut * cfg.sub, dt = cfg.T / n, relL = new Float64Array(n + 2), relV = new Float64Array(n + 2);
    for (let q = 0; q < NN; q++) {
      const c = coat[q]; if (c < 0 || !(arr[q] < cfg.T + 2)) continue;
      const m = mat[q], kap = rates.kappa[m], dl = coats[c].lime / totL / cnt[c] * kap[0], dv = coats[c].lav / totV / cnt[c] * kap[1];
      if (!dl && !dv) continue;
      const t0 = arr[q], vEff = rates.speeds[m] * (W(m, t0 + 0.01) - W(m, t0)) / 0.01, tau = Math.max(dt, crack[q] && t0 >= rates.tBite ? dt : dx / vEff);
      const a = Math.max(0, (t0 - tau / 2) / dt), b = Math.max(a + 1e-9, (t0 + tau / 2) / dt);
      for (let s = Math.floor(a); s < Math.min(n, Math.ceil(b)); s++) { const f = (Math.min(b, s + 1) - Math.max(a, s)) / (b - a); relL[s] += dl * f; relV[s] += dv * f; }
    }
    const decay = Math.exp(-rates.lam * dt); let CL = 0, CV = 0; const out = { N, dx, arr, mat, coat, crack, C: [], t: [] };
    for (let i = 0; i < n; i++) { CL = CL * decay + relL[i] / cfg.V; CV = CV * decay + relV[i] / cfg.V; if ((i + 1) % cfg.sub === 0) { out.C.push([CL, CV]); out.t.push((i + 1) * dt); } }
    return out;
  }
  root.Capsule3D = { run, LIT };
  if (typeof module !== "undefined") module.exports = root.Capsule3D;
})(typeof window !== "undefined" ? window : globalThis);
