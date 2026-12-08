/* Smooth rendering for the 3D lab (three.js r128).
   The simulator (capsule3d.js) gives the time saliva reaches each voxel centre. The capsule left at time t is the
   region where that arrival time is later than t, so its surface is the level set {arrival = t}. We extract that
   level set with surface nets (one vertex per grid cell that the surface crosses, placed at the mean of the edge
   crossings, quads across every crossed grid edge) and light it with normals from the field gradient.
   Outside the sphere the field continues as a negative time (as if the front had passed there before t = 0), so
   the outer surface is a smooth sphere and not a stack of voxels.
   The cut face is a separate quad at x = 0 textured from the same field, with coat boundaries drawn at their exact
   radii. */
(function (root) {
  const PAD = 2;

  /* Padded field F (M^3 nodes, node centre = voxel centre) of arrival times in s; large where never reached. */
  function field(res, coats, speeds) {
    const { N, dx, arr, coat } = res, R = 6, M = N + 2 * PAD, F = new Float32Array(M * M * M);
    const vs = speeds[coats[0].m];
    for (let I = 0; I < M; I++) for (let J = 0; J < M; J++) for (let K = 0; K < M; K++) {
      const i = I - PAD, j = J - PAD, k = K - PAD, o = (I * M + J) * M + K;
      const x = (i + 0.5) * dx - R, y = (j + 0.5) * dx - R, z = (k + 0.5) * dx - R, r = Math.hypot(x, y, z);
      let v;
      if (i >= 0 && j >= 0 && k >= 0 && i < N && j < N && k < N && coat[(i * N + j) * N + k] >= 0) {
        const a = arr[(i * N + j) * N + k]; v = a < 1e6 ? a : 1e3;
      } else v = -(r - 6) / vs;
      F[o] = v;
    }
    // display smoothing: one [1 2 1]/4 pass per axis (about 0.7 voxel), which removes the voxel-scale ripple of the
    // shortest-path front near cracks; a linear field keeps its level sets, so intact fronts do not move
    const G = new Float32Array(F.length), st = [M * M, M, 1];
    for (const sx of st) {
      for (let q = 0; q < F.length; q++) { const a = q - sx >= 0 ? F[q - sx] : F[q], b = q + sx < F.length ? F[q + sx] : F[q]; G[q] = 0.25 * a + 0.5 * F[q] + 0.25 * b; }
      F.set(G);
    }
    return { F, M, dx, R };
  }

  /* Surface nets for the level set F = t. Returns positions, normals and the triangle list (Uint32). */
  let buf = null;
  function mesh(fd, t) {
    const { F, M, dx, R } = fd, C = M - 1, MM = M * M, CC = C * C, org = -R - (PAD - 0.5) * dx;
    if (!buf || buf.M !== M) buf = { M, S: new Uint8Array(M * MM), vid: new Int32Array(C * CC), pos: new Float32Array(3 << 18), nrm: new Float32Array(3 << 18), idx: new Uint32Array(6 << 18) };
    const S = buf.S, vid = buf.vid; let pos = buf.pos, nrm = buf.nrm, idx = buf.idx;
    for (let q = 0; q < S.length; q++) S[q] = F[q] > t ? 1 : 0;
    vid.fill(-1);
    const off = [0, 1, M, M + 1, MM, MM + 1, MM + M, MM + M + 1];
    const cx = [0, 0, 0, 0, 1, 1, 1, 1], cy = [0, 0, 1, 1, 0, 0, 1, 1], cz = [0, 1, 0, 1, 0, 1, 0, 1];
    const EA = [0, 2, 4, 6, 0, 1, 4, 5, 0, 1, 2, 3], EB = [1, 3, 5, 7, 2, 3, 6, 7, 4, 5, 6, 7];
    const v = new Float64Array(8); let nv = 0, ni = 0;
    for (let I = 0; I < C; I++) for (let J = 0; J < C; J++) {
      const rowq = (I * M + J) * M, rowc = (I * C + J) * C;
      for (let K = 0; K < C; K++) {
        const q0 = rowq + K;
        const p8 = S[q0] + S[q0 + 1] + S[q0 + M] + S[q0 + M + 1] + S[q0 + MM] + S[q0 + MM + 1] + S[q0 + MM + M] + S[q0 + MM + M + 1];
        if (p8 === 0 || p8 === 8) continue;
        for (let c = 0; c < 8; c++) v[c] = F[q0 + off[c]] - t;
        let sx = 0, sy = 0, sz = 0, n = 0;
        for (let e = 0; e < 12; e++) {
          const a = EA[e], b = EB[e], va = v[a], vb = v[b];
          if ((va > 0) === (vb > 0)) continue;
          const f = va / (va - vb);
          sx += cx[a] + f * (cx[b] - cx[a]); sy += cy[a] + f * (cy[b] - cy[a]); sz += cz[a] + f * (cz[b] - cz[a]); n++;
        }
        const gx = (v[4] + v[5] + v[6] + v[7]) - (v[0] + v[1] + v[2] + v[3]);
        const gy = (v[2] + v[3] + v[6] + v[7]) - (v[0] + v[1] + v[4] + v[5]);
        const gz = (v[1] + v[3] + v[5] + v[7]) - (v[0] + v[2] + v[4] + v[6]);
        const gl = Math.sqrt(gx * gx + gy * gy + gz * gz) || 1;
        if (3 * nv + 3 > pos.length) { const g = l => { const z = new Float32Array(l.length * 2); z.set(l); return z; }; pos = buf.pos = g(pos); nrm = buf.nrm = g(nrm); }
        vid[rowc + K] = nv;
        pos[3 * nv] = org + (I + sx / n) * dx; pos[3 * nv + 1] = org + (J + sy / n) * dx; pos[3 * nv + 2] = org + (K + sz / n) * dx;
        nrm[3 * nv] = -gx / gl; nrm[3 * nv + 1] = -gy / gl; nrm[3 * nv + 2] = -gz / gl; nv++;
      }
    }
    const tri = (p, q, r) => {
      const ux = pos[3 * q] - pos[3 * p], uy = pos[3 * q + 1] - pos[3 * p + 1], uz = pos[3 * q + 2] - pos[3 * p + 2];
      const wx = pos[3 * r] - pos[3 * p], wy = pos[3 * r + 1] - pos[3 * p + 1], wz = pos[3 * r + 2] - pos[3 * p + 2];
      const d0 = (uy * wz - uz * wy) * nrm[3 * p] + (uz * wx - ux * wz) * nrm[3 * p + 1] + (ux * wy - uy * wx) * nrm[3 * p + 2];
      if (ni + 3 > idx.length) { const z = new Uint32Array(idx.length * 2); z.set(idx); idx = buf.idx = z; }
      idx[ni++] = p; if (d0 >= 0) { idx[ni++] = q; idx[ni++] = r; } else { idx[ni++] = r; idx[ni++] = q; }
    };
    const quad = (a, b, c, d) => { if (a < 0 || b < 0 || c < 0 || d < 0) return; tri(a, b, c); tri(a, c, d); };
    const cell = (I, J, K) => (I < 0 || J < 0 || K < 0 || I >= C || J >= C || K >= C) ? -1 : vid[(I * C + J) * C + K];
    for (let I = 0; I < M; I++) for (let J = 0; J < M; J++) {
      const rowq = (I * M + J) * M;
      for (let K = 0; K < M; K++) {
        const q = rowq + K, s0 = S[q];
        if (I + 1 < M && s0 !== S[q + MM]) quad(cell(I, J - 1, K - 1), cell(I, J, K - 1), cell(I, J, K), cell(I, J - 1, K));
        if (J + 1 < M && s0 !== S[q + M]) quad(cell(I - 1, J, K - 1), cell(I, J, K - 1), cell(I, J, K), cell(I - 1, J, K));
        if (K + 1 < M && s0 !== S[q + 1]) quad(cell(I - 1, J - 1, K), cell(I, J - 1, K), cell(I, J, K), cell(I - 1, J, K));
      }
    }
    return { pos: pos.slice(0, 3 * nv), nrm: nrm.slice(0, 3 * nv), idx: idx.slice(0, ni) };
  }

  /* Field value at (x, y, z) mm by trilinear interpolation. */
  function sample(fd, x, y, z) {
    const { F, M, dx, R } = fd, g = u => (u + R) / dx - 0.5 + PAD;
    let X = g(x), Y = g(y), Z = g(z);
    X = Math.min(M - 1.001, Math.max(0, X)); Y = Math.min(M - 1.001, Math.max(0, Y)); Z = Math.min(M - 1.001, Math.max(0, Z));
    const I = X | 0, J = Y | 0, K = Z | 0, a = X - I, b = Y - J, c = Z - K, f = (i, j, k) => F[((I + i) * M + (J + j)) * M + (K + k)];
    return (1 - a) * ((1 - b) * ((1 - c) * f(0, 0, 0) + c * f(0, 0, 1)) + b * ((1 - c) * f(0, 1, 0) + c * f(0, 1, 1)))
      + a * ((1 - b) * ((1 - c) * f(1, 0, 0) + c * f(1, 0, 1)) + b * ((1 - c) * f(1, 1, 0) + c * f(1, 1, 1)));
  }

  /* Paint the cut face (the plane through the centre spanned by unit vectors u, w) into an RGBA image of S x S
     pixels: exact coat rings, cracks as a tint, eroded parts transparent. Pixel (qx, py) is the point a u + b w with
     a = -R..R left to right and b = R..-R top to bottom. */
  function cutImage(img, fd, res, t, coatRGB, crackRGB, D, u, w) {
    const S = img.width, R = fd.R, px = img.data, { N, dx, crack } = res, bounds = D.slice(1, -1);
    for (let py = 0; py < S; py++) for (let qx = 0; qx < S; qx++) {
      const a = (qx + 0.5) / S * 2 * R - R, b = R - (py + 0.5) / S * 2 * R, r = Math.hypot(a, b), o = 4 * (py * S + qx);
      const x = a * u[0] + b * w[0], y = a * u[1] + b * w[1], z = a * u[2] + b * w[2];
      if (r >= R || sample(fd, x, y, z) <= t) { px[o + 3] = 0; continue; }
      const d = R - r; let c = 0; while (c < D.length - 2 && d >= D[c + 1]) c++;
      let col = coatRGB[c];
      const i = Math.min(N - 1, Math.max(0, Math.floor((x + R) / dx))), j = Math.min(N - 1, Math.max(0, Math.floor((y + R) / dx))), k = Math.min(N - 1, Math.max(0, Math.floor((z + R) / dx)));
      const cr = crack[(i * N + j) * N + k];
      let edge = 1; for (const bd of bounds) if (Math.abs(d - bd) < 0.025) { edge = 0.72; break; }   // thin line at coat boundaries
      for (let ch = 0; ch < 3; ch++) px[o + ch] = (cr ? 0.5 * (col[ch] + crackRGB[ch]) : col[ch]) * edge;
      px[o + 3] = 255;
    }
  }

  root.Capsule3DRender = { field, mesh, sample, cutImage, PAD };
})(typeof window !== "undefined" ? window : globalThis);

/* Refine a coarse capsule mesh for display (used by the print-kit viewer). Triangles whose three corners lie on
   one sphere about the origin and that face outward or inward are subdivided and projected back onto that
   sphere, with exact radial normals, so the spheres look round; other triangles (cut faces, pins, pores) are
   split along with their neighbours (edge midpoints between two points on one sphere go onto that sphere, so
   no cracks open) and get normals averaged over neighbours within a 35 degree crease. Input: flat array of
   triangle corners (x, y, z, ...). Output: {pos, nrm} as flat Float32Arrays of non-indexed triangles. */
(function (root) {
  function refine(P, levels) {
    const T = [], len = v => Math.hypot(v[0], v[1], v[2]);
    for (let i = 0; i < P.length; i += 9) {
      const a = [P[i], P[i + 1], P[i + 2]], b = [P[i + 3], P[i + 4], P[i + 5]], c = [P[i + 6], P[i + 7], P[i + 8]];
      const ra = len(a), rb = len(b), rc = len(c), rm = Math.max(ra, rb, rc);
      const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
      const n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]], nl = len(n) || 1;
      const g = [(a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3, (a[2] + b[2] + c[2]) / 3], gl = len(g) || 1;
      const cosA = (n[0] * g[0] + n[1] * g[1] + n[2] * g[2]) / (nl * gl);
      const sph = rm > 1e-6 && Math.abs(ra - rb) < 1e-3 * rm && Math.abs(ra - rc) < 1e-3 * rm && Math.abs(cosA) > 0.95;
      T.push({v: [a, b, c], s: sph ? Math.sign(cosA) : 0, r: ra});
    }
    const mid = (a, b) => {
      const m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2], ra = len(a), rb = len(b), d = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
      if (ra > 1e-6 && Math.abs(ra - rb) < 1e-3 * ra && d < 0.6 * ra) { const k = ra / (len(m) || 1); m[0] *= k; m[1] *= k; m[2] *= k; }
      return m;
    };
    let cur = T;
    for (let l = 0; l < levels; l++) {
      const nx = [];
      for (const t of cur) {
        const [a, b, c] = t.v, ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
        for (const v of [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]) nx.push({v, s: t.s, r: t.r});
      }
      cur = nx;
    }
    const nt = cur.length, pos = new Float32Array(9 * nt), nrm = new Float32Array(9 * nt), fn = new Float32Array(3 * nt);
    for (let f = 0; f < nt; f++) {
      const [a, b, c] = cur[f].v;
      pos.set(a, 9 * f); pos.set(b, 9 * f + 3); pos.set(c, 9 * f + 6);
      const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
      const n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
      fn[3 * f] = n[0]; fn[3 * f + 1] = n[1]; fn[3 * f + 2] = n[2];   // area-weighted
    }
    // crease-limited smoothing for the non-spherical triangles
    const key = (x, y, z) => Math.round(x * 1e4) + "," + Math.round(y * 1e4) + "," + Math.round(z * 1e4), at = new Map();
    for (let f = 0; f < nt; f++) if (!cur[f].s) for (let k = 0; k < 3; k++) {
      const q = 9 * f + 3 * k, kk = key(pos[q], pos[q + 1], pos[q + 2]); let L = at.get(kk); if (!L) at.set(kk, L = []); L.push(f);
    }
    const cosC = Math.cos(35 * Math.PI / 180);
    for (let f = 0; f < nt; f++) for (let k = 0; k < 3; k++) {
      const q = 9 * f + 3 * k;
      if (cur[f].s) { const l = Math.hypot(pos[q], pos[q + 1], pos[q + 2]) * cur[f].s; nrm[q] = pos[q] / l; nrm[q + 1] = pos[q + 1] / l; nrm[q + 2] = pos[q + 2] / l; continue; }
      const fl = Math.hypot(fn[3 * f], fn[3 * f + 1], fn[3 * f + 2]) || 1; let sx = 0, sy = 0, sz = 0;
      for (const h of at.get(key(pos[q], pos[q + 1], pos[q + 2]))) {
        const hl = Math.hypot(fn[3 * h], fn[3 * h + 1], fn[3 * h + 2]) || 1;
        if ((fn[3 * f] * fn[3 * h] + fn[3 * f + 1] * fn[3 * h + 1] + fn[3 * f + 2] * fn[3 * h + 2]) / (fl * hl) >= cosC) { sx += fn[3 * h]; sy += fn[3 * h + 1]; sz += fn[3 * h + 2]; }
      }
      const l = Math.hypot(sx, sy, sz) || 1; nrm[q] = sx / l; nrm[q + 1] = sy / l; nrm[q + 2] = sz / l;
    }
    return {pos, nrm};
  }
  root.Capsule3DRender.refine = refine;
})(typeof window !== "undefined" ? window : globalThis);
