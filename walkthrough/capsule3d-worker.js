/* Runs Capsule3D.run off the main thread; replies with the arrival field and curves. */
importScripts("capsule3d.js");
onmessage = e => {
  const { coats, rates, opts, id } = e.data, t0 = Date.now();
  const r = self.Capsule3D.run(coats, rates, opts);
  postMessage({ id, N: r.N, dx: r.dx, arr: r.arr, mat: r.mat, coat: r.coat, crack: r.crack, C: r.C, t: r.t, ms: Date.now() - t0 }, [r.arr.buffer, r.mat.buffer, r.coat.buffer, r.crack.buffer]);
};
