"""Run the baseline layered capsule and plot release curves + dissolution snapshots."""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import jax
import aroma_sim as A

cfg = A.Config()
sim_fn, g = A.make_simulator(cfg)
sim_fn = jax.jit(sim_fn)
# core -> shell: lavender/gelatin core, cocoa-butter barrier, lime/gelatin layer, isomalt shell
p = A.layered_params(cfg, [3.0, 3.5, 5.3, 6.0], [1, 2, 1, 0], [1, -1, 0, -1], g)
t0 = time.time(); out = jax.block_until_ready(sim_fn(p)); print("first run (compile) %.1fs" % (time.time() - t0))
t0 = time.time(); out = jax.block_until_ready(sim_fn(p)); print("second run %.2fs" % (time.time() - t0))

on = np.asarray(A.onset_times(out, sharp=1e-3))
print("onset (10%% of peak):  lime %.1f s   lavender %.1f s   overlap %.2f" % (on[0], on[1], float(A.overlap(out))))
print("mass check:", np.asarray(out["M"][-1] + out["remaining"]))

fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
t = np.asarray(out["t"])
ax[0].plot(t, out["C"][:, 0], label="lime"); ax[0].plot(t, out["C"][:, 1], label="lavender")
ax[0].set(xlabel="t (s)", ylabel="mouth-air conc. (a.u.)", title="release"); ax[0].legend()
for a_, k in zip(ax[1:], (4, 12, 40)):
    a_.imshow(np.asarray(out["phi"][k]).T, origin="lower", extent=[0, g["R"].max(), g["Z"].min(), g["Z"].max()], vmin=0, vmax=1)
    a_.set(title="solid fraction, t=%.0f s" % t[k], xlabel="r (mm)")
plt.tight_layout(); plt.savefig("demo.png", dpi=110)
