"""Re-score every saved design in runs/v2/bench/ with the unfiltered simulator (the built part)."""
import glob, json, re, numpy as np, jax.numpy as jnp
import common as Cm, bench as Bn, designspaces as DS
out = {}
probs = {}
for f in sorted(glob.glob("runs/v2/bench/*.npz")):
    m = re.match(r".*/(.+)_K(\d+)_(.+)_s(\d+)(_B\d+)?\.npz", f)
    meth, K, tn, s = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
    pr = probs.setdefault(tn, Cm.Problem(tn))
    p = {k: jnp.asarray(v) for k, v in np.load(f).items()}
    graded = meth.endswith("_bl")
    met = Bn.metrics_from_out(pr, pr.sim_j(p if graded else DS.hard(p))); met.pop("C")
    out[f"{meth}|{K}|{tn}|{s}|{m.group(5) or '_B3500'}"] = met
json.dump(out, open("runs/v2/bench_rescored.json", "w"), indent=1)
print(len(out), "designs rescored")
