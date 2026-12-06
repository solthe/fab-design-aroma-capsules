"""E1: the checkpoint's A-E comparison, unchanged except for literature parameters (bite + fat on)."""
import json, time, sys
import numpy as np
import baselines as B, common as Cm, optimize as O

out = {}
for name in Cm.TARGETS:
    spec = Cm.load_spec(name); cfg = Cm.lit_fast()
    out[name] = {}
    for key, fn in [("A", B.run_A), ("B", B.run_B), ("C", B.run_C), ("D", B.run_D)]:
        ev = B.Evaluator(spec, cfg); t0 = time.time(); p = fn(ev)
        pr = Cm.Problem(name, cfg); m = pr.metrics(p); m.pop("C")
        out[name][key] = dict(evals=ev.n, secs=time.time() - t0, **m)
    t0 = time.time(); p, n = B.run_E(spec, cfg)
    pr = Cm.Problem(name, cfg); m = pr.metrics(p); m.pop("C")
    out[name]["E"] = dict(evals=n, secs=time.time() - t0, **m)
    for k, r in out[name].items():
        print(f"{name:20s} {k} loss {r['loss']:.4f} onset_err {np.round(r['onset_err'],1)} f2 {np.round(r['f2'],0)} peak {np.round(r['peak_ratio'],2)}", flush=True)
json.dump(out, open("runs/v2/e1_checkpoint_lit.json", "w"), indent=1)
