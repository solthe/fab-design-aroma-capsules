"""N1 extra: which gelatin speed multiplier makes lime f2 >= 50 POSSIBLE for burst (any concentric capsule,
h 0.3)? Compare with E32c (aerated gelatin x1.5/x2/x3: best designs reached lime f2 48/48.5/51).
Output runs/v2/novelty/n1_burst_speed.json"""
import sys, os, json, dataclasses
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bound as Bd
B = Bd.BASE; out = {}
for s in [1.0, 1.25, 1.5, 2.0, 3.0]:
    sp = list(B.speeds); sp[1] *= s
    cfg = dataclasses.replace(B, speeds=tuple(sp))
    f = Bd.bound("burst_then_sustain", cfg, 0.3, "f2", iters=12000)
    out[s] = dict(lime_f2_max=float(f["f2_max"][0]), gap=float(f["ub"][0] - f["lb"][0])); print(s, out[s], flush=True)
json.dump(out, open("runs/v2/novelty/n1_burst_speed.json", "w"), indent=1)
