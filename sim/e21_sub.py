"""E21: does a more faithful response operator (sub = 16 instead of 4) give better final designs?
sub = 4 underestimates the simulated loss by 1-14%; sub = 16 matches it to < 0.001. Same cmaes_bl
benchmark (K = 6, 3500 designs), rescored with the main simulator. Usage: python e21_sub.py TARGET SEED"""
import sys, json, functools
import bilevel as BL, bench as Bn
orig = BL.response
BL.response = functools.partial(orig, sub=16)
tn, s = sys.argv[1], int(sys.argv[2])
rec = Bn.run("cmaes_bl", tn, s, 3500, 6, None, outdir="runs/v2/e21")
rec = {k: v for k, v in rec.items() if k not in ("C", "trace")}
json.dump(rec, open(f"runs/v2/e21/{tn[:3]}_s{s}.json", "w"), default=float)
print(json.dumps({k: rec[k] for k in ("target", "seed", "loss", "wall_s")}))
