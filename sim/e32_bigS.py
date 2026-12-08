"""E32d: robust single-capsule design with MANY training eaters (now cheap on the exact solver).

E5/E9/E20 used S = 8 (mean loss) or 16 (pass share) training eaters and found that the pass-share objective
overfits and robust designs do not raise the pass share. Is that a sample-size artefact? Same pipeline as E30's
E9 rerun (e30_lib.design_shells: K 6, t_min 0.3, CMA-ES budget 1500, exact responses, doses shared across
eaters by the exact convex program), only S changes: nested training sets RB.sample_cfgs(512, 6000 + seed)[:S].
Kinds: lossrobust (mean loss) and f2pass (outer CMA-ES ranks by the training pass share, inner hinge program).
Test: the 256 fresh eaters of E20/E30 (seed 2027; paired with E30's products) and 2048 further fresh eaters
(seed 7777).
usage: python e32_bigS.py TARGET KIND S SEED -> runs/v2/e32/bigS/{t3}_{kind}_S{S}_s{seed}.json"""
import json, sys, time, os
import numpy as np
import robust as RB, e30_lib as EL
import e32_lib as L

tn, kind, S, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
budget = int(sys.argv[5]) if len(sys.argv) > 5 else 1500
os.makedirs("runs/v2/e32/bigS", exist_ok=True)
OUTF = f"runs/v2/e32/bigS/{L.SHORT[tn]}_{kind}_S{S}_s{seed}.json"
if os.path.exists(OUTF) or os.path.exists(OUTF + ".running"):      # a second queue runs the list backwards
    sys.exit(0)
open(OUTF + ".running", "w").write(str(os.getpid()))
t0 = time.time()
train = RB.sample_cfgs(512, 6000 + seed)[:S]
desc, obj = EL.design_shells(tn, kind, K=6, S=S, budget=budget, seed=seed, t_min=0.3, cfgs=train)
wall = time.time() - t0


def sc(cfgs):
    Ls, Fs = [], []
    for i in range(0, len(cfgs), 256):
        l, f, _, _ = EL.score(desc, tn, cfgs[i:i + 256]); Ls.append(l); Fs.append(f)
    Lr, F = np.concatenate(Ls), np.concatenate(Fs); P = (F >= 50).all(-1)
    return dict(mean=float(Lr.mean()), p50=float(np.median(Lr)), p90=float(np.percentile(Lr, 90)), pass_=float(P.mean()),
                losses=Lr.tolist(), passed=P.astype(int).tolist())


out = dict(target=tn, kind=kind, S=S, seed=seed, budget=budget, obj=obj, wall_s=wall, design=desc,
           train=sc(train), test256=sc(RB.sample_cfgs(256, 2027)), test2048=sc(RB.sample_cfgs(2048, 7777)),
           nominal=sc([L.BASE]))
json.dump(out, open(OUTF, "w")); os.remove(OUTF + ".running")
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk not in ("losses", "passed")})
                  for k, v in out.items() if k != "design"}), flush=True)
