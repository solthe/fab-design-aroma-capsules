"""E30 step 2: one exact cmaes_bl run per job line 'target K seed t_min nsub budget'
-> runs/v2/e30/core/{t3}_K{K}_t{t_min}_n{nsub}_s{seed}.json (skipped if it exists)."""
import json, os, sys
import exact_bl as EB
tn, K, s, tm, ns, B = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
out = f"runs/v2/e30/core/{tn[:3]}_K{K}_t{tm}_n{ns}_s{s}.json"
if not os.path.exists(out):
    r = EB.optimise(tn, K, s, budget=B, t_min=tm, nsub=ns)
    json.dump(r, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)
    print(out, round(r["loss"], 4), [round(v) for v in r["f2"]], flush=True)
