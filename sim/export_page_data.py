"""Collect every v2 result the web page shows into ../page/data.js (window.DATA = {...}).

Run after the experiments: python export_page_data.py && python build_page.py
"""
import json, glob, ast, collections
import numpy as np

T = ["sequential", "lavender_first", "burst_then_sustain", "alternating"]
r3 = lambda x: None if x is None else round(float(x), 4)
D = {}

# release curves + design rasters (seed 0, 3500 FSE)
cur = json.load(open("runs/v2/curves.json"))
D["curves"] = {}
for tn in T:
    c = cur[tn]
    rec = dict(t=c["t"], target=[[round(a, 4) for a in row] for row in c["target"]], m={})
    for meth, m in c["methods"].items():
        z = np.load(f"runs/v2/bench/{meth}_K6_{tn}_s0.npz")
        if meth.endswith("_bl"):
            pm, pa = np.exp(8 * z["mat_logits"]), np.exp(8 * z["aroma_logits"])
        else:
            pm, pa = z["mat_logits"] / 10.0, z["aroma_logits"] / 10.0
        mat = pm.argmax(0)                                   # (nr, nz): 0 isomalt, 1 gelatin, 2 cocoa butter
        q = lambda a: "".join(str(int(round(min(1, max(0, v)) * 9))) for v in a.T.ravel())
        rec["m"][meth] = dict(C=[[round(a, 4) for a in row] for row in m["C"]], loss=r3(m["loss"]),
                              f2=[r3(x) for x in m["f2"]], onset_err=[r3(x) for x in m["onset_err"]],
                              peak=[r3(x) for x in m["peak_ratio"]],
                              nr=int(mat.shape[0]), nz=int(mat.shape[1]),
                              mat="".join(str(int(v)) for v in mat.T.ravel()), lime=q(pa[1]), lav=q(pa[2]),   # aroma channels: [none, lime, lavender]
                              design=m.get("design"))
    D["curves"][tn] = rec

# E3 matched budget: rescored final losses per seed, plus best-so-far at 500 designs
rs = json.load(open("runs/v2/bench_rescored.json"))
bench = collections.defaultdict(list)
for k, v in rs.items():
    meth, K, tn, s, B = k.split("|")
    bench[f"{meth}|{K}|{B}"].append([tn, int(s), r3(v["loss"]), [r3(x) for x in v["f2"]]])
D["bench"] = bench
at500 = collections.defaultdict(list)
for f in glob.glob("runs/v2/bench_*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if isinstance(r.get("trace"), list) and r["trace"]:
            tr = np.minimum.accumulate(np.asarray(r["trace"], float))
            at500[f"{r['method']}|{r['K']}"].append([r["target"], r["seed"], r3(tr[min(499, len(tr) - 1)]),
                                                      r3(r["wall_s"] / r["budget"])])
D["at500"] = at500

# E4 resolution, E6 coats, E5 robust, E8 independent, E2 ladder
D["e4"] = [[r["t_min"], r["target"], r["seed"], r3(r["loss"]), r3(min(r["f2"]))]
           for f in glob.glob("runs/v2/e4_resolution_*.json") for r in json.load(open(f))]
D["e6"] = [[r["K"], r["target"], r["seed"], r3(r["loss"])] for r in json.load(open("runs/v2/e6_pareto.json"))]
D["e5"] = [dict(target=r["target"], seed=r["seed"], kind=r["kind"], nominal=r3(r["nominal_loss"]),
                p50=r3(r["test_p50"]), p90=r3(r["test_p90"]), f2pass=r3(r["f2_pass"]))
           for r in json.load(open("runs/v2/e5_robust.json"))]
D["e8"] = [dict(method=r["method"], target=r["target"], seed=r["seed"], main=r3(r["main"]),
                eik=r3(r["eikonal"]), ca=r3(r["ca_diffusion"])) for r in json.load(open("runs/v2/e8_independent.json"))]
D["e2"] = [dict(rep=r["rep"], init=r["init"], target=r["target"], seed=r["seed"], loss=r3(r["loss"]))
           for f in glob.glob("runs/v2/e2_ladder_*.json") for r in json.load(open(f))]
D["e1"] = {tn: {k: r3(v["loss"]) for k, v in d.items() if isinstance(v, dict) and "loss" in v}
           for tn, d in json.load(open("runs/v2/e1_checkpoint_lit.json")).items() if isinstance(d, dict)}

# LLM rounds
D["llm"] = {k: {tn: [r3(x["loss"]) for x in v] for tn, v in json.load(open(f)).items()}
            for k, f in (("r1", "runs/v2/llm_zero_shot.json"), ("r2", "runs/v2/llm_round2.json"))}

# E7 recipes
D["recipes"] = {tn: json.load(open(f"runs/v2/recipes/{tn}_K5.json")) for tn in T}

# E2b safe refinement, E9 objectives, E10 sensitivity, E11 virtual lab, E12 perception, E13 size chart
D["e2b"] = [dict(rep=r["rep"], target=r["target"], seed=r["seed"], loss=r3(r["loss"]), start=r3(r["start_built"]))
            for f in glob.glob("runs/v2/e2b_*.json") for r in json.load(open(f))]
D["e9"] = [dict(kind=r["kind"], target=r["target"], seed=r["seed"], nominal=r3(r["nominal_loss"]), p50=r3(r["test_p50"]),
                p90=r3(r["test_p90"]), f2pass=r3(r["f2_pass"])) for f in glob.glob("runs/v2/e9t03_*.json") for r in json.load(open(f))]
_s = json.load(open("runs/v2/e10_sensitivity.json"))
_c = json.load(open("runs/v2/e10_ci.json"))                      # bias-corrected (e10_ci.py)
D["e10"] = {tn: {k: [r3(max(v["S_bc"], 0.0)), r3(v["ci"][0]), r3(v["ci"][1]), int(v["distinguishable"])]
                 for k, v in _c[tn].items()} for tn in T}
_f = json.load(open("runs/v2/e20_fresh_summary.json"))
D["e20"] = {tn: {n: dict(p50=r3(o["p50"]), p90=r3(o["p90"]), pa=r3(o["pass_all"]), pf=r3(o["pass_fda"]),
                         lo=[r3(x) for x in o["ci_lo"]], hi=[r3(x) for x in o["ci_hi"]])
                 for n, o in _f[tn]["products"].items()} for tn in T}
D["e15"] = {t[:3]: json.load(open(f"runs/v2/e15_design_space_{t[:3]}.json")) for t in T
            if __import__("os").path.exists(f"runs/v2/e15_design_space_{t[:3]}.json")}
for _v in D["e15"].values():
    for _m in _v["maps"].values():
        _m["loss"] = [[r3(x) for x in row] for row in _m["loss"]]
D["e11"] = [dict(target=r["target"], truth=r["truth"], policy=r["policy"], k=r["k"], loss=r3(r["loss_at_truth"]),
                 passed=r["passed"], measured=r["measured"]) for f in glob.glob("runs/v2/e11_*_*.json")
            if not f.endswith("_holm.json") for r in json.load(open(f))]
D["e12"] = [dict(target=r["target"], seed=r["seed"], design=r["design"], conc=r3(r["conc_loss"]), perc=r3(r["perc_loss"]))
            for f in glob.glob("runs/v2/e12_perception_*.json") for r in json.load(open(f))["rows"]]
D["e13"] = [dict(target=r["target"], B=r["B"], Blam=r.get("Blam", 1), seed=r["seed"], p50=r3(r["test_p50"]), p90=r3(r["test_p90"]), f2pass=r3(r["f2_pass"]))
            for r in (json.load(open(f)) for f in glob.glob("runs/v2/e13_*.json")) if not r.get("anchor")]   # E15b anchored charts excluded

s = json.dumps(D, separators=(",", ":"), default=str)
open("../page/data.js", "w").write("window.DATA=" + s + ";\n")
print(len(s) // 1024, "KB")
