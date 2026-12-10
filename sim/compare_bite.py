"""Re-optimized with a bite vs. optimized without one, then crossed.

For each bite setting b in {1 (off), 2, 3}: designs come from baselines.py run with BITE=b.
Table 1: loss of E (and best baseline) when optimized AND scored under the same physics.
Table 2: E designs scored under the other physics (what a wrong bite assumption costs).
Table 3: composition of the E designs (share of isomalt / gelatin / cocoa butter, outer aroma).
Run after:  BITE=3 python baselines.py ; BITE=2 python baselines.py
"""
import dataclasses
import json

import jax.numpy as jnp
import numpy as np

import aroma_sim as A
import optimize as O
from baselines import Evaluator, TARGETS

SETTINGS = {1.0: "", 2.0: "_bite2", 3.0: "_bite3"}
BASE = O.fast_config(filter_radius=0.45)


def cfg_for(b):
    return dataclasses.replace(BASE, chew_boost=b)


def load(path):
    d = np.load(path)
    return {k: jnp.asarray(d[k]) for k in d.files}


def outer_aroma(p, grid):
    aro = np.argmax(np.asarray(p["aroma_logits"]), 0)
    rho = np.asarray(grid["rho"]); mask = np.asarray(grid["phi0"]) > 0.5
    shell = mask & (rho > 0.8 * 6.0)
    core = mask & (rho < 0.4 * 6.0)
    name = lambda m: ["none", "lime", "lavender"][np.bincount(aro[m], minlength=3).argmax()]
    return name(shell), name(core)


if __name__ == "__main__":
    out = {}
    grid = A.build_grid(BASE)
    for tg in TARGETS:
        spec = json.load(open(f"targets/{tg}.json"))
        out[tg] = {}
        for b_train, suf in SETTINGS.items():
            R = json.load(open(f"runs/baselines{suf}.json"))[tg]
            E = load(f"runs/baseline_E_{tg}{suf}.npz")
            best_base = min(R[k]["loss"] for k in R if k[0] in "ABCD" and isinstance(R[k], dict))
            m = np.argmax(np.asarray(E["mat_logits"]), 0); mask = np.asarray(grid["phi0"]) > 0.5
            share = [float((m[mask] == i).mean()) for i in range(3)]
            row = dict(own_loss=R["E topology opt"]["loss"], best_baseline=best_base, share=share,
                       outer_core=outer_aroma(E, grid), under={})
            for b_eval in SETTINGS:
                row["under"][str(b_eval)] = Evaluator(spec, cfg_for(b_eval)).loss(E)
            out[tg][str(b_train)] = row
        print("done", tg, flush=True)
    json.dump(out, open("runs/compare_bite.json", "w"), indent=1)

    print("\nTable 1: E and best baseline, optimized and scored under the same bite")
    print("%-20s %-6s %8s %14s" % ("target", "bite", "E", "best baseline"))
    for tg in TARGETS:
        for b in SETTINGS:
            r = out[tg][str(b)]
            print("%-20s x%-5g %8.3f %14.3f" % (tg, b, r["own_loss"], r["best_baseline"]))
    print("\nTable 2: E designs optimized for one bite (rows) scored under another (columns), mean over targets")
    print("%-14s" % "optimized for" + "".join("   scored x%-4g" % b for b in SETTINGS))
    for bt in SETTINGS:
        print("x%-13g" % bt + "".join("%12.3f" % np.mean([out[tg][str(bt)]["under"][str(be)] for tg in TARGETS]) for be in SETTINGS))
    print("\nTable 3: E design composition (isomalt/gelatin/cocoa share; aroma in shell, in core)")
    for tg in TARGETS:
        for b in SETTINGS:
            r = out[tg][str(b)]
            print("%-20s x%-4g %s  shell=%s core=%s" % (tg, b, ["%.2f" % v for v in r["share"]], *r["outer_core"]))
