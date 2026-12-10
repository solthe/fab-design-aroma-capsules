"""Sensitivity of the designs to the placeholder physics.

Sensitivity here = how much the RESULT moves when one assumed parameter is changed.
Two readings, both reported:
  1. Design robustness: take each fixed design (from baselines.py), re-simulate it with a parameter scaled,
     and measure (a) change in loss against the same sketch, (b) shift of each aroma's onset (time to 10% of its peak).
  2. Ranking stability: with the parameter scaled, does topology optimization (E) still beat the best baseline?
     (fixed designs, so this is a conservative test: nobody re-optimizes.)
Run after baselines.py:  python sensitivity.py  ->  runs/sensitivity.json
"""
import dataclasses
import json

import jax.numpy as jnp
import numpy as np

import optimize as O
from baselines import Evaluator, TARGETS

METHODS = {"A": "A mixed matrix", "B": "B coated particles", "C": "C random x20", "D": "D Bayesian opt x60", "E": "E topology opt"}
BASE = O.fast_config(filter_radius=0.45)
S0 = BASE.speeds  # isomalt, gelatin, cocoa butter


def scaled(**kw):
    return dataclasses.replace(BASE, **kw)


CASES = {
    "nominal": BASE,
    "all speeds x0.9": scaled(speeds=tuple(0.9 * s for s in S0)),
    "all speeds x1.1": scaled(speeds=tuple(1.1 * s for s in S0)),
    "all speeds x0.7": scaled(speeds=tuple(0.7 * s for s in S0)),
    "all speeds x1.3": scaled(speeds=tuple(1.3 * s for s in S0)),
    "isomalt x1.1": scaled(speeds=(1.1 * S0[0], S0[1], S0[2])),
    "gelatin x1.1": scaled(speeds=(S0[0], 1.1 * S0[1], S0[2])),
    "cocoa butter x1.1": scaled(speeds=(S0[0], S0[1], 1.1 * S0[2])),
    "clearance x0.5": scaled(lam=0.5 * BASE.lam),
    "clearance x2": scaled(lam=2.0 * BASE.lam),
    "bite x2 at 3 s": scaled(chew_boost=2.0),
    "bite x3 at 3 s": scaled(chew_boost=3.0),
}


def load(path):
    d = np.load(path)
    return {k: jnp.asarray(d[k]) for k in d.files}


def onsets(t, C, frac=0.1):
    return np.array([t[np.argmax(C[:, i] >= frac * C[:, i].max())] for i in range(C.shape[1])])


if __name__ == "__main__":
    out = {}
    for tg in TARGETS:
        spec = json.load(open(f"targets/{tg}.json"))
        designs = {k: load(f"runs/design_{tg}_{k}.npz") for k in "ABCD"}
        designs["E"] = load(f"runs/baseline_E_{tg}.npz")
        nominal_on = {}
        for case, cfg in CASES.items():
            ev = Evaluator(spec, cfg)
            for k, p in designs.items():
                C = np.asarray(ev.sim(p)["C"])
                on = onsets(ev.t, C)
                loss = ev.loss(p)
                if case == "nominal":
                    nominal_on[k] = on
                    out.setdefault(tg, {}).setdefault(case, {})[k] = dict(loss=loss, onset=on.tolist())
                else:
                    out[tg].setdefault(case, {})[k] = dict(loss=loss, onset=on.tolist(),
                                                            onset_shift=np.abs(on - nominal_on[k]).tolist())
        print("done", tg, flush=True)
    json.dump(out, open("runs/sensitivity.json", "w"), indent=1)

    # summary table: mean over the 3 targets
    print("\nmean loss over targets (design fixed, parameter changed)")
    print("%-20s" % "case" + "".join("%9s" % k for k in "ABCDE") + "   E beats best baseline on")
    for case in CASES:
        row, wins = [], 0
        for k in "ABCDE":
            row.append(np.mean([out[tg][case][k]["loss"] for tg in TARGETS]))
        for tg in TARGETS:
            wins += out[tg][case]["E"]["loss"] < min(out[tg][case][k]["loss"] for k in "ABCD")
        print("%-20s" % case + "".join("%9.3f" % v for v in row) + "   %d/3 targets" % wins)
    print("\nmean |onset shift| in s vs nominal (lime, lavender averaged)")
    for case in list(CASES)[1:]:
        row = [np.mean([np.mean(out[tg][case][k]["onset_shift"]) for tg in TARGETS]) for k in "ABCDE"]
        print("%-20s" % case + "".join("%9.1f" % v for v in row))
