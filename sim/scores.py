"""Aroma scores: a tiny DSL for "what should the mouth smell, and when" (course Lecture 14).

A score is a few lines, one per aroma, written like a musical part:

    score sequential
    lime     = pulse(7s, 1.5s)
    lavender = pulse(24s, 3s)

Primitives (all times carry units, s; weights are unitless):
    pulse(t, width[, w])    Gaussian release-rate burst centered at t
    hold(t0, t1[, w])       constant release rate between t0 and t1 (soft edges)
    ramp(t0, t1[, w])       linearly increasing rate between t0 and t1
    decay(t0, tau[, w])     exponential decay starting at t0
Parts are summed with '+'.

Pipeline (as in the lecture's six phases): parse -> IR (typed nodes, units) -> validate
-> emit target curves (q*, R*, I*) for the optimizer.  The validator also checks a score
against the *temporal resolution* of a capsule: a feature of width w cannot be "played"
by a printed layer of thickness l eroding at speed v unless w >= l / v (see resolution()).
"""
import re
from dataclasses import dataclass
import numpy as np

AROMA_NAMES = ("lime", "lavender")


class ScoreError(ValueError):
    pass


@dataclass(frozen=True)
class Q:            # quantity with unit
    v: float
    unit: str


@dataclass(frozen=True)
class Prim:
    kind: str
    args: tuple      # of Q
    weight: float


@dataclass(frozen=True)
class Score:
    name: str
    parts: dict      # aroma -> tuple[Prim]


SIGS = {"pulse": ("s", "s"), "hold": ("s", "s"), "ramp": ("s", "s"), "decay": ("s", "s")}
_tok = re.compile(r"\s*([A-Za-z_]+)\s*\(([^)]*)\)\s*")


def _quantity(txt):
    m = re.fullmatch(r"\s*([-+]?\d*\.?\d+)\s*(s|ms|)\s*", txt)
    if not m:
        raise ScoreError(f"cannot read quantity '{txt.strip()}'")
    v, u = float(m.group(1)), m.group(2)
    if u == "ms":
        v, u = v / 1000, "s"
    return Q(v, u or "1")


def parse(text):
    name, parts = None, {}
    for ln, line in enumerate(text.strip().splitlines(), 1):
        line = line.split("#")[0].strip()
        if not line:
            continue
        if line.startswith("score"):
            name = line.split(None, 1)[1].strip()
            continue
        if "=" not in line:
            raise ScoreError(f"line {ln}: expected 'aroma = ...'")
        aroma, expr = [s.strip() for s in line.split("=", 1)]
        if aroma not in AROMA_NAMES:
            raise ScoreError(f"line {ln}: unknown aroma '{aroma}' (known: {AROMA_NAMES})")
        prims = []
        for term in expr.split("+"):
            m = _tok.fullmatch(term)
            if not m:
                raise ScoreError(f"line {ln}: cannot read term '{term.strip()}'")
            kind, args = m.group(1), [a for a in m.group(2).split(",") if a.strip()]
            if kind not in SIGS:
                raise ScoreError(f"line {ln}: unknown primitive '{kind}'")
            qs = [_quantity(a) for a in args]
            sig = SIGS[kind]
            if len(qs) not in (len(sig), len(sig) + 1):
                raise ScoreError(f"line {ln}: {kind} takes {len(sig)} times and an optional weight")
            for q, u in zip(qs, sig):
                if q.unit != u:
                    raise ScoreError(f"line {ln}: {kind} needs a time in s, got '{q.v}' without unit")
            w = qs[len(sig)].v if len(qs) > len(sig) else 1.0
            prims.append(Prim(kind, tuple(qs[:len(sig)]), w))
        parts[aroma] = tuple(prims)
    if name is None:
        raise ScoreError("missing 'score <name>' line")
    return Score(name, parts)


def validate(score, t_end=60.0):
    msgs = []
    for a in AROMA_NAMES:
        if a not in score.parts:
            raise ScoreError(f"score '{score.name}': aroma '{a}' has no part (equal amounts are required)")
        for p in score.parts[a]:
            x, y = p.args[0].v, p.args[1].v
            if p.weight <= 0:
                raise ScoreError(f"{a}: weight must be positive, got {p.weight}")
            if not (0 <= x <= t_end):
                raise ScoreError(f"{a}: {p.kind} starts at {x} s, outside 0-{t_end} s")
            if p.kind in ("hold", "ramp") and y <= x:
                raise ScoreError(f"{a}: {p.kind} end {y} s must be after start {x} s")
            if p.kind in ("pulse", "decay") and y <= 0:
                raise ScoreError(f"{a}: {p.kind} width must be positive")
    return msgs


def rate(prim, t):
    a, b = prim.args[0].v, prim.args[1].v
    if prim.kind == "pulse":
        g = np.exp(-0.5 * ((t - a) / b) ** 2); g /= g.sum()
    elif prim.kind == "hold":
        g = 1 / (1 + np.exp(-(t - a) / 1.5)) / (1 + np.exp((t - b) / 1.5)); g /= g.sum()
    elif prim.kind == "ramp":
        g = np.clip((t - a) / (b - a), 0, 1) * (t <= b); g /= g.sum()
    elif prim.kind == "decay":
        g = np.where(t >= a, np.exp(-(t - a) / b), 0.0); g /= g.sum()
    return prim.weight * g


def compile_score(score, t):
    validate(score, t[-1])
    return tuple(sum(rate(p, t) for p in score.parts[a]) for a in AROMA_NAMES)


def resolution(score, layer_mm, speed_mm_s):
    """Temporal-resolution check: sharpest feature width vs. layer / speed (s)."""
    dt_min = layer_mm / speed_mm_s
    out = []
    for a in AROMA_NAMES:
        for p in score.parts[a]:
            # a layer of thickness l releases uniformly over l/v: its std is (l/v)/sqrt(12).
            w = p.args[1].v if p.kind in ("pulse", "decay") else 1.5
            if w < dt_min / np.sqrt(12):
                out.append(f"{a}: {p.kind} width {w:.2f} s is below the capsule's resolution "
                           f"~{dt_min:.2f} s (layer {layer_mm} mm / {speed_mm_s * 1000:.0f} um/s)")
    return out


LIBRARY = {
    "sequential": """score sequential
lime     = pulse(7s, 1.5s)
lavender = pulse(24s, 3s)""",
    "lavender_first": """score lavender_first
lime     = pulse(24s, 3s)
lavender = pulse(7s, 1.5s)""",
    "burst_sustain": """score burst_sustain
lime     = pulse(5s, 1s)
lavender = hold(10s, 55s)""",
    "alternating": """score alternating   # lime, then lavender, then lime again
lime     = pulse(6s, 1.5s, 0.5) + pulse(40s, 3s, 0.5)
lavender = pulse(22s, 3s)""",
}


def to_target_json(text, dt=0.5, t_end=60.0):
    """Compile a score to the sketch-target format used by optimize.target_curves:
    {"lime": [[t, y], ...], "lavender": [...]} (shape only; areas are set by the aroma amounts)."""
    t = np.arange(0.0, t_end + 1e-9, dt)
    sc = parse(text)
    ql, qv = compile_score(sc, t)
    r = lambda q: [[float(a), round(float(b / q.max()), 5)] for a, b in zip(t, q)]
    return {"lime": r(ql), "lavender": r(qv), "score": text.strip()}


if __name__ == "__main__":
    import json, sys
    for name in sys.argv[1:]:
        json.dump(to_target_json(LIBRARY[name]), open(f"targets/{name}.json", "w"))
        print("wrote targets/%s.json" % name)
