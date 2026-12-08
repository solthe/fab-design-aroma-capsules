"""R2-4: validity stress test of the relaxations.

Input -> output: chunk id, n chunks -> runs/v2/novelty/r2_valid_{chunk}.json.
Designs (2,400 in total over the chunks): K 1-8, random thicknesses >= 0.3 mm, coats at exactly 0.3 mm,
all-isomalt, all-cocoa-butter, all-gelatin, random materials, sparse and dense doses; each design is assigned an
eater from the 256 test eaters (RB.sample_cfgs(256, 2027)) or the nominal eater, cycling so every eater is used.
Checks per design and aroma:
 (1) round-1 cap: release per sub-step <= M g_j (bound.rate_cap at that eater), sum <= M;
 (2) R2-1 node constraints (bnb.build) for the node of width 0.02 mm around the design's first min(K, 3) coats:
     x = [r / (M/V), c] with c = kappa * dose / (M * coat volume), checked against K x <= d and the bounds;
 (3) for 1 in 10 designs at the nominal eater: loss(design) >= node LB (sequential target) and >= round-1 LB.
Chunk 0 also checks the clearance-only tier on the E31 3D and cracked curves: the clearance-weighted release
q_k = C_k - exp(-lam dt) C_{k-1} must be >= 0 and sum to <= M/V."""
import sys, os, json, glob, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import bound as Bd, bnb, robust as RB, shell_exact as SE, e30_lib as E30, e32_lib as L

chunk, nch = int(sys.argv[1]), int(sys.argv[2])
NTOT = 2400
BASE = Bd.BASE; R = Bd.R
eaters = [BASE] + RB.sample_cfgs(256, 2027)
rng = np.random.default_rng(1000 + chunk)


def make_design(i, rng):
    kind = i % 8
    K = int(rng.integers(1, 9))
    if kind == 0:                                  # all coats at exactly 0.3 mm, then the core
        th = np.full(K, 0.3); th[-1] = R - 0.3 * (K - 1)
    else:
        room = R - 0.3 * K
        cuts = np.sort(rng.uniform(0, 1, K - 1)) * room
        th = np.diff(np.concatenate([[0], cuts, [room]])) + 0.3
    mats = {1: np.zeros(K, int), 2: np.full(K, 2), 3: np.ones(K, int)}.get(kind, rng.integers(0, 3, K))
    if kind in (4, 5):                             # one-hot doses (all of an aroma in one coat)
        doses = np.zeros((K, 2)); doses[rng.integers(0, K), 0] = 1; doses[rng.integers(0, K), 1] = 1
    else:
        doses = rng.dirichlet(np.ones(K) * (0.3 if kind == 6 else 1.0), 2).T
    return th.astype(float), mats, doses


def node_x(th, mats, doses, cfg, a, L_):
    rel = Bd.design_release(th, mats, doses, cfg)
    M = float(np.asarray(cfg.amounts)[a]); r = rel[:, a] / (M / Bd.V)
    dn = doses / doses.sum(0, keepdims=True) * np.asarray(cfg.amounts)[None]
    kap = np.asarray(SE.rates_of(cfg)["kappa"], float)
    D = np.concatenate([[0.0], np.cumsum(th)]); D = np.minimum(D, R); D[-1] = R
    c = np.array([kap[mats[i], a] * dn[i, a] / (M * (bnb.vol(D[i + 1]) - bnb.vol(D[i]))) for i in range(L_)])
    return rel, np.concatenate([r, c])


out = dict(n=0, cap_max_ratio=0.0, cap_sum_max=0.0, node_max_violation=0.0, node_ub_max_violation=0.0,
           loss_minus_nodeLB_min=np.inf, loss_minus_r1LB_min=np.inf, worst=None)
gcache = {}
t0 = time.time()
for i in range(chunk, NTOT, nch):
    eidx = i % len(eaters); cfg = eaters[eidx]
    th, mats, doses = make_design(i, rng)
    if eidx not in gcache:
        gcache[eidx] = Bd.rate_cap(cfg, 0.3)
    g = gcache[eidx]
    L_ = min(len(th), 3)
    prefix = []
    for k in range(L_):
        w = th[k] if k < len(th) - 1 else R - np.sum(th[:k])
        prefix.append((int(mats[k]), max(0.3, w - 0.01), min(R, w + 0.01)))
    for a in range(2):
        rel, x = node_x(th, mats, doses, cfg, a, L_)
        r = x[:Bd.N]
        ratio = float(np.max(r / g)); s = float(r.sum())
        out["cap_max_ratio"] = max(out["cap_max_ratio"], ratio); out["cap_sum_max"] = max(out["cap_sum_max"], s)
        ub, Km, d, Ln = bnb.build(prefix, cfg, a, g)
        if Ln != L_:
            x = np.concatenate([x[:Bd.N], x[Bd.N:Bd.N + Ln]])
        viol = Km @ x - d
        scale = np.maximum(1.0, np.abs(d))
        v = float(np.max(viol / scale)); vu = float(np.max(x - ub))
        if v > out["node_max_violation"]:
            out["worst"] = dict(i=i, a=a, th=th.tolist(), mats=mats.tolist(), eater=eidx, v=v)
        out["node_max_violation"] = max(out["node_max_violation"], v)
        out["node_ub_max_violation"] = max(out["node_ub_max_violation"], vu)
    if eidx == 0 and (i // len(eaters)) % 1 == 0 and i % 10 == chunk % 10:
        import jax.numpy as jnp
        tn = "sequential"; ct = E30.Ct_of(tn, cfg)
        C = np.asarray(SE.curves(jnp.asarray(th, jnp.float32), jnp.asarray(mats), jnp.asarray(doses, jnp.float32), cfg))
        loss = float(L.loss_np(C, ct))
        lbn, _, _ = bnb.node_bound(prefix, tn, cfg, g)
        lb1, _, _ = bnb.node_bound([], tn, cfg, g)
        out["loss_minus_nodeLB_min"] = min(out["loss_minus_nodeLB_min"], loss - lbn)
        out["loss_minus_r1LB_min"] = min(out["loss_minus_r1LB_min"], loss - lb1)
    out["n"] += 1
out["wall_s"] = time.time() - t0

if chunk == 0:                                     # clearance-only tier on E31 3D / cracked curves
    lam = float(BASE.lam); dec = np.exp(-lam * Bd.DT); worst_neg, worst_sum, ncur = 0.0, 0.0, 0
    curves = []
    for f in glob.glob("runs/v2/e31/b/*.json"):
        curves.append(np.asarray(json.load(open(f))["C"], float))
    for f in glob.glob("runs/v2/e31/a_eval_*.json"):
        dct = json.load(open(f))
        for dname, dd in dct["designs"].items():
            for Cc in dd.get("C_held", []):
                curves.append(np.asarray(Cc, float))
    for C in curves:
        if C.ndim != 2 or C.shape[0] != Bd.NOUT:
            continue
        q = C - dec * np.vstack([np.zeros((1, 2)), C[:-1]])
        M = np.asarray(BASE.amounts)[None] / Bd.V
        worst_neg = min(worst_neg, float((q / M).min())); worst_sum = max(worst_sum, float((q.sum(0) / M[0]).max()))
        ncur += 1
    out["clearance_tier"] = dict(n_curves=ncur, min_q_over_M=worst_neg, max_sum_q_over_M=worst_sum)
json.dump(out, open(f"runs/v2/novelty/r2_valid_{chunk}.json", "w"), indent=1, default=float)
print(out)
