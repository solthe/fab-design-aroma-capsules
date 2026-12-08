"""R2-1 driver: best-first branch-and-bound over the outer coats (materials, thickness intervals).

Input -> output: target, node budget, workers -> global certified lower bound on the loss of ANY concentric
capsule (coats >= 0.3 mm, any K, any materials and doses) at the nominal eater:
    LB = min(UB_known, min over open leaves of the node bound)
(a design lies in exactly one leaf of the partition; a leaf pruned because its bound >= UB_known cannot hold a
design better than UB_known). Branching: a node whose last coat interval is wider than 0.0125 mm is bisected;
otherwise the next coat is added (3 materials x thickness intervals). Root children = coat 1.
Output: runs/v2/novelty/r2_bnb_{t3}.json (trace of the global LB, the lowest leaves)."""
import sys, os, json, time, heapq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
import bnb, bound as Bd

UBK = dict(sequential=0.0134027, lavender_first=0.0091000, burst_then_sustain=0.0203200, alternating=0.0144303)
SH = dict(sequential="seq", lavender_first="lav", burst_then_sustain="bur", alternating="alt")
R = Bd.R; HMIN = 0.3; WMIN = 0.0125
EDGES = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, R]
tn = sys.argv[1]; budget = int(sys.argv[2]); nw = int(sys.argv[3]) if len(sys.argv) > 3 else 4
UB = UBK[tn]; G = None


def init():
    global G
    G = Bd.rate_cap(Bd.BASE, HMIN)


def evaluate(prefix):
    lb, ubv, per = bnb.node_bound([tuple(p) for p in prefix], tn, Bd.BASE, G, fw_iters=200)
    return prefix, lb, ubv


def next_coats(prefix):
    used = sum(p[1] for p in prefix)              # smallest depth the prefix can end at
    room = R - used
    if prefix and room < 2 * HMIN - 1e-9:         # no room for another coat plus a core >= 0.3 mm... still allow core
        pass
    if room <= HMIN + 1e-9:
        return []
    out = []
    for m in range(3):
        for a, b in zip(EDGES[:-1], EDGES[1:]):
            if a >= room - 1e-9:
                break
            out.append(prefix + [(m, a, min(b, R))])
    return out


def children(prefix):
    m, lo, hi = prefix[-1]
    if hi - lo > WMIN:
        mid = 0.5 * (lo + hi)
        return [prefix[:-1] + [(m, lo, mid)], prefix[:-1] + [(m, mid, hi)]]
    return next_coats(prefix)


if __name__ == "__main__":
    t0 = time.time(); heap = []; n_eval = 0; trace = []; pruned = 0; closed_leaves = []
    with Pool(nw, initializer=init) as pool:
        for pre, lb, ubv in pool.imap_unordered(evaluate, next_coats([])):
            n_eval += 1
            if lb < UB:
                heapq.heappush(heap, (lb, n_eval, pre))
            else:
                pruned += 1
        while heap and n_eval < budget:
            glb = min(UB, heap[0][0])
            trace.append((n_eval, glb, time.time() - t0))
            if glb >= UB / 1.10 and len(trace) % 5 == 0:
                pass
            batch = []
            while heap and len(batch) < nw * 2:
                lb, _, pre = heapq.heappop(heap)
                ch = children(pre)
                if not ch:
                    closed_leaves.append((lb, pre)); continue
                batch += ch
            if not batch:
                break
            for pre, lb, ubv in pool.imap_unordered(evaluate, batch):
                n_eval += 1
                if lb < UB:
                    heapq.heappush(heap, (lb, n_eval, pre))
                else:
                    pruned += 1
            if len(trace) % 10 == 0:
                print(n_eval, "global LB %.6f" % min(UB, heap[0][0] if heap else UB,
                      min([c[0] for c in closed_leaves], default=UB)), "UB/LB %.3f" %
                      (UB / min(UB, heap[0][0] if heap else UB, min([c[0] for c in closed_leaves], default=UB))),
                      "open", len(heap), "pruned", pruned, "%.0fs" % (time.time() - t0), flush=True)
    glb = min([UB] + [h[0] for h in heap] + [c[0] for c in closed_leaves])
    out = dict(target=tn, UB_known=UB, global_LB=glb, ratio=UB / glb, n_eval=n_eval, pruned=pruned,
               open=len(heap), wall_s=time.time() - t0, trace=trace[::5],
               lowest=[dict(lb=h[0], prefix=h[2]) for h in sorted(heap)[:10]],
               closed=[dict(lb=c[0], prefix=c[1]) for c in sorted(closed_leaves)[:10]])
    json.dump(out, open(f"runs/v2/novelty/r2_bnb_{SH[tn]}.json", "w"), indent=1)
    print({k: v for k, v in out.items() if k not in ("trace", "lowest", "closed")})
