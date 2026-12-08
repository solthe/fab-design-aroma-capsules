# E24. From 2D to 3D: a voxel simulator of the same physics, validated, and the bite as a fracture

Files: `sim/aroma3d.py` (simulator), `sim/e24_validate.py`, `sim/e24_fracture.py`, `sim/e24_tables.py`,
`sim/e24_figs.py`, `sim/e24_anim.py`; results in `sim/runs/v2/e24/` (`validate.json`, `fracture.json`,
`tables.md` with every number, logs, `PREREG.md`); figures `sim/runs/v2/figs/e24_*.png`; animations
`sim/runs/v2/anim/e24_*.gif`.

## 1. Why, and the targets set in advance

The axisymmetric simulator cannot represent off-axis beads or voxel mosaics, a bite that cracks the
capsule, or one-sided contact. The proposal said to go to 3D only if non-axisymmetric effects matter, so
E24 has two questions: (i) does a 3D solver reproduce the 2D results on concentric designs, and (ii) does a
non-axisymmetric effect change the predictions enough to matter?

The targets are in `runs/v2/e24/PREREG.md`. They were written after a quick smoke run but before the full
validation and before any fracture run.

| id | hypothesis / pass criterion | result |
|---|---|---|
| V1 | 3D released fraction within 0.005 of the closed form at dx <= 0.1 mm; first-order convergence | **pass** (0.0035 at dx 0.1; error halves per halving) |
| V2 | 3D loss on the 5-coat recipes changes by < 0.001 between the two finest grids | **pass** (<= 0.0001) |
| V3a | \|loss_3D - loss_2D\| < 0.003 against `aroma_sim` **as used by the optimisers** (dx 0.15) | **FAIL** (max 0.019, median 0.009; onsets up to 6.2 s apart) |
| V3b | same, against the converged axisymmetric reference (independent 2D eikonal solver, h 0.05) | **pass** (max 0.0014; onsets within 0.19 s) |
| D1 | a clean fracture at the bite moves the inner aroma's onset by > 2 s, or the loss by > 0.01, in >= half of 8 designs | **pass** (onset moves 7-14 s in 8/8 with ONE plane; loss +0.01 or more in 4/8) |

Targets used: the four v2 targets (`sequential`, `lavender_first`, `burst_then_sustain`, `alternating`),
the `lit_fast` literature parameters and `optimize.curve_loss`. Each 3D curve is scored with
`bench.metrics_from_out`, the same function as the bench, so loss, f2, onset (10% of peak) and
released-air fraction are identical by construction.

## 2. What was built, end to end

**Input.** A voxel grid at cell size dx covers the 12 mm capsule (R = 6 mm sphere, anti-aliased surface,
the same `phi0` rule as `aroma_sim`). Each voxel holds:
- one material index m (isomalt, gelatin or cocoa butter: what a multi-material printer deposits);
- two aroma loadings (lime, lavender), each normalised so every design carries the same total mass.

The rates are `literature_config`, not re-fitted:
- sucking speeds v_m = 0.005 / 0.080 / 0.015 mm/s;
- chew factors 10 / 1.25 / 2.5 after a smooth bite at 3 s (width 0.25 s);
- air fractions kappa (fat retains limonene);
- clearance lam = 0.2 /s.

Optional extras: fracture planes that open at a given time, and a mask of surface that is not exposed.

**Step 1: arrival times.** The front reaches voxel x at time T(x), with v_m g_m(T) |grad T| = 1, where
g_m(t) = 1 + (chew_m - 1) sigmoid((t - 3)/0.25).
- *Time warp.* The speed depends on time, but only through a per-material factor. In each voxel's own warped
  clock W_m(t) = integral of g_m (closed form, softplus) the equation is a static eikonal equation,
  |grad W_m(T)| = 1/v_m. So the smooth bite is exact, with no time stepping. `indep/eikonal.py` does the same
  thing for a sharp bite via exact piecewise edge costs; here it is generalised to the smooth bite and
  per-material clocks.
- *Solver.* Neighbour times are mapped into the voxel's clock and the 3D Godunov upwind quadratic is solved.
  The result is mapped back with W_m^-1 (6 Newton steps). Jacobi iterations run until nothing changes
  (about 2 x cells across, convergence-checked in a `while_loop`).
- *Sources.* The outer surface starts at depth/v. A fracture plane becomes a source at the bite time.

**Step 2: release per material.** A voxel's solid is eroded linearly in its own warped clock, over
[W(T) - h/2v, W(T) + h/2v]. Boundary voxels are anti-aliased so release starts exactly at t = 0. The
aroma reaching mouth air is the loading times kappa[m, aroma].

**Step 3: clearance filter.** C_{k+1} = C_k e^{-lam dt} + dM_air,k / V. This is the same discrete filter and
dt (0.05 s) as `aroma_sim`, sampled at the same 60 output times.

**Output.** Mouth-air curves C (60 x 2), then loss, f2, onsets and released fraction via
`bench.metrics_from_out`. The arrival-time field T(x) is also returned, so the solid left at any time t is
simply {T > t} (used for the slices and the animation).

### Design choices and why

- **Arrival time, not time-stepping a level set.** One static solve gives the whole history. Any output
  time resolution is free, a crack is just one more source term, and the field is what the rendering and
  the fabrication check need. A level-set time-stepper would need more than 1200 steps at a CFL-limited dt.
- **Godunov 6-neighbour update, not a 26-neighbour graph (Dijkstra / min-plus).** Graph distances on any
  finite stencil have a direction-dependent "metrication" bias that does not shrink with dx (several % for
  26 neighbours). The Godunov update is exact for plane fronts in every direction and converges at O(h).
  Measured: first order, error halves per halving of dx (V1).
- **Hard materials per voxel.** This is what is fabricated. It is not differentiable in the material;
  see the next steps.
- **Mirror symmetry option (octant / quarter / half).** It is exact (octant vs full domain: 3e-7 relative
  difference) and 8x / 4x / 2x cheaper. Used for concentric designs and centred cracks; the off-centre crack
  uses a quarter domain.
- **Resolution: dx = 0.1 mm for design work, 0.05 mm for reported numbers.** On the 24 designs, dx 0.1 is
  within 0.0006 loss / 0.26 s onset / 1.3 f2 points of dx 0.025, at 0.1 s per forward run. Even dx 0.2
  meets the 0.003 criterion (max 0.0022 against the converged 2D reference). Printer resolution
  (0.1-0.2 mm nozzles) is therefore also the solver's working resolution.

## 3. Validation (numbers; full tables in `runs/v2/e24/tables.md`)

**Analytic spheres** (max error in released fraction over 0-60 s):

| case | dx 0.2 | 0.1 | 0.05 | 0.025 |
|---|---|---|---|---|
| gelatin, no bite: 1 - (1 - vt/R)^3 | 0.0070 | 0.0035 | 0.0017 | 0.0009 |
| gelatin, smooth bite: 1 - (1 - vW(t)/R)^3 | 0.0070 | 0.0035 | 0.0017 | 0.0009 |
| 1.5 mm gelatin over cocoa butter, bite (per-material warps across an interface) | 0.0095 | 0.0057 | 0.0027 | 0.0014 |

**A buried layer** (lime only at 1.25-1.75 mm depth, all gelatin, bite; exact t10 = 13.55 s). This is the
sharpest test of onset timing:

| solver | dx 0.15-0.2 | 0.1 | 0.05 | 0.025 | 0.0125 |
|---|---|---|---|---|---|
| 3D (t10 error, s) | -0.26 (0.2) | -0.08 | -0.05 | -0.02 | - |
| 2D `aroma_sim` (t10 error, s) | **-3.10** (0.15) | -2.32 | -1.43 | -0.81 | -0.43 |

**Grid convergence** (3D, 24 designs = 4 five-coat recipes + 20 cmaes_bl six-coat designs; error vs dx 0.025):

| dx (mm) | voxels (octant) | max \|d loss\| | max \|d onset\| (s) | max \|d f2\| | wall per forward run (s) |
|---|---|---|---|---|---|
| 0.2 | 33 k | 0.0019 | 0.82 | 3.5 | 0.08 |
| 0.1 | 238 k | 0.0006 | 0.26 | 1.3 | 0.11 |
| 0.05 | 1.8 M | 0.0002 | 0.05 | 0.5 | 0.41 |
| 0.025 | 14.2 M | (ref) | (ref) | (ref) | 3.1 |

Runtimes are on one RTX 2080 Ti shared with 3 BO jobs (memory capped at 33%). The full-sphere equivalent of
dx 0.025 is 113 M voxels.

**3D vs 2D on the same concentric designs** (3D at dx 0.025; 24 designs):

| 2D reference | max \|d loss\| | median | max \|d onset\| (s) | max \|d f2\| |
|---|---|---|---|---|
| `aroma_sim` dx 0.15 (the optimisation grid) | 0.0194 | 0.0088 | 6.18 | 11.9 |
| `aroma_sim` dx 0.05 | 0.0206 | 0.0056 | 3.06 | 14.6 |
| `aroma_sim` dx 0.0125 | 0.0117 | 0.0019 | 1.09 | 5.8 |
| independent 2D eikonal (`indep/`), h 0.1 | 0.0026 | 0.0003 | 0.47 | 3.4 |
| independent 2D eikonal, h 0.05 | 0.0014 | 0.0003 | 0.19 | 2.9 |

**Finding: the reference simulator has an error.** `aroma_sim` is a first-order upwind scheme on the
volume fraction phi. Its numerical diffusion (about v dx / 2) smears the front over sqrt(v dx t), roughly
0.35 mm by 10 s at dx 0.15. A buried aroma layer therefore starts releasing **3 s early** at the
optimisation grid, and the error converges only slowly (still 0.4 s at dx 0.0125). Two solvers that share no
code (3D arrival time; 2D eikonal) agree with each other within 0.0014 loss and with the analytic layer
onset within 0.05 s.

Consequences for earlier results:
- V3a fails. Losses in E1-E23 were computed with a solver whose onsets for inner coats are 2-6 s early.
- **Ranking:** within target, the Kendall tau between 2D (dx 0.15) and converged losses is 0.14 / -0.93 /
  0.45 / 0.28. For lavender_first the order of the 5 cmaes_bl seeds and the recipe is reversed.
  - The lavender_first recipe goes from 0.016 to 0.033 (now worse than every cmaes_bl design).
  - Sequential improves (0.027 to 0.022) and alternating improves (0.038 to 0.023).
  - Burst stays about the same (0.037 to 0.039; lime f2 46, still failing as E17 predicted).
- **Re-dosing:** the exact convex dosing redone with the converged 3D responses lowers several losses
  (lavender_first cmaes_bl 0.0225 to 0.0117, recipe 0.0335 to 0.0246, burst recipe 0.039 to 0.033).
  The bilevel/E-series optimum was found for a biased simulator.
- E8 already showed eikonal losses "the same or lower". That was the same bias, but it was read as
  agreement because losses, unlike onsets, partly cancel.

## 4. Demonstration: the bite as a fracture, not a speed-up

**Why this demonstration.** Chewing is the dominant and least-certain physics (E10, E20). Every
v2 design works by exposing coats in order, and a crack breaks that order. The 2D model treats the bite only as
a speed-up, so it cannot be right if the capsule cracks. Option (b), beads vs the E17 bound, is a proven
bound (E17 is exact over any release schedule, so geometry cannot beat it). Option (c), one-sided contact,
is a smaller perturbation. Both are supported by `aroma3d` (`exposed=` mask, arbitrary voxel fields) and
are left as next steps.

**Setup.** At t_bite = 3 s the capsule splits along clean planes through every material: one plane through
the centre (half), two planes (quarter), three planes (octant), or one plane 2 mm off-centre. The faces are
free surfaces from then on, with the same chew factors. Designs: the four 5-coat recipes and the best
cmaes_bl design per target (dx 0.05). For each case we also re-run the exact convex dosing with the cracked
responses (coats fixed) to see whether dosing can absorb a known crack.

| target / design | intact (= 2D assumption) | half | quarter | octant | off-centre | inner-aroma onset, intact -> half (s) |
|---|---|---|---|---|---|---|
| sequential recipe | 0.022 (f2 56/71) | 0.023 (56/64) | 0.036 | 0.054 | 0.023 | 14.3 -> 6.4 |
| lavender_first recipe | 0.034 (67/62) | 0.034 (51/62) | 0.076 | 0.129 | 0.032 | 19.2 -> 5.6 |
| burst recipe | 0.039 (46/74) | **0.136** (46/37) | 0.287 | 0.423 | 0.104 | 17.0 -> 4.1 |
| alternating recipe | 0.024 (62/66) | **0.099** (31/51) | 0.144 | 0.179 | 0.062 | 15.6 -> 5.7 |
| sequential cmaes_bl s1 | 0.024 | 0.028 | 0.042 | 0.061 | 0.028 | 13.4 -> 6.0 |
| lavender_first cmaes_bl s4 | 0.023 | 0.032 | 0.077 | 0.131 | 0.031 | 18.3 -> 5.0 |
| burst cmaes_bl s2 | 0.040 | **0.191** | 0.388 | 0.529 | 0.125 | 15.1 -> 3.9 |
| alternating cmaes_bl s3 | 0.018 | **0.099** | 0.145 | 0.179 | 0.060 | 15.1 -> 5.4 |

- **How wrong is the 2D bite model, and when?** The outer aroma (0-10 s) is unaffected, with deviation
  below 3% of its peak. Everything buried is wrong from the crack onwards. The inner aroma appears 7-14 s
  early, as a slow shoulder from 3 s fed by the crack faces, and its peak is about 17% lower with one crack
  and about 45% lower with three. The largest deviation is at 11-23 s, which is exactly the window the sequential, lavender-first and alternating
  targets reward. Alternating's late lime pulse (about 40 s) loses up to 85% of its peak.
- **Which designs are fragile.** Designs that rely on a thick slow "timer" (burst's lavender reservoir,
  alternating's late lime) degrade 3-5x with one crack. Sequential and lavender-first gain little loss from
  one crack, because the cumulative term forgives early leakage. But their inner-aroma f2 drops by
  7-22 points, and lavender_first lime falls to 50-51, at the pass line. With two cracks only the sequential
  designs still pass f2 (borderline, 50-53); with three cracks every design fails.
- **Can dosing absorb it?** Partly, and only for some designs. Exact re-dosing for a known off-centre crack
  repairs burst (0.104 to 0.048 recipe; 0.125 to 0.060 cmaes_bl; lavender f2 back to 58-60). It recovers
  little for centred cracks (half-fracture burst: 0.136 to 0.136; alternating: 0.099 to 0.085). The coat
  layout itself must change.
- **Fabrication reading.** A brittle isomalt timer probably cracks (isomalt has a chew factor of 10 because it
  shatters). The designs most likely to crack are the ones the crack hurts most.

## 5. Figures (what to look at)

- `figs/e24_validation.png`. (a) Error vs dx for the analytic spheres and the buried layer: 3D lines fall
  with slope 1, while 2D `aroma_sim` sits 10x higher. (b) Onset error of a buried layer: 3D within 0.3 s at
  every dx, 2D `aroma_sim` 3 s early at its optimisation grid and converging slowly. (c) Loss of each of the
  24 designs in 2D vs 3D: the independent eikonal crosses sit on the diagonal, and `aroma_sim` points spread
  off it, moving towards it as dx shrinks.
- `figs/e24_fracture_curves.png`. Mouth-air curves of the four 5-coat recipes, lime (top) and lavender
  (bottom), with the target in grey, the 2D curve dashed, 3D intact in black and the cracks in colour. Look
  at the inner aroma: the coloured curves start rising at the dotted 3 s line, long before the black one,
  and with three cracks burst's lavender reservoir (third column, bottom) is used up by about 30 s. Also compare dashed vs black:
  the 2D front is visibly smeared (the numerical-diffusion finding).
- `figs/e24_slices.png`. Sequential recipe, section at y = 1 mm, at 0 / 3.5 / 8 / 15 / 30 s for intact,
  half crack and octant crack (beige isomalt, pink gelatin, brown cocoa butter; green and violet mark lime
  and lavender coats). Look at the violet lavender coat: intact, it is reached at about 14 s from outside;
  cracked, it is eaten from the crack faces from 3 s. In the octant case the lavender coat is gone by 15 s and
  nothing is left at 30 s, while the intact isomalt timer still stands.
- `anim/e24_sequential.gif`, `anim/e24_alternating.gif`. Left: the capsule section eroding, intact (top)
  vs one crack at 3 s (bottom). Right: lime and lavender mouth-air curves drawn as time runs, black intact,
  red cracked, grey target. Look at the moment the crack opens and how the red inner-aroma curve departs
  from the black one.

## 6. Runtime, memory, limits

- **Runtime:** 0.1 s per forward run at dx 0.1 (238 k octant voxels), 0.4 s at 0.05, 3.1 s at 0.025
  (14 M voxels), on a shared 2080 Ti. The 2D `aroma_sim` takes 0.02 s at dx 0.15. A 3D design evaluation at
  dx 0.1 therefore costs about 5x a 2D one. That is cheap enough for CMA-ES: 3500 plain evaluations take
  about 6 min, or about 45 min with exact dosing (K+1 solves each).
- **Memory:** every run fitted under the 33% cap (3.6 GB). The largest run (14 M voxels) needs about 15
  float32 fields; peak usage was not measured.
- **Limits:**
  - First-order accurate.
  - Not differentiable in the material field (hard voxels); differentiable in the aroma loading (linear).
  - Cracks are axis-aligned planes snapped to voxel faces, opened instantaneously through every
    material, with no fragment motion or swallowing. They are worst-case clean fractures, not a fracture
    model.
  - The same literature rates as 2D, so the rate uncertainty (E5, E20) is untouched.
  - No diffusion inside the solid (E14: negligible).

## 7. Next steps

1. **Re-baseline v2 on a converged solver.** Use `aroma3d` at dx 0.1 (or the 2D eikonal) to re-score E3-E23
   and re-run the exact dosing. Rankings changed for lavender_first and the re-dosed losses are lower.
   Alternatively, replace `aroma_sim`'s phi-upwind scheme with an arrival-time core. This is the most
   important consequence of E24.
2. **Fracture-robust design.** CMA-ES over coat thickness and material plus exact convex dosing, with the
   objective an expectation over crack scenarios (none / half / off-centre, weighted by a fracture
   probability per material; isomalt cracks, gelatin does not). Each evaluation costs K+1 3D solves at
   dx 0.1, about 0.7 s. Measure fracture patterns in the lab (bite tests on isomalt- vs gelatin-shelled
   capsules) before weighting.
3. **Non-axisymmetric multi-material voxel design at printer resolution.** Optimise per-voxel material
   (0.1-0.2 mm, the solver's working resolution) with CMA-ES on a low-dimensional parametrisation (beads,
   lattices), or gradients via a relaxed (soft-min) Jacobi solver or the adjoint of the eikonal. Check
   option (b): off-axis beads for burst must stay below the E17 bound, which is a good test of the
   optimiser.
4. **Couple to `fabricate.py`.** Export the voxel material and aroma fields as per-layer multi-material
   slices or G-code for the multi-nozzle printer. Re-simulate the as-printed voxelisation (bead
   width x layer height) in 3D as the final check before printing.
5. One-sided contact (palate): `exposed=` mask plus a per-side speed; this needs a contact model.

---

## Ready-to-paste text for EXPERIMENTS.md

```
## E24. From 2D to 3D (`aroma3d.py`, `e24_validate.py`, `e24_fracture.py`; note `runs/v2/E24_3D_NOTE.md`)
A 3D voxel simulator of the same physics: per-voxel material and aroma, arrival time of the erosion front
from a 3D Godunov eikonal solver run in each material's own warped clock (exact smooth bite with
per-material chew factors), linear release per voxel, aroma_sim's clearance filter and metrics. 0.1 s per
run at dx 0.1 mm (octant symmetry), 3 s at 0.025 mm (14 M voxels), on a shared 2080 Ti.
Targets set in advance (runs/v2/e24/PREREG.md) and outcome:
- V1 analytic spheres (no bite, bite, two materials): max error 0.0035 at dx 0.1, first order. PASS.
- V2 grid convergence (24 concentric designs): dx 0.1 within 0.0006 loss / 0.26 s onset of dx 0.025. PASS.
- V3 agreement within 0.003 loss on the same concentric designs: vs the independent 2D eikonal max 0.0014
  (PASS); vs aroma_sim at the optimisation grid max 0.019, onsets up to 6 s apart (FAIL).
- Diagnosis of the FAIL: aroma_sim's first-order upwind scheme on phi has numerical diffusion. A buried
  aroma layer starts releasing 3.1 s early at dx 0.15 (exact t10 13.55 s; 3D -0.05 s), and the error
  converges slowly (-0.43 s at dx 0.0125). Converged losses differ: lavender_first recipe 0.016 -> 0.033,
  sequential 0.027 -> 0.022, alternating 0.038 -> 0.023, burst 0.037 -> 0.039; within-target ranking of
  lavender_first designs reversed (Kendall tau -0.93). Exact re-dosing with converged responses lowers
  losses (e.g. lavender_first cmaes_bl 0.0225 -> 0.0117). Earlier E-series numbers need re-scoring.
- D1 demonstration: the first bite as a clean fracture at 3 s (2D cannot represent it). One centred
  crack moves the inner aroma's onset 7-14 s earlier in 8/8 designs; loss rises > 0.01 in 4/8 (burst
  0.039 -> 0.136, alternating 0.024 -> 0.099); with 3 cracks every design fails f2 (loss 0.05-0.53). The outer
  aroma is unaffected (< 3% of peak); errors are largest at 12-22 s. Exact re-dosing repairs an
  off-centre crack for burst (0.104 -> 0.048) but not centred cracks. PASS (3D matters).
Next: re-score v2 on a converged solver; fracture-robust coat design (expected loss over crack
scenarios); non-axisymmetric voxel design at printer resolution coupled to fabricate.py.
```

## 2-3 sentences for the page

We rebuilt the capsule simulator in full 3D (voxels at printer resolution, 0.1 s per simulation). It matches
exact solutions and an independent solver, and it showed that our original 2D solver releases buried
aromas about 3 s too early, so the earlier scores have to be recomputed. In 3D we could also simulate what
2D cannot: if the first bite cracks the capsule, the inner aroma arrives 7-14 s early and timer-based
designs (burst, alternating) fail. A capsule that must survive chewing has to be designed for its fracture
pattern, not only for its coats.
