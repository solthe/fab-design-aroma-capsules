# Timed aroma capsules: computational design and fabrication

**MIT 6.4420 Computational Design and Fabrication, final report.** Branch `sim-v2`. Interactive walkthrough:
`walkthrough/index.html` (published as a page; live simulator, 3D model, build guide). Full experiment log:
`sim/EXPERIMENTS.md` (E1–E33, every experiment with its hypothesis, pass/fail target, result and failures).

## Summary

We design a 12 mm edible capsule of concentric coats (isomalt, gelatin, cocoa butter) carrying two aromas,
lime and lavender, so that their concentrations in the mouth's air follow a target timeline over 60 s as the
capsule dissolves. The main deliverable is the *sequential* capsule: lime from 1 s, lavender from 12.7 s
(target 11.4 s), peaks at 4 and 20 s, FDA f2 similarity 57/75 (pass is 50). Five coats of at least 0.3 mm,
made by dip coating, are enough. The capsule comes with a print kit: two-part moulds for every stage,
silicone-master files, build sheets and pre-registered lab predictions.

Method: an exact closed-form erosion solver for concentric coats (E29), a bilevel optimiser (CMA-ES over coat
depths and materials, an exact convex QP for the doses inside), a 3D voxel eikonal solver for cracks and
non-concentric designs (E24, E31), and statistics over simulated eaters (fresh test sets, paired bootstrap,
Holm correction, Sobol indices, Learn-then-Test).

Five results matter most:

1. **Simulator correction.** Our first simulator (grid level set) smeared every erosion front over about 1 mm,
   so buried aromas released 3–4 s early. The 3D solver exposed it (E24). We replaced it with an exact solver
   (E29), validated against the 3D solver to 1–2%, and recomputed the project (E30, E30b). Optimised capsules
   are 1.5–2× better than the old numbers said; old designs score up to 3.6× worse under exact physics.
2. **Five coats at 0.3 mm suffice; thicker coats are expensive.** The loss knee is at 4–5 coats. Up to
   0.3 mm minimum thickness there is no cost (dip coating = panning); moulding at 1.2 mm costs 3.5–6×.
3. **One capsule cannot fit every mouth.** Across 256 fresh simulated eaters the best single capsule passes
   for 30% [25–34]. A 3×2 size chart of variants reaches 42%. No pass rate can be certified with the
   calibration data available (E26, E30b).
4. **Cracks matter for some timelines.** A crack at the bite triples the expected loss of the burst and
   alternating optima. Fracture-robust coats recover 30–65% of it. The sequential capsule is nearly immune
   (+18%) because its buried lavender sits in slow isomalt.
5. **3D geometry does not beat more coats.** Printable pockets and channels match but do not beat a concentric
   capsule with 8 coats. A 3D design must be optimised as the printer will build it.

## 1. Problem and targets

- **Capsule:** sphere, R = 6 mm; K coats from the surface inwards, the last fills the centre. Each coat is one
  material and carries a share of each aroma's total dose (2 mg lime, 2 mg lavender per capsule).
- **Targets** (`sim/targets/*.json`): four sketched timelines for lime and lavender: *sequential*, *lavender
  first*, *burst then sustain*, *alternating*.
- **Scores:** the loss compares cumulative (normalised) and instantaneous curves (`optimize.curve_loss`; lower
  is better). f2 is the FDA dissolution-similarity metric on cumulative release every 5 s, ≥ 50 = similar.
  Onset is the time at 10% of an aroma's peak.
- **Proposal criteria** (E25): correct order, onsets within 3 s of target, peaks within 3 s.

## 2. Physics and solvers

**Model.** Saliva erodes the capsule from the outside in. In material j the front moves at
v_j(t) = v_j (1 + (c_j − 1) σ((t − t_bite)/w)): a sucking speed (literature: isomalt 0.005, gelatin 0.08,
cocoa butter 0.015 mm/s), multiplied by a chew factor after the bite (10×, 1.25×, 2.5×). A coat releases its
dose in proportion to its eroded volume. Cocoa butter retains part of each aroma (κ: lime 0.2, lavender
0.67). Mouth air is one well-mixed volume with clearance λ = 0.2 /s.

**Exact solver (E29, `sim/shell_exact.py`).** For concentric coats the front's arrival time is closed form:
W_j(t), the integral of the speed factor, is a softplus, so coat crossing times come from a monotone inverse
(bisection). Eroded volume is R³ − (R − d)³. Clearance is integrated exactly per sub-step. One design takes
about 1.5 ms; 256 eaters take 0.12 s (vmap). The page's simulator (`walkthrough/capsule-sim.js`) is a port
that matches it to 2×10⁻⁶ of the peak.

**3D voxel solver (E24, `sim/aroma3d.py`; E31, `sim/e31_core.py`).** Godunov eikonal solver in warped clocks
(each material has its own speed), for arbitrary voxel designs and planar cracks at the bite. Checks: released
fraction within 0.0035 of the closed form at dx 0.1 with first-order convergence. Against an independent 2D
eikonal code, max difference 0.0014 and onsets within 0.19 s. Against the exact solver: sequential 0.0222 vs
0.0220, lavender first 0.0329 vs 0.0333, burst 0.0393 vs 0.0392, alternating 0.0233 vs 0.0234.

**The correction (E24, E29).** The original simulator (`aroma_sim`, JAX level set on a 0.15 mm grid) has
first-order numerical diffusion of the front. A buried layer released over ±5 s instead of ±0.5 s, and its
loss error was about 10× that of the 3D solver at the same grid. Rankings were affected: within a target, the
Kendall τ between grid and converged losses ranged from 0.14 to −0.93. Every number from E1 to E28 was
therefore provisional. The jobs that were running on the old solver were allowed to finish and are recorded
as "old solver"; the headline experiments were recomputed exactly (E30, E30b).

## 3. Design method

**Input → output.** Target curves → design vector x ∈ [0,1]^(K−1+3K) → coat depths (softmax map, every coat
≥ t_min) and materials (argmax) → exact unit responses G (one per coat and aroma) → exact convex QP for the
doses (each aroma's total fixed) → loss → CMA-ES updates x. One evaluation takes about 4 ms. A run uses
3,500 designs; each setting is run with 10 seeds and the best is kept (`sim/exact_bl.py`).

**Why bilevel.** Geometry and materials are discrete and multimodal, so a global evolution strategy searches
them. For fixed geometry the doses enter linearly, so their optimum is a convex QP: exact, fast and
reproducible. E3 (old solver) found this split better than voxel gradient descent, random search, Bayesian
optimisation and an LLM-in-the-loop baseline.

## 4. Results on the exact solver

### 4.1 Coats and resolution (E30; `sim/runs/v2/figs/e30_core.png`)

![E30 core](sim/runs/v2/figs/e30_core.png)

*Left: best (solid) and median (dotted) loss of 10 seeds against the number of coats, t_min 0.3 mm. Right:
best loss against the minimum coat thickness (8 coats; 6 at 0.8 mm and 4 at 1.2 mm, because more do not fit).*

| K | sequential | lavender first | burst then sustain | alternating |
|---|---|---|---|---|
| 2 | 0.066 | 0.056 | 0.101 | 0.103 |
| 3 | 0.037 | 0.042 | 0.048 | 0.044 |
| 4 | 0.019 | 0.010 | 0.035 | 0.028 |
| 5 | 0.014 | 0.009 | 0.022 | 0.020 |
| 6 | 0.013 | 0.009 | 0.021 | 0.015 |
| 8 | 0.013 | 0.009 | 0.020 | 0.014 |

| t_min (mm) | 0.1 | 0.2 | 0.3 | 0.5 | 0.8 | 1.2 |
|---|---|---|---|---|---|---|
| sequential | 0.013 | 0.013 | 0.013 | 0.020 | 0.047 | 0.072 |
| lavender first | 0.009 | 0.009 | 0.009 | 0.010 | 0.023 | 0.055 |
| burst then sustain | 0.017 | 0.018 | 0.020 | 0.032 | 0.056 | 0.080 |
| alternating | 0.013 | 0.014 | 0.014 | 0.015 | 0.033 | 0.046 |

- **H3, knee at 4–5 coats: holds.**
- **H2, loss doubles per process step: holds only above 0.3 mm.** Below that the loss is flat. The old
  solver's rise from 0.1 to 0.3 mm was front smear, which hurts thin coats most.
- **Graded doses within a coat** help by 7–38% (alternating 0.020 → 0.013). They are logged, but the
  deliverables keep uniform doses, which a dip bath can make.
- **Seeds:** from K 5 up, 10 seeds agree within 0.002. At K 3–4 single runs can land in worse basins.
- **Correction during the run:** the first coarse-resolution runs used 8 coats at 0.8 and 1.2 mm, which do not
  fit, so coats got thinner than allowed and the cost of fabricability looked like zero. The 80 runs were
  discarded, the code now refuses infeasible settings, and the runs were redone.

### 4.2 The recipes (`sim/runs/v2/recipes_exact/`)

| Recipe (5 coats, surface → core; mm, material, aroma) | Loss | f2 lime / lav | Onsets (s) | Peaks (s) |
|---|---|---|---|---|
| **Sequential:** 0.34 gelatin+lime · 0.44 isomalt (5% lav) · 0.38 isomalt+lav · 4.34 isomalt · core gelatin | 0.0137 | 57 / 75 | 1.0 / 12.7 | 4 / 20 |
| **Lavender first:** 0.45 gelatin+lav · 0.84 gelatin · 0.49 gelatin (22% lime) · 0.85 gelatin (77% lime) · core cocoa butter | 0.0094 | 82 / 60 | 14.3 / 1.0 | 26 / 5 |
| **Burst then sustain:** 0.31 gelatin+lime · 0.36 cocoa butter · 1.46 isomalt+lav · 3.41 gelatin · core isomalt | 0.0216 | **46** / 89 | 1.0 / 13.6 | 4 / 26 |
| **Alternating:** 0.51 gelatin (54% lime) · 1.09 gelatin · 0.45 gelatin+lav · 0.90 gelatin · core gelatin (46% lime) | 0.0201 | 61 / 67 | 1.0 / 16.5 | 6 / 21 |

Burst then sustain fails f2 for lime: no available material dissolves fast enough for a sharp burst.
Physical bound (E17): lime f2 ≤ 47.4 with these materials. Every 3D design stays under it as well (E31).

### 4.3 Proposal checkup (E25 → E30; `sim/runs/v2/figs/e30_timing_map.png`)

| Design (sequential) | Loss | f2 | Order | Onsets ±3 s | Peaks ±3 s |
|---|---|---|---|---|---|
| Mixed matrix (one coat, best material) | 0.211 | 22 / 41 | no | no | no |
| Coated particle (hand grid) | 0.110 | 38 / 35 | yes | yes | no |
| Trial and error (best of 20 random 4-layer designs, 5 seeds) | 0.64–0.94 | 3–18 / 5–71 | mixed | no | no |
| Old recipe under exact physics | 0.022 | 55 / 71 | yes | yes | yes |
| **New exact recipe** | **0.0137** | **57 / 75** | yes | yes | yes |

Under ±10% changes of every rate, one at a time, all timing criteria hold; the minimum f2 is 53.2. In random
search, 0 of 2,000 proposal-style 4-layer designs and 1 of 2,000 5-coat designs hit both timing windows.
**H8, the proposal's criteria are met: holds,** more strongly than on the old solver.

### 4.4 Eaters (E30b; `sim/runs/v2/figs/e30_sizechart.png`, `e30_old_vs_exact.png`, `e30_sobol.png`)

Eaters are drawn log-uniformly over literature ranges for each rate (e.g. gelatin speed 0.05–0.15 mm/s, bite
at 1.5–6 s, clearance 0.1–0.5 /s). Training and test eaters are separate. The test set has 256 fresh eaters
with 10% log-normal measurement noise. Differences are paired bootstrap 95% intervals.

| Claim | Old solver | Exact | Survives |
|---|---|---|---|
| Best single capsule, pass share | 23% | 30% [25–34] | yes (H4) |
| Robust vs nominal objective, pass share | not significant (alt −14*) | −4 to −13* on all 4 | sharper |
| 3 variants − 1, pass (seq / lav / alt) | +8* / +9* / +13* | +14* / +9* / +11* | yes (H6) |
| 3 variants − 1, 90th-percentile loss | −0.015 / −0.032* / −0.016* | −0.064* / −0.078* / −0.068* | stronger |
| 3×2 chart, pass | 38 / 39 / 26% | 42 / 41 / 30% | yes |
| Learned bands + standard beat 4 equal bands | yes (seq, alt) | no | **no** |
| One robust variant beats the 5-coat recipe (seq) | +8* | −1 | **no** |
| Top rate in the Sobol analysis | gelatin speed | gelatin speed (lav, alt); isomalt chew (seq) | partly |
| Targeted measurements beat random (Holm p) | 0.033 / 0.008 | 0.053 / 0.008 | lav only |
| Certify a pass rate ≥ 50% | serves ≤ 0.4% | serves ≤ 1% | yes (negative) |

\* 95% interval excludes 0.

New finding: the 10 sequential seeds tie at the nominal eater (within 0.0002) but use different materials for
the inert spacer coats. The spacer decides which eater rate dominates (isomalt chew factor in 24 of 40
seed-target cases). The nominal loss cannot see it, so the spacer material is a free robustness lever: a
tie-break by robustness over training eaters should be added to the recipe rule.

### 4.5 Cracks and 3D design (E31; `sim/runs/v2/figs/e31_robust.png`, `e31_3d.png`)

Bite fracture: planar cracks open at the bite (indentation mechanics after Agrawal & Lucas 2003). The crack-count
distribution P(0..3) = 25/35/25/15% is an assumption, so results are also given per crack count.

| Recipe | Intact | Cracked, exact optimum | Cracked, robust design | Robust pass share |
|---|---|---|---|---|
| Sequential | 0.0140 | 0.0166 | 0.0153 | 100% |
| Lavender first | 0.0093 | 0.0432 | 0.0152 | 98% |
| Alternating | 0.0200 | 0.0720 | 0.0415 | 60% |
| Burst then sustain | 0.0210 | 0.0721 | 0.0491 | 0% |

*Expected loss over held-out crack scenarios, dx 0.1 mm.*

- Robust designs move the late aroma into thick, slow layers, so a crack face exposes little of it. They cost
  0.010–0.014 nominal loss, slightly above the pre-registered 0.01 limit (H3 fails on that clause).
- **The crack model decides the design.** If only brittle isomalt cracks, the best design avoids isomalt
  altogether, and that design is the worst if every material cracks. A fracture test on printed coupons has to
  choose.
- Eater variability (loss spread about 0.1) is larger than the crack effect (about 0.05). A joint objective
  over eaters and cracks is the next step.
- **Non-axisymmetric designs (E31b):** pockets and channels act only as extra dose regions. Alternating scores
  0.0145 against 0.0144 for the best concentric design with up to 8 coats; other targets gain nothing. Under
  fracture they beat the robust concentric design by only 1–3%.
- **Printing a 3D design (E31c):** a fine-grid design sliced at 0.4 × 0.3 mm loses +0.052. Optimising the
  as-printed object instead brings the printed design within 0.0011 of the exact optimum. A raster slicer
  writes G-code and ink tables. The printed alternating design needs 242 mg/g lime in its pockets, too
  concentrated to print as is.

## 5. Fabrication (E7, E33; `sim/runs/v2/printkit/`, `sim/runs/v2/figs/e33_printkit.png`)

![Print kit](sim/runs/v2/figs/e33_printkit.png)

*Top: the two halves of a direct-print mould (pins, needle hole, standoffs; sprue, funnel, vent), a silicone
master, and a section with the previous stage centred in the cavity. Bottom: 4× cut-away teaching models of
the four recipes.*

- **Inside-out build:** core, then each coat cast in its own two-part spherical mould around the previous
  part. The mould has registration pins, a sprue with funnel, an air vent, a needle hole and three posts in
  each half, which centre the part and hold it down against buoyancy.
- **Food safety:** printed plastic is porous, so it is not used in contact with food. The kit's main route is
  printed masters → food-grade platinum silicone moulds, rated for 150 °C on isomalt stages. Directly printed
  moulds are for tests only (PLA and PETG cannot take isomalt).
- **Checks:** 154/154 meshes are watertight, manifold and print without supports. All 20 cavities are within
  1.5% of the intended volume (0.3% without the posts).
- **Findings:** only 4 of 16 coats are thick enough to cast (≥ 1 mm). 8 are under 0.5 mm and should be
  dip-coated, with the mould as a go/no-go gauge. Pouring isomalt at about 125 °C onto gelatin or cocoa butter
  melts the part's surface; the kit offers isomalt cups joined around the part instead.
- **Tolerance:** onsets stay within 1 s for coat-boundary errors of 25 µm to more than 0.3 mm, tightest next to
  the inner aroma coat. f2 is more sensitive: 25–50 µm costs about 5 points. Measured f2 should be expected
  below the design value even when onsets are right.
- **Assumptions,** marked in every build sheet: shrinkage allowances (gelatin 0.3%, isomalt 0.3%, cocoa butter
  2% after Lovegren & Feuge 1965) and set times. The gelatin density of 1.25 g/cm³ is probably 15–20% high
  for a hydrated gel.

## 6. Lab predictions (pre-registered; `sim/runs/v2/e30/lab_predictions_exact.json`, `docs/LAB_PROTOCOL.md`)

For the sequential capsule at literature rates: lime onset 1.0 s, lavender onset 12.7 s, peaks 4 and 20 s.
Across 256 simulated eaters the lavender onset spans p10–p90 of 8.2–26.8 s (median 13.3 s), and the lavender peak 12–41 s. Gelatin speed is the least
certain rate, so predictions are also given at ±25%. The protocol measures the three dissolution speeds on
coupons first. If measured onsets fall far outside these ranges, the material rates are wrong, not the design
method, and the recipes should be re-optimised with the measured rates (about 10 minutes of compute).

## 7. Improvements investigated (E32)

*In progress: gradient polishing and global-optimality checks against CMA-ES, manufacturing-tolerance-aware
design, and robustness with large eater sets. Results and verdicts will be added here and to EXPERIMENTS.md;
hypotheses are pre-registered in `sim/runs/v2/e32/PREREG.md`.*

## 8. Old-solver experiments recorded for completeness

Run on `aroma_sim` before the correction, and recorded as old-solver results: E3 (search-method benchmark,
including BO), E16 (optimality check), E18/E19, E6b (seed spread), E27 (the bite as a control input: +3–16
points of pass share, partly a smear artefact until rerun exactly), E28 (shared core with personalised outer
coats). Their conclusions are not used for the deliverables unless E30 confirms them.

## 9. Limitations

- **Rates are from the literature,** not our measurements. The design method is calibrated, the capsule is
  not. One lab calibration pins them down.
- **The model is simple:** uniform erosion, a single mouth-air compartment, no diffusion inside a coat.
  E23 added two missing mechanisms. Saliva flow that rises after the bite is absorbed by calibrating a
  constant clearance (design ranking τ 0.96–0.98). Gelatin swelling is **not** fully absorbed (τ 0.60–0.90),
  so it is a real model-form risk. The lab protocol measures gelatin speed in two time windows to detect it.
- **The crack-count distribution is assumed.**
- **f2 is a proxy for perception.** E12 tested a perception-weighted objective.
- **The eater population** is a log-uniform box over literature ranges, not a measured population.

## 10. Next steps

1. Coupon tests of the three dissolution speeds and of fracture (which materials crack), then re-optimise.
2. Build the sequential capsule with silicone moulds from the kit, and test the onset predictions.
3. Recipe rule with a robustness tie-break (spacer material), and a joint eater + crack objective.
4. Print-aware 3D optimisation at dx 0.05, and print 8 coats against the 3D alternating design.
5. A faster-dissolving lime carrier (e.g. a porous or pre-wetted outer coat) is the only route to a true
   burst, under the E17 bound.

## Reproduce

```bash
cd sim; export JAX_PLATFORMS=cpu; PY=/path/to/env/bin/python
$PY e30_run.py sequential 5 8 0.3 1 3500     # one cmaes_bl run on the exact solver (target K seed t_min nsub budget)
$PY e30_core_analyse.py                       # E4/E6 tables, recipes_exact
$PY e30_checkup.py                            # proposal checkup, lab predictions
$PY e33_printkit.py                           # print kit from recipes_exact
$PY export_walkthrough_data.py                # data for walkthrough/
```
