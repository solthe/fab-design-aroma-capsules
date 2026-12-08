# E32. Improvements on the exact solver (note and ready-to-paste EXPERIMENTS.md text)

Author: E32 agent, 2026-12-08. Branch sim-v2. Nothing committed, no existing file edited.
New files:
- code: `sim/e32_lib.py`, `e32_check.py`, `e32_gap.py`, `e32_recipes_k4.py`, `e32_tol.py`, `e32_palette.py`,
  `e32_bigS.py`, `e32_analyse.py`, `e32_anim.py`
- runs: `runs/v2/e32/` (`PREREG.md`, `check_*.json`, `gap/`, `recipes_K4/`, `tol/`, `tol_eval.json`, `pal/`,
  `pal_grad.json`, `bigS/`, `summary.json`, `tables_*.md`, `logs/`, job lists and `run_queue.sh`)
- figures: `runs/v2/figs/e32_gap.png`, `e32_tolerance.png`, `e32_palette.png`, `e32_burst_aerated.png`,
  `e32_bigS.png`
- animations: `runs/v2/anim/e32_recipe_K4_sequential.gif`, `e32_burst_aerated.gif`

## What I chose to test, and why

The exact solver makes four things cheap. They are ranked by what a computational-fabrication reader would
care about:
1. **Is the optimiser finished?** (E32a) All 3^K material sequences, each polished with exact gradients. This
   asks whether CMA-ES leaves loss on the table, and whether fewer coats (fewer dips) would do.
2. **Can the recipes actually be built?** (E32b) Dip coating gives 10-20% thickness variation. No earlier
   experiment modelled the process error.
3. **Would a new material help?** (E32c) Aerated gelatin, a buildable "fast" coat for the burst target, and a
   hypothetical isomalt/gelatin blend.
4. **Was "robustness cannot replace information" (E5, E9, E20) a small-sample artefact?** (E32d) Robust design
   with 512 training eaters instead of 8-16.

Not run, and why:
- Fisher-information calibration overlaps E19, which designs the calibration sweet.
- The TDS objective was proposed before and needs a perception panel to validate.
- Interval branch-and-bound was replaced by a dense grid for K <= 3. A rigorous bound on this piecewise-smooth
  loss would take much longer to build than it is worth.

All hypotheses and pass/fail targets were written in `runs/v2/e32/PREREG.md` before the main runs. One tiny
test result was seen before registration and is disclosed there.

**Verification** (`e32_check.py`). `e32_lib.resp` is a copy of `shell_exact.responses_r` with two changes:
- an implicit-function JVP for the bisection-inverted bite clock (the original has no usable gradient);
- the radius R as an input.

The forward pass is identical: max relative difference 0.0 on the 4 recipes and on 50 random designs and eaters.
Gradients with respect to thicknesses, R, the six material rates, clearance and bite time match central finite
differences to 6e-10 in float64. The explicit-matrix dose QP reproduces the stored recipe losses to 1e-7.

---

## Ready-to-paste EXPERIMENTS.md text

## E32. Improvements on the exact solver (`e32_*.py`, `runs/v2/e32/`, pre-registration `runs/v2/e32/PREREG.md`)

Four questions that the exact solver makes cheap. Each was pre-registered with a pass/fail target. Common
settings:
- t_min 0.3 mm (dip coating), nominal eater `lit_fast()`;
- fresh eaters `RB.sample_cfgs(256, 2027)`, the E20/E30 test set, so comparisons with E30 are paired;
- pass = f2 >= 50 for both aromas, all points.

`e32_lib.py` is a differentiable copy of `shell_exact`:
- the bite clock is inverted by bisection, so it gets an implicit-function derivative;
- the radius and every material rate are inputs.

Its forward pass is identical to `shell_exact` (max difference 0.0). Its gradients match finite differences to
6e-10.

### E32a. Is CMA-ES finished? Exhaustive enumeration with exact gradients (`e32_gap.py`)
**Hypotheses.**
- H-a1: the best of the 10 E30 cmaes_bl seeds is within 2% of the global optimum for K = 3-6.
- H-a2: a gradient polish of each single run lowers the K = 5 median by at least 5% on at least 2 targets.

**Method.** For every material sequence (3^K, so 9 to 729):
1. score 64 Sobol starts of the thickness logits;
2. polish the best 6 starts (top 20% of sequences) or 2 starts (the rest) with L-BFGS-B, using exact gradients.

The doses come from the exact QP; Danskin's theorem gives the gradient of the QP value. For K <= 3 a dense
thickness grid (0.01 or 0.04 mm) checks the polish independently. Baseline: the 10 E30 seeds (3500 designs each),
re-scored with the same QP, and the same 10 designs polished. Cost: 0.5-40 min per (target, K) on 1 core.

| target | K = 2 | K = 3 | K = 4 | K = 5 | K = 6 |
|---|---|---|---|---|---|
| sequential: optimum / CMA-ES best of 10 | 0.0586 / 0.0662 | 0.0361 / 0.0369 | **0.0137 / 0.0187** | 0.0137 / 0.0137 | 0.0135 / 0.0135 |
| lavender first | 0.0562 / 0.0562 | 0.0410 / 0.0421 | 0.0095 / 0.0098 | 0.0092 / 0.0094 | 0.0091 / 0.0091 |
| burst | 0.1015 / 0.1015 | **0.0350 / 0.0481** | **0.0213 / 0.0347** | 0.0205 / 0.0216 | 0.0204 / 0.0208 |
| alternating | 0.1027 / 0.1027 | 0.0443 / 0.0444 | 0.0277 / 0.0278 | 0.0202 / 0.0201 | 0.0145 / 0.0147 |

The dense grids agree with the polished optimum to within 0.0005 for every K <= 3 cell.

**H-a1 fails.** CMA-ES is 13-63% above the optimum in 4 cells (sequential K 2 and 4, burst K 3 and 4), and 2-5% in 4
more. The cause is not the search but the parametrisation. `exact_bl` maps x in [0,1] to logits in [-3, 3]. When
the core is thick and K is small, no coat can then be thinner than about 0.55 mm. The optima need logits of -4.6
to -9: a 0.30-0.34 mm lime coat on a 4-5 mm core.

**H-a2 fails.** The gradient polish moves the K = 5 median by 0.2-2.8% on 3 targets and by 13% on burst. It does
rescue bad seeds: alternating K = 6, median 0.0215 -> 0.0148.

At K >= 5 cmaes_bl is within 0.1-5% of the optimum, so E30's K = 5 recipes stand. The enumeration is not a
certificate: on alternating K = 5 it ends 0.5% above CMA-ES.

**The consequence is a fabrication gain: the knee is at 4 coats, not 5.**

| target | 4-coat (`recipes_K4/`) loss, f2 | 5-coat E30 recipe loss, f2 | 256 eaters pass, K4 vs K5 (paired diff [95% CI]) |
|---|---|---|---|
| sequential | 0.0137, 57 / 75 | 0.0137, 57 / 75 | 25.0 vs 22.7% (+2.3 [-3.9, +9.0]) |
| lavender first | 0.0095, 83 / 61 | 0.0094, 82 / 60 | 18.0 vs 19.9% (-2.0 [-8.6, +4.7]) |
| burst | 0.0213, 46 / 89 | 0.0216, 46 / 89 | 16.4 vs 16.4% (0.0 [-1.6, +1.6]) |
| alternating | 0.0277, 54 / 65 | 0.0201, 61 / 67 | 12.5 vs 21.1% (-8.6 [-14.5, -2.7]) |

On three targets one dip fewer gives the same curve and the same eater pass share; alternating still needs 5.
The 4-coat sequential recipe, outside in:
1. 0.34 mm gelatin with all the lime;
2. 0.86 mm blank gelatin delay (4% of the lavender);
3. 0.38 mm isomalt with 96% of the lavender;
4. a 4.4 mm gelatin core.

This is E30's 5-coat design with the two inner coats merged.

Fix for the pipeline: widen the logit box (for example (x - 0.5) x 18) or parametrise the thicknesses directly. E6/E30
K <= 4 entries are pessimistic.

Figures:
- `figs/e32_gap.png`: loss against K per target. Look at K = 4 for sequential and burst, where the enumerated
  optimum (blue) drops to the K = 5 level and CMA-ES (orange) does not.
- `anim/e32_recipe_K4_sequential.gif`: the 5-coat and 4-coat recipes dissolving side by side. Their curves overlap.

### E32b. Manufacturing tolerance: coat-thickness errors (`e32_tol.py`)
**Error model.**
- The moulded core has a radius CV of 2%.
- Each dipped coat has an independent log-normal thickness error with CV s.
- The outer radius follows from the build.

Two dose modes:
- **dip bath** (aroma dissolved in the coating bath): a coat's dose scales with its real volume; this is the
  natural dip-coating route;
- **metered** (aroma weighed or sprayed per coat): doses stay nominal.

Each condition uses 4096 thickness draws at the nominal eater. The tolerance-aware design is CMA-ES (budget 3500,
5 seeds) on the mean loss over 64 fixed draws at s = 0.15, with doses from the exact QP over those draws. Its
baseline is the same code with s = 0.

| target | recipe loss at s = 0 / 0.15 dip bath / 0.15 metered | P(pass), nominal eater: s = 0 / 0.05 / 0.15 dip bath / 0.15 metered | 256 eaters pass: no error / s = 0.15 dip bath [paired diff] / s = 0.15 metered |
|---|---|---|---|
| sequential | 0.014 / 0.156 / 0.021 | 100 / 50 / 8 / 94% | 22.7 / 3.5% [-19.1, CI -24 to -14] / 21.9% |
| lavender first | 0.009 / 0.057 / 0.017 | 100 / 77 / 21 / 95% | 19.9 / 3.5% [-16.4] / 18.0% |
| burst | 0.022 / 0.135 / 0.036 | 0 / 0 / 0 / 0% | 16.4 / 2.0% [-14.5] / 16.4% |
| alternating | 0.020 / 0.056 / 0.032 | 100 / 87 / 25 / 82% | 21.1 / 5.5% [-15.6] / 18.0% |

- **H-b1 fails, and badly.** At 15% thickness CV the dip-bath recipes keep only 8-25% pass probability even at the
  typical eater, and 5% CV already halves it on sequential.
- The damage is almost all **dose** error, not timing error:
  - with metered doses the loss rises only 1.3-1.8x and the pass probability stays 82-95%;
  - f2 normalises by the target's total, so a coat 15% too thick that carries 15% too much aroma fails f2 by
    itself.
- **H-b3 fails for the dip bath** (-15 to -19 points of eater pass share, all CIs exclude 0) and **holds with metered
  doses** (0 to -3 points).
- **H-b2 fails.** The tolerance-aware designs make different choices:
  - all-gelatin coats, with no slow isomalt timers (a timer turns a thickness error into a time error,
    dt = dh / v);
  - lavender spread over 3 coats, so the dose errors average out.
  - Their mean loss at s = 0.15 falls by 63% (sequential), 16%, 49% and 8%, but their nominal loss rises by 19-71%
    (limit 15%), and the eater pass share does not improve.

**Fabrication reading.** Load aroma by metered mass (pipette or spray per coat, or weigh after each dip and set
the next bath's concentration). Do not load it by bath concentration. This matters more than any design change
tested. The lab protocol (`docs/LAB_PROTOCOL.md`, stage C) should record the mass of every coat.

Figure: `figs/e32_tolerance.png`.
- Top row: mean loss against thickness CV.
- Bottom row: pass probability.
- Look at the dotted (metered) line staying near 90-100% while the dip-bath lines collapse.

### E32c. The material palette: aerated gelatin and blends (`e32_palette.py`)
**Materials.**
- Aerated (whipped, marshmallow-type) gelatin with void fraction E: front speed v_gel / (1 - E). The same solid
  mass flux per area meets less solid per volume; this is a closed-cell lower bound and a hypothesis to measure.
  The speed scales with each eater's v_gel.
- A hypothetical isomalt/gelatin blend: continuous fraction phi, log-interpolated speed and chew factor. No measured
  blend speeds were found.

Settings: K 5, budget 3500, 5 seeds per palette. Sanity check: the base palette reproduces E30 to within 3%
(0.0137 / 0.0097 / 0.0216 / 0.0201).

| target | base (E30) | + aerated x1.5 | x2 | x3 | + blend (hyp.) | 256 eaters pass, aerated vs base (paired, points) |
|---|---|---|---|---|---|---|
| sequential | 0.0137 | 0.0136 | 0.0138 | 0.0134 | 0.0138 | n.s. |
| lavender first | 0.0097 | 0.0092 | 0.0093 | 0.0092 | 0.0094 | n.s. |
| burst (lime f2 of best) | 0.0216 (46) | 0.0188 (48) | 0.0182 (48.5) | **0.0173 (51)** | 0.0216 (46) | x1.5 +4.7 [-0.8, +10.2]; x2 +1.6; x3 -1.6 (all n.s.) |
| alternating | 0.0201 | **0.0148** | 0.0151 | 0.0153 | 0.0203 | x1.5 -1.2 (n.s.); x3 -9.8 [-15.6, -3.9] |

**H-c1 fails.** With x2 aerated gelatin (E = 0.5) the best burst design reaches lime f2 48.5. Two of 5 seeds pass,
but not the best one.
- With x3 (E = 0.67, beyond the pre-registered limit) all 5 seeds pass at the nominal eater: the first burst coat
  design that passes on the exact solver.
- The eater pass share does not rise (+1.6 n.s. at x2, -1.6 at x3).
- The lime peak is still capped near 0.8 of the target's 1.37 by mouth clearance, as E17's bound predicts.

**H-c2 fails.** Only alternating gains more than 10% (-26% at x1.5); sequential and lavender first gain 1-5%.

**H-c3 fails.** The blend gains nothing (0 to +3%): with doses free, a continuous speed adds little over choosing
thicknesses.

Reading: a faster material sharpens nominal pulses but cannot beat clearance or eater variability.

Figures:
- `figs/e32_palette.png`: loss per palette; a green dot means the best seed passes f2.
- `figs/e32_burst_aerated.png`: lime curves and cross-sections. The aerated lime coat is 0.48 mm and releases
  faster than 0.30 mm of plain gelatin.
- `anim/e32_burst_aerated.gif`.

### E32d. Robust single capsule with many training eaters (`e32_bigS.py`)
E30's E9 pipeline (K 6, budget 1500, exact responses) with S in {8, 64, 512} nested training eaters, kinds
lossrobust and f2pass, 3 seeds. Tested on the 256 E20 eaters and 2048 new ones.

Mean over 3 seeds; pass = f2 >= 50 on both aromas. (Completed by the main session from `runs/v2/e32/tables_bigS.md` after the E32 agent was stopped by a session restart; verdicts against `PREREG.md` as registered.)

| target | kind | S | train pass | test256 pass [seed range] | test2048 pass | train - test2048 | test256 median loss | nominal loss |
|---|---|---|---|---|---|---|---|---|
| sequential | lossrobust | 8 | 45.8% | 21.5% [17.6-24.6] | 20.3% | +25.5 | 0.065 | 0.054 |
| sequential | lossrobust | 64 | 25.0% | 20.7% [19.1-23.0] | 21.7% | +3.3 | 0.063 | 0.019 |
| sequential | lossrobust | 512 | 19.5% | 19.5% [19.5-19.5] | 19.1% | +0.4 | 0.062 | 0.021 |
| sequential | f2pass | 8 | 37.5% | 21.6% [12.9-26.6] | 20.8% | +16.7 | 0.071 | 0.040 |
| sequential | f2pass | 64 | 30.7% | 21.6% [21.1-22.3] | 22.2% | +8.5 | 0.066 | 0.022 |
| sequential | f2pass | 512 | 25.5% | 26.6% [26.2-27.0] | 20.9% | +4.5 | 0.057 | 0.025 |
| lavender_first | lossrobust | 8 | 45.8% | 17.7% [11.3-22.7] | 16.7% | +29.1 | 0.076 | 0.065 |
| lavender_first | lossrobust | 64 | 28.6% | 23.8% [19.9-29.7] | 20.8% | +7.9 | 0.066 | 0.026 |
| lavender_first | lossrobust | 512 | 25.7% | 27.5% [27.3-27.7] | 22.6% | +3.1 | 0.059 | 0.026 |
| lavender_first | f2pass | 8 | 41.7% | 19.3% [16.8-22.7] | 16.8% | +24.8 | 0.077 | 0.037 |
| lavender_first | f2pass | 64 | 31.2% | 22.0% [18.8-27.3] | 19.9% | +11.4 | 0.073 | 0.021 |
| lavender_first | f2pass | 512 | 26.8% | 27.1% [26.2-28.5] | 21.7% | +5.0 | 0.064 | 0.024 |
| alternating | lossrobust | 8 | 41.7% | 13.2% [0.0-22.7] | 11.0% | +30.6 | 0.101 | 0.093 |
| alternating | lossrobust | 64 | 10.4% | 7.0% [0.8-11.7] | 6.3% | +4.1 | 0.087 | 0.042 |
| alternating | lossrobust | 512 | 9.6% | 11.2% [10.5-11.7] | 8.3% | +1.3 | 0.077 | 0.040 |
| alternating | f2pass | 8 | 33.3% | 8.1% [0.0-15.6] | 7.6% | +25.7 | 0.098 | 0.070 |
| alternating | f2pass | 64 | 13.5% | 7.3% [3.9-9.4] | 9.2% | +4.4 | 0.094 | 0.039 |
| alternating | f2pass | 512 | 7.7% | 6.8% [6.6-7.0] | 5.4% | +2.3 | 0.080 | 0.042 |

- **H-d1 passes.** The f2pass train-minus-test2048 gap falls from 16.7 / 24.8 / 25.7 points at S = 8 to
  4.5 / 5.0 / 2.3 at S = 512 (mean 22.4 -> 3.9, a fall of 18.5 >= 10). With 8 training eaters, robust design
  overfits: its training pass share is fiction.
- **H-d2 fails.** At S = 512 the best kind reaches 26.6 / 27.5 / 11.2% on the 256 test eaters, against the best
  E30 single designs at 30 / 27 / 18%: +0.5 points at best (lavender first), worse elsewhere.
- **H-d3 fails.** No target reaches the E30 3-variant chart (35 / 33 / 22%).
- Reading: more training eaters make the training estimate honest (train and test converge) but do not make
  one capsule fit more mouths. Test pass shares stay flat at about 20% (seq, lav) and below 10% (alt) as S
  grows 64-fold. The limit is the eater spread itself, not the sample size; only information (a size chart)
  moves it. The K 6 / budget 1500 pipeline also scores worse than the K 5 nominal recipes, so the robust
  objective spends accuracy without buying coverage.

Figure: `figs/e32_bigS.png`: pass share against S on training (dashed) and on 2048 fresh eaters (solid), with
the E30 single, 3-variant and 3x2 chart levels. Look at the two lines converging without rising.

### What E32 changes
- Use **4 coats** for sequential, lavender first and burst. Widen the cmaes_bl logit box: the E6/E30 knee at 5
  was a parametrisation artefact.
- **Meter the aroma per coat.** Bath-concentration dosing with 10-20% dip-coat variation destroys the pass rate
  (100% -> 8-25% at the typical eater). This is the largest fabrication risk found so far, and it is cheap to
  avoid.
- New materials do not move the eater pass share. An aerated-gelatin lime coat (x3 speed) is the only coat
  design found that passes burst at the nominal eater; it is worth one lab test of whipped-gelatin dissolution.
- **Robust design does not replace the size chart,** even with 512 training eaters (E32d). Keep the 3x2 chart as the product for spread-out eaters; use many eaters only to make pass-share estimates honest.

---

## Ranked next steps
1. **Lab: metered vs bath dosing.** Weigh every coat (a 15% thickness error is a 15% mass change) and dose the
   aroma by pipette. This is a zero-cost protocol change with the largest simulated effect (E32b). Add it to
   `LAB_PROTOCOL.md` stage C.
2. **Re-run cmaes_bl with a wider logit box** (or direct thicknesses) for every K <= 4 result in E6/E30 and for the
   size-chart variants, whose 6 coats are unaffected but whose smaller variants may not be. Promote the 4-coat
   recipes for sequential, lavender first and burst to the print kit (E33), with one dip fewer.
3. **Closed-loop dip coating (weigh and re-plan).** After each dip, weigh, then re-solve the exact QP for the doses
   of the remaining coats given the measured ones. It is cheap with `e32_lib` and turns E32b into a
   process-control result.
4. **Whipped-gelatin dissolution test** (void fraction 0.5-0.7, 0.3-0.5 mm films) to check the v/(1 - E) speed
   rule. It is the only route found to a burst capsule that passes at the typical eater.
5. **Calibration information with exact gradients** (Fisher matrix of a calibration capsule's headspace curve): now
   one line of `jax.jacfwd`; coordinate with E19.
6. **Joint tolerance + eater robust design with metered doses.** It is cheap, but E32b and E32d suggest the eater,
   not the process, will remain the limit.
