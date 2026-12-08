# E30b note: eaters, robustness and size charts on the exact solver

Scope: E30 steps 3-4 (the eater pipeline), rerun with `shell_exact` in place of `aroma_sim`. Every old
protocol was copied: the same eaters, seeds, bands, budgets and statistics. The only change is the solver.
Old numbers come from E9/E13/E20/E22/E10/E11/E26, computed with `aroma_sim` at dx 0.15. Everything below is
paste-ready for EXPERIMENTS.md.

---

## E30b. Eaters, robustness and size charts on the exact solver (`e30_lib.py`, `e30_robust.py`, `e30_lloyd.py`, `e30_fresh.py`, `e30_analyse.py`, `e30_sobol.py`, `e30_lab.py`, `e30_certify.py`, `e30_figs.py`)

**Why.** E24/E29 found that `aroma_sim` smears the erosion front: buried aromas release 3-4 s early. Every
robust design, size chart and fresh-eater number in E9-E26 was optimised and scored in that smeared
physics. This part re-establishes them with the exact concentric-coat solver.

**Hypotheses** (from E30; pass/fail as originally stated):
- **H4** (E9, E20). No single capsule passes f2 for most eaters (fresh-eater pass share < 50% for every
  single design). Robust objectives do not change that: the robust mean-loss objective lowers the
  median/p90 loss but does not raise the pass share, and the pass-share objective is worse.
- **H6** (E13, E13b, E20, E22).
  - Size charts add pass share: 3 variants beat 1 variant by a significant paired difference on all 3
    targets.
  - 3 x 2 (gelatin speed x clearance) is best: it beats 3 variants significantly on all 3 targets and has
    the highest pass share of any product. With one calibration, learned bands give nothing over equal
    bands (E22).
- **H5** (E10). Gelatin speed and clearance dominate the error (largest bias-corrected first-order
  indices of the log loss).
- **E11.** Targeted measurement (top-k by sensitivity) beats k random measurements from k = 4 on, after
  Holm correction.
- **E26.** With two calibrations no useful pass rate can be certified (certifying >= 50% serves almost
  nobody).

**Design choices and rationale.**
- *Same protocol, new solver.* We want to isolate the effect of the numerical error. So the design vector,
  the depth mapping (`shell_depths`, t_min 0.3), CMA-ES (popsize 32, sigma 0.3, restarts, same rng
  seeding), the dose programs (`chance.make_obj` + `chance.fista`), the training draws
  (`sample_cfgs(8|16, 1000 + seed)`, `band_draws` with rng 1000 seed + 10 B + b + 100 c, the anchor), the
  budgets (1500; 800 for E11) and 6 coats are all unchanged.
- *Multi-eater design.* The unit responses G are `shell_exact.responses_r`, vmapped over the S training
  eaters (S, K, T, 2). The doses are shared across the draws and found by one convex program per aroma,
  as in `robust_shells` / `chance.design_shells`.
- *Three columns per product.* Each product is scored three ways:
  - **old**: old design, old solver (E20);
  - **old design, exact physics**: the frozen E20 design rescored exactly, which shows what the smear did
    to the old claims;
  - **re-optimised exact**: E30b's own design, which shows whether the conclusions hold once designs are
    made for the real physics.
- *"5-coat recipe" product.* Per target, the lowest nominal loss among the 10 seeds of the main session's
  core queue (`runs/v2/e30/core/{t3}_K5_t0.3_n1_s*.json`; chosen seeds: seq 8, lav 7, burst 2, alt 2).
- *Test.* E20's 256 fresh eaters (`sample_cfgs(256, 2027)`), with calibration noise seeds 2055/2056 (10%
  log-normal) and the same band assignment. f2 is computed two ways: all points, and the FDA rule.
  Statistics are `e20_analyse.py`'s: per-seed median/p90 averaged over 3 seeds, pass shares pooled,
  bootstrap over eaters (500 resamples for CIs, 1000 for paired differences; * = 95% CI excludes 0).
- *Sensitivity.* 8192 draws (`e10_sensitivity.draws`, seed 4242; the first 1024 are E10's draws) with the
  `e10_ci.py` estimator: 16 bins, bias correction by permutation, basic bootstrap. At this cost the CI
  half-width on v_gel shrinks from about 0.04 (1024 draws) to about 0.013.

**Targets.** sequential, lavender_first, alternating (charts and singles), plus burst_then_sustain for the
single designs (E13 never banded burst).

**End to end.**
1. Design. An eater draw (10 rates) and the coat vector x (thicknesses by softmax with every coat >= 0.3
   mm; material by argmax) go into the exact closed-form front for each coat. That gives the eroded-volume
   share per coat, then fat retention, then the mouth-air clearance filter, which produce G (coat, time,
   aroma).
2. The joint convex dose program runs over the S training eaters (mean checkpoint loss, or the f2 hinge for
   f2pass). CMA-ES runs over x.
3. Output: a coat description (thickness, material, lime/lavender dose per coat). A size chart is one
   description per band, plus the band edges in measured gelatin speed (and clearance).
4. Test. Each fresh eater gets its variant from its measured rates. Its exact curves give the loss, f2
   (all points / FDA) and pass = both aromas f2 >= 50.

**Verification.**
- With S = 1 and the nominal eater, the multi-eater program reproduces `exact_bl`'s QP loss at the same x
  (0.0149749 vs 0.0149749).
- The training objective equals the mean of the rescored per-draw losses (0.0563416).
- Batched curves match `exact_bl.exact_curves` to 1e-6.
- The old recipes rescored by `e30_lib` give E29's exact losses (0.0222 / 0.0329 / 0.0393 / 0.0233).

### Results: 256 fresh eaters (`runs/v2/e30/fresh_summary.json`, full table `runs/v2/e30/eaters/old_vs_exact.md`)
Each cell is median loss / pass share (all points). The exact column also gives the [95% CI] and the FDA-rule
pass share.

| product | target | old (E20) | old design, exact physics | re-optimised exact |
|---|---|---|---|---|
| 5-coat recipe | seq | 0.072 / 18% | 0.103 / 18% | 0.092 / 23% [18-28] / 5% |
| | lav | 0.092 / 20% | 0.161 / 16% | 0.107 / 20% [15-25] / 6% |
| | burst | 0.102 / 12% | 0.181 / 12% | 0.121 / 16% [12-21] / 5% |
| | alt | 0.105 / 18% | 0.132 / 18% | 0.131 / 21% [17-26] / 12% |
| E9 loss at nominal | seq / lav / burst / alt | 18 / 23 / 8 / 15% | 20 / 18 / 11 / 16% | 27 / 27 / 18 / 18% |
| E9 f2 at nominal | seq / lav / burst / alt | 17 / 20 / 8 / 17% | 19 / 18 / 10 / 19% | **30** / 25 / 17 / 14% |
| E9 mean loss over 8 draws | seq / lav / burst / alt | 19 / 20 / 12 / 2% | 23 / 20 / 13 / 10% | 21 / 19 / 13 / 5% |
| E9 pass share over 16 draws | seq / lav / burst / alt | 14 / 13 / 4 / 2% | 18 / 18 / 7 / 5% | 15 / 16 / 10 / 5% |
| E13 1 variant | seq / lav / alt | 0.056/26%, 0.061/24%, 0.080/4% | 0.066/29%, 0.097/23%, 0.094/16% | 0.059/22%, 0.069/24%, 0.088/12% |
| E13 3 variants | seq / lav / alt | 0.047/34%, 0.048/33%, 0.071/17% | 0.061/33%, 0.076/30%, 0.080/20% | 0.047/36%, 0.051/33%, 0.068/22% |
| E13 4 variants | seq / lav / alt | 0.047/35%, 0.048/33%, 0.065/24% | 0.063/34%, 0.066/33%, 0.073/29% | 0.044/37%, 0.053/33%, 0.061/27% |
| E13b 3 x 2 | seq / lav / alt | 0.045/38%, 0.043/39%, 0.062/26% | 0.060/36%, 0.063/36%, 0.070/28% | **0.040/42% [38-47]**, **0.041/41% [37-46]**, **0.059/30% [25-34]** |
| E15b 3 anchored | seq / lav / alt | 35 / 33 / 21% | 34 / 31 / 24% | 37 / 33 / 23% |
| E22 lloyd3 | seq / lav / alt | 33 / 37 / 17% | 33 / 32 / 23% | 35 / 32 / 22% |
| E22 lloyd3std | seq / lav / alt | 36 / 36 / 26% | 35 / 32 / 28% | 36 / 35 / 27% |

FDA-rule pass shares stay low: at most 14% (3 x 2) and at most 12% for any single design.

Paired differences on the same eaters, exact (old in brackets):

| comparison | sequential | lavender first | alternating | burst |
|---|---|---|---|---|
| 3 variants - 1 variant, pass | +14 pts* (+8*) | +9* (+9*) | +11* (+13*) | – |
| 3 variants - 1 variant, p90 | -0.064* (-0.015) | -0.078* (-0.032*) | -0.068* (-0.016*) | – |
| 3 x 2 - 3 variants, pass | +7* (+4*) | +8* (+6*) | +7* (+9*) | – |
| 3 x 2 - 4 variants, pass | +6* | +9* | +2 [-2, +7] | – |
| 3 x 2 - lloyd3std, pass | +7* | +7* | +3 [-3, +8] | – |
| lloyd3 - E13 3 bands, median | 0.000 | +0.001 | +0.001 | – |
| lloyd3std - E13 4 bands, median | +0.005* | -0.005 | +0.005 | – |
| anchored - plain 3 variants, pass | +1 (+1) | +1 (+1) | 0 (+4*) | – |
| E9 mean-loss - loss-at-nominal, pass | -6* (+1) | -8* (-2) | -13* (-14*) | -4* (+3*) |
| E9 mean-loss - loss-at-nominal, p90 | -0.070* | -0.027* | -0.080* | +0.017 |
| E9 pass-share - mean-loss objective, pass | -5* (-5*) | -3* (-7*) | -1 (+1) | -4* (-7*) |
| re-optimised - old design (both exact), 3 x 2 pass | +7* | +5* | +2 | – |

**H4: PASS (confirmed).**
- The best single capsule passes for 30% [25-34] (sequential, f2-at-nominal), 27% (lavender first), 18%
  (burst) and 21% (alternating, the 5-coat recipe). Every upper CI is below 34%.
- The robust mean-loss objective again cuts the p90 loss (significant on 3 of 4 targets) but does not
  raise the pass share. On the exact solver it LOWERS it significantly on all four targets (-4 to -13
  points; old: only alternating).
- Optimising the pass share over 16 draws is still significantly worse on 3 of 4 targets.
- The exact solver raises single-design pass shares modestly (old max 23% -> 30%). It does not change the
  conclusion: about 70% of eaters fail whatever the single design.

**H6: size charts PASS; "3 x 2 is best": PASS on sequential and lavender first, NOT SHOWN on alternating.**
- 3 variants beat 1 by +9 to +14 points (significant on all three targets). They cut p90 by 0.064-0.078,
  which is 2-5x the old effect: the exact chart designs serve the tails much better.
- 3 x 2 beats 3 variants on all three targets (+7/+8/+7*) and has the highest pass share of every product
  on every target (42 / 41 / 30%). Against the next-best charts, though, it is significant only on
  sequential and lavender first. On alternating, 3 x 2 vs 4 variants is +2 [-2, +7] and vs lloyd3std
  +3 [-3, +8]. That matches old E22 ("tied on alternating").
- Learned bands (E22) give nothing over equal bands. Unlike old E22, adding the standard recipe to
  learned bands no longer beats 4 equal bands: median +0.005* worse on sequential, n.s. elsewhere. The old
  "lloyd3std is the best one-calibration product" claim does NOT survive.
- Recommendation unchanged: measure gelatin speed and clearance, sell 6 variants (about 30-42% pass, FDA
  rule <= 14%).

**What the numerical error did** (middle column).
- Old designs scored exactly are worse on median loss almost everywhere: lavender first recipe 0.092 ->
  0.161, chart medians up by 0.01-0.03.
- Old pass shares mostly change by 4 points or less. The exception is alternating, where low old shares
  rise (E9 robust 2 -> 10%, 1 variant 4 -> 16%).
- Re-optimising on the exact solver recovers the old medians and adds 0-7 points of pass share to the
  charts (3 x 2: +7*/+5*/+2; 3 variants +3*/+3*/+2).
- One old claim flips. "One robust variant beats the 5-coat recipe" (E13 B1 - recipe, sequential +8*)
  becomes -1 (n.s.).

### H5 / E10: which rate drives the error (`runs/v2/e30/eaters/sobol.json`, `sobol_seeds.json`)

| design (exact, 8192 draws) | rates distinguishable from 0 (bias-corrected index [95% CI]) | pass |
|---|---|---|
| seq, new recipe (seed 8; isomalt spacer coats) | isomalt chew 0.17 [0.16-0.19], isomalt speed 0.08, clearance 0.02 | 18% |
| seq, old recipe in exact physics (gelatin) | gelatin speed 0.31 [0.30-0.33], clearance 0.09, gelatin chew 0.01 | 19% |
| lav, new recipe (seed 7) | gelatin speed 0.33 [0.31-0.34], clearance 0.02, gelatin chew 0.01 | 20% |
| burst, new recipe (seed 2) | isomalt chew 0.07, cocoa-butter speed 0.04, isomalt speed 0.02, cb chew 0.01, clearance 0.01 | 13% |
| alt, new recipe (seed 2) | gelatin speed 0.30 [0.29-0.32], clearance 0.02 | 21% |
| old E10 (old solver, K6 designs) | seq v_gel 0.27, lam 0.07; lav v_gel 0.32; alt v_gel 0.35; burst lam 0.06, c_iso 0.04 | – |

**H5: PARTIAL; the result is design-dependent.**
- Gelatin speed dominates lavender first and alternating, as before. Clearance is distinguishable but
  small (0.02, old 0.02-0.07).
- On sequential the best new recipe uses isomalt spacer coats, so the isomalt chew factor and speed
  dominate and gelatin speed has no effect.
- Across the 10 core seeds, all within 0.0002 nominal loss of each other on sequential, the top rate is
  c_iso in 5 and v_cb in 5. Across all targets it is c_iso in 24/40 seeds, v_gel in 7/40 and v_cb in
  9/40.
- Which rate matters is decided by the material of coats that are inert at the nominal eater. Nominal
  loss is blind to that choice, so it is a free robustness lever. Under E30b's chart and robust designs,
  gelatin-speed bands still help strongly (H6).

### E11 virtual lab, exact (`runs/v2/e30/eaters/lab_summary.json`)
Protocol as E11: 16 truths per target, k = 0/1/2/4/all, redesign with budget 800. The sensitivity order
comes from the exact recipe's indices: seq c_iso, v_iso, lam, t_bite; lav v_gel, lam, c_gel, t_bite.

| | k=0 | sens k=1 / rand | sens k=2 / rand | sens k=4 / rand | all |
|---|---|---|---|---|---|
| seq median loss at truth | 0.068 | 0.065 / 0.063 | 0.038 / 0.052 | 0.034 / 0.054 | 0.032 |
| lav median loss at truth | 0.086 | 0.040 / 0.071 | 0.048 / 0.065 | 0.034 / 0.045 | 0.028 |

- k = 4: targeted beats random in 75% (seq, Wilcoxon p = 0.011, Holm 0.053) and 88% (lav, p = 0.0013,
  Holm 0.008) of truths. k = 1, 2 are not significant after Holm.
- **Partially reproduced.** Lavender first survives Holm, as before. Sequential misses it narrowly (old
  Holm 0.033).
- Measuring 4 targeted rates reaches the measure-everything level on both targets (0.034 vs 0.032 / 0.028).
  Exact losses at the truth are lower than old (all: 0.032 vs 0.044 on seq).

### E26 certificate on exact results (`runs/v2/e30/eaters/certify.json`)
**Still negative.**
- Certifying >= 40% serves at most 5% of eaters (sequential 3 x 2); >= 50% serves <= 1%; >= 60% serves
  nobody.
- Calibration AUC: recipe 0.58 / 0.80 / 0.75; 3 variants 0.71 / 0.64 / 0.57; 3 x 2 0.70 / 0.58 / 0.59.
- The sequential recipe's low AUC (0.58) is H5 again: its error is driven by isomalt rates that the
  gelatin and clearance calibrations do not measure.

### Figures
- `figs/e30_sizechart.png` (readme_sizechart layout, exact numbers). Left: pass share; right: p90 loss per
  product and target, with 95% bootstrap CIs. The black ticks are the old E20 values. Look at the
  orange-to-red bars rising to the 6-variant chart on every target, and the right panel: charts cut the
  p90 roughly in half against single capsules, more than the old solver showed.
- `figs/e30_old_vs_exact.png`. One row per product; grey circle = old (E20), light square = old design in
  exact physics, red diamond = re-optimised exact. Look at the bottom row: squares sit right of the circles
  (old designs are worse in true physics), and diamonds come back to or below the circles. In the top row
  the charts gain pass share after re-optimisation.
- `figs/e30_sobol.png`. Bias-corrected first-order indices of log loss for the exact recipes (bars, 95%
  CI) with the old E10 values as black ticks. Look at sequential: the bar moved from gelatin speed to the
  isomalt rates, because the recipe's spacer material changed.
- `figs/e30_eatermap.png`. The 256 fresh eaters in (measured gelatin speed, measured clearance), red =
  passes, sequential. Look at how failures concentrate at low clearance for every product, and at how the
  charts fill in the passing region left by single capsules.
- `figs/e30_lab.png`. E11: median loss at the hidden truth vs number of experiments, targeted (red) vs
  random (grey), exact (solid) vs old (dotted). Look at k = 2-4, where the targeted curve drops to the
  measure-everything level.
- `figs/e30_certify.png`. E26: share of eaters servable with a certified pass rate (delta 0.1). It is near
  zero above 40%.

### Old vs exact: headline numbers
| claim | old | exact | survives? |
|---|---|---|---|
| best single capsule, fresh pass share | 23% | 30% [25-34] | yes (H4: no single capsule passes for most) |
| robust mean-loss vs nominal, pass | n.s. except alt -14* | -4 to -13* on all 4 | yes, and stronger: robust lowers pass |
| pass-share objective vs mean-loss | -5/-7/+1/-7 | -5*/-3*/-1/-4* | yes |
| 3 vs 1 variants, pass | +8*/+9*/+13* | +14*/+9*/+11* | yes |
| 3 vs 1 variants, p90 | -0.015/-0.032*/-0.016* | -0.064*/-0.078*/-0.068* | yes, 2-5x larger |
| 3 x 2 chart, pass (seq/lav/alt) | 38/39/26% | 42/41/30% | yes |
| 3 x 2 - 3 variants, pass | +4*/+6*/+9* | +7*/+8*/+7* | yes |
| 3 x 2 best overall | seq, lav; tied alt | seq, lav; tied alt | yes |
| lloyd3std beats 4 equal bands | -0.004* mean loss (seq, alt) | median +0.005*/-0.005/+0.005 | **no** |
| one robust variant beats 5-coat recipe (seq pass) | +8* | -1 | **no** |
| FDA-rule pass, best product | 12% | 14% | yes (strict rule: almost nothing passes) |
| top rate (E10) | v_gel 0.27-0.35 (3 targets) | v_gel 0.30-0.33 (lav, alt); seq: c_iso 0.17 | **partly**: design-dependent |
| E11 targeted k = 4 beats random (Holm) | seq 0.033, lav 0.008 | seq 0.053, lav 0.008 | lav yes; seq borderline |
| E26 certify >= 50% | serves <= 0.4% | serves <= 1% | yes (negative) |

**Negatives and caveats.**
- The 5-coat recipe product is chosen by nominal loss among near-ties. Its fresh-eater behaviour depends
  on the inert-coat material that the nominal loss ignores. A robustness-aware tie-break (e.g. fresh pass
  on training eaters) would be a better product rule (not run).
- 3 seeds per product, as originally. Seed spread is visible in `fresh_summary.json` (`pass_seeds`).
- E11 has 16 truths per target, so pass shares there move in steps of 6 points.
