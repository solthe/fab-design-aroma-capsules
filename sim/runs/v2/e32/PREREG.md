# E32 pre-registration: improvements on the exact solver

Written 2026-12-08 before the main runs. Only tiny verification runs had been made (listed under
"Seen before registration"). All runs use the exact concentric solver (shell_exact, through the differentiable
copy `e32_lib.resp`; forward identical, max relative difference 0.0 on 4 recipes + 50 random designs/eaters;
gradients match central differences to 6e-10 in float64; `runs/v2/e32/check_*.json`).

Common settings: t_min 0.3 mm (dip coating), nominal eater = `common.lit_fast()`, targets sequential,
lavender_first, burst_then_sustain, alternating. Fresh eaters = `RB.sample_cfgs(256, 2027)` (E20/E30 test set).
"Pass" = f2 >= 50 for both aromas (all points, E9/E20 convention).

## Seen before registration (disclosed)
- Tiny test of `e32_gap.py sequential 2`: enumeration + gradient polish found loss 0.0586 (dense 0.01 mm grid:
  0.0586) against 0.0662 for all 10 E30 cmaes_bl seeds. Likely cause: the exact_bl logit box [-3, 3] cannot reach
  a thin outer coat when K = 2 (minimum thickness about 0.56 mm). K = 2 is therefore excluded from H-a1.
- Tiny tests (budgets 64-128) of the other scripts: they run; their numbers are not used.
- Envelope gradients of the recipe losses w.r.t. material rates (`pal_grad.json`) disagree with +-5% re-optimized
  finite differences for some rates (kinks/active-set changes), so they are NOT used as evidence.

## E32a. Does CMA-ES leave loss on the table? (`e32_gap.py`)
Every material sequence (3^K) x 64 Sobol thickness starts, best starts polished by L-BFGS-B with exact gradients
(Danskin: doses held at their QP optimum), K in {2,...,6}; K <= 3 also a dense thickness grid. Baseline: the 10
E30 cmaes_bl seeds (3500 designs each), re-scored with the same QP, and the same 10 designs polished.
- **H-a1** (pass/fail): for every target and K in {3, 4, 5, 6}, the best of the 10 cmaes_bl seeds is within 2% of
  the enumerated optimum. Fail if any cell's gap exceeds 2%.
- **H-a2**: polishing each single cmaes_bl run with exact gradients lowers the median single-run loss at K = 5 by
  >= 5% on at least 2 of 4 targets (then a gradient polish should be added to the pipeline). Fail otherwise.

## E32b. Manufacturing tolerance (`e32_tol.py`)
Error model: core radius CV 2%, each dipped coat thickness x exp(s e - s^2/2), independent; outer radius follows.
Dose mode "conc" (aroma in the dip bath: dose scales with the coat's actual volume) is primary; "mass" (metered
doses) is secondary. 4096 thickness draws per sigma in {0, .05, .10, .15, .20}.
- **H-b1**: at s = 0.15 (conc), each E30 K5 recipe's mean loss at the nominal eater rises by <= 25% and its pass
  probability stays >= 80%. Pass if all 4 targets meet both.
- **H-b2**: a tolerance-aware design (CMA-ES budget 3500 on the mean loss over 64 fixed draws at s = 0.15, doses
  by the exact QP over those draws; 5 seeds, best by training objective) lowers the mean loss at s = 0.15 by >= 15%
  versus the nominal design from the same code (s_train = 0, 5 seeds, best by objective), while its loss at s = 0
  rises by <= 15%. Pass per target; overall pass if >= 2 of 4 targets.
- **H-b3**: on the 256 fresh eaters, adding s = 0.15 thickness noise (one draw per eater) changes the recipe's pass
  share by less than 3 points (fabrication error is second order compared with eater variability).

## E32c. The material palette: aerated gelatin, blends (`e32_palette.py`)
K 5, budget 3500, 5 seeds per (target, palette). Aerated gelatin of void fraction E: front speed v_gel/(1 - E)
(same solid mass flux per area; closed-cell lower bound), gelatin chew factor and fat retention; scales with each
eater's v_gel. Blend: isomalt/gelatin with continuous gelatin fraction phi, log-interpolated speed and chew factor
(hypothetical rule).
- **Sanity**: palette "base" reproduces the E30 best-of-10 nominal loss within 5% (best of 5 seeds).
- **H-c1** (burst, main): with aerated gelatin of E <= 0.5 (x2 speed) available, the best-of-5 burst design passes
  f2 for both aromas at the nominal eater (base: lime f2 46 at 0.3 mm), AND the fresh-eater pass share rises by
  >= 5 points over the base palette's best design (paired bootstrap CI excluding 0).
- **H-c2**: aerated gelatin (best E) lowers the nominal loss by >= 10% on >= 2 of the other 3 targets.
- **H-c3** (hypothetical): the continuous blend lowers the nominal loss by >= 10% on >= 2 of 4 targets.

## E32d. Robust design with many training eaters (`e32_bigS.py`)
E30's E9 pipeline unchanged (`e30_lib.design_shells`, K 6, t_min 0.3, budget 1500) except the number of training
eaters S in {8, 64, 512} (nested sets `RB.sample_cfgs(512, 6000 + seed)[:S]`), kinds lossrobust and f2pass,
3 seeds, targets sequential, lavender_first, alternating (those with E30 size charts). Test: 256 fresh eaters
(paired with E30) and 2048 further fresh eaters (seed 7777).
- **H-d1** (overfitting is a sample-size artifact): for f2pass, the train-minus-test2048 pass-share gap falls by
  >= 10 points from S = 8 to S = 512 (mean over seeds and targets).
- **H-d2** (a better single capsule): the S = 512 design (best kind, mean over seeds) beats the best E30 single
  design on test256 pass share (E9 lossnominal / f2nominal: 30 / 27 / 18% for seq / lav / alt) by >= 5 points on
  >= 2 of 3 targets.
- **H-d3** (closes the chart gap): it reaches the E30 3-variant chart (35 / 33 / 22%) on >= 2 of 3 targets.
