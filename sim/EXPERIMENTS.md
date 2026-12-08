# Experiment log, sim v2 (branch `sim-v2`)

Every idea tried after the checkpoint, in order, with what it showed, including what failed or
had to be redone. Numbers come from `runs/v2/*.json(l)`; each entry names its script.
Loss = the checkpoint loss (`optimize.curve_loss`): lower is better. f2 = FDA dissolution similarity
on the cumulative curve, f2 >= 50 means "similar" (about 10% mean difference).

## Feedback being addressed

| Supervisor point | Where |
|---|---|
| Ideas from pharma computational design | E2/E3 (Shape-from-Release style ladder, Sun & Soh / Bussemer shell-lag thinking), E5 (Kan 2026 robust design, QbD design space, f2), `docs/RELATED_PHARMA.md` |
| Matched budget, several seeds | E3 |
| Literature dissolution rates | `PARAMS.md`, `aroma_sim.literature_config()`, E1 |
| Layer constraint / fabricable map; cost of the constraint | E2, E4, E7 |
| Surrogate / BO / LLM baselines from class | E3 (BoTorch BO, MLP-ensemble surrogate, LLM warm starts) |

## E0. Verification of the v2 additions
- Team tests (`pytest`, 6 tests: analytic sphere, conservation, dt convergence, gradient) still pass
  after the v2 changes to `aroma_sim.py` (defaults reproduce v1 exactly).
- Cost on one A6000: forward 11 ms, forward+backward 63 ms on the optimisation grid (dx 0.15 mm):
  ratio 5.8. This defines the budget unit: 1 forward = 1 FSE, 1 gradient step = 5.8 FSE.
- An independent eikonal (arrival-time) simulator written first (`../repo` scratch, not in this repo
  yet) matched the exact shrinking sphere to 0.08-0.16 s mean error and its float64 gradients matched
  finite differences to 1e-9; in float32, finite differences were dominated by round-off (rel. error
  0.54), which is why gradient checks must run in float64.

## E1. The checkpoint comparison with literature parameters (`e1_checkpoint_lit.py`)
Same five methods, same budgets as the checkpoint, only `literature_config()` instead of placeholders
(bite with per-material factors, fat retention, sourced speeds).

| target | A mixed | B coated | C random x20 | D BO x60 | E topology |
|---|---|---|---|---|---|
| sequential | 0.863 | **0.120** | 0.830 | 0.433 | 0.254 |
| lavender first | 1.009 | **0.075** | 0.743 | 0.630 | 0.241 |
| burst then sustain | 0.816 | **0.111** | 0.789 | 0.647 | 0.151 |
| alternating (new) | 0.721 | **0.170** | 0.546 | 0.200 | 0.352 |

(full table in `runs/v2/e1_checkpoint_lit.json`.) **Finding: with realistic physics the checkpoint's
win disappears** (E loses to the hand-tuned coated particle B on all 4 targets) and losses are 5-10x
higher than with placeholders. Cause: before the first bite only gelatin is fast; isomalt barely
moves (5 um/s) and the voxel optimiser with 200 steps gets stuck in poor local minima.

## E2-pre. First bilevel run (`bilevel.py`, gradient outer)
- Exact convex aroma placement inside an Adam material optimiser works mechanically.
- First version: soft loss 0.024 but 0.060 after snapping materials -> continuation too weak. Fixed
  with a longer continuation and a straight-through hard phase (soft = hard = 0.120 afterwards).
- But 0.120 is a poor basin: **random search over 6 shells (700 evals, 7 s) reached 0.058, CMA-ES
  0.049**. Material choice is discrete; gradients cannot switch it. -> L9 recipe: global search for
  the discrete part, exact/convex solve for the aroma, gradients only for refinement.

## E2. Refinement in freer representations (`e2_ladder.py`)
Start from the best 6-coat cmaes_bl design (seeds 0-2), or from the checkpoint's random layers, and
refine with 300 Adam steps (beta 1 -> 8) in a printable bead grid (0.8 x 0.4 or 1.2 x 0.6 mm) or in
free voxels (0.45 mm filter). Every final design is snapped to one material and one aroma per cell and
re-simulated without the filter. Run on CPU (about 1 min per run). Medians over 3 seeds:

| representation | start | sequential | lavender first | burst | alternating |
|---|---|---|---|---|---|
| 6 coats (start) | cmaes_bl | 0.033 | 0.020 | 0.047 | 0.039 |
| bead grid 0.8 mm | from coats | **0.023** | **0.017** | **0.030** | **0.036** |
| | random layers | 0.289 | 0.371 | 0.245 | 0.379 |
| bead grid 1.2 mm | from coats | 0.025 | 0.018 | 0.033 | 0.037 (one seed 0.684) |
| | random layers | 0.280 | 0.365 | 0.287 | 0.408 |
| free voxels | from coats | 0.023 | 0.016 | 0.968 (2 of 3 seeds collapse) | 0.083 |
| | random layers | 0.360 | 0.426 | 0.284 | 0.356 |

- **Global then local works**: printable beads refined from coats improve every target (burst
  0.047 -> 0.030, -36%), and the 0.8 mm printable grid is as good as free voxels where both work.
- From random layers the same optimiser stays 10x worse: gradients cannot change a cell's material.
- Snapping the soft design to a buildable one can collapse it (voxel burst 0.97, one bead-1.2 seed
  0.68). The soft-to-hard gap is worst for free voxels, which also optimise a blurred (filtered)
  design. Refinement therefore needs a final check of the built design, keeping the start if it
  is worse (not done in this run).


**E2b, the fix (`e2b_ladder.py`)**: the last 30% of the steps simulate the HARD design without the
filter (straight-through gradient), and every 10 steps the built design is simulated and the best kept,
starting with the snapped warm start, so refinement can no longer make the built part worse.

| representation (from best coats, 3 seeds) | sequential | lavender first | burst | alternating |
|---|---|---|---|---|
| snapped start (one aroma per cell, full load) | 0.028 | 0.937 | 0.080 | 0.534 |
| bead grid 0.8 mm, safe refinement | 0.024 | 0.017 | 0.030 | 0.036 |
| bead grid 1.2 mm, safe refinement | 0.025 | 0.018 | 0.033 | 0.037 |
| free voxels, safe refinement | 0.023 | 0.016 | 0.033 (was 0.968) | 0.041 (was 0.083) |

- The collapse is gone. Free voxels end up no better than the 0.8 mm printable bead grid, so a
  real printer loses nothing against unconstrained voxels here.
- Finding: snapping the graded-dose coat design to one aroma per cell at full load ruins it
  (lavender first 0.020 -> 0.937): the exact QP puts a DILUTED dose in a coat, and full-strength
  aroma in the same cells overdoses. A bead printer should therefore carry dilution inks (or a
  concentration level per ink); refinement then has to rediscover the dilution through geometry.

## E3. Matched budget, 5 seeds (`bench.py`)
Budget 3500 FSE = cost of checkpoint method E (3 starts x 200 steps x 5.8). BO and the surrogate
also run at 1000 because their own overhead (GP refits, ensemble training) dominates.
- NEW method `cmaes_bl`: CMA-ES over shell thicknesses and materials only; each candidate's aroma is
  placed by the exact convex QP (graded concentrations allowed). 0.9 ms per design batched on GPU.
  The QP's linear operator agrees with the full simulator to about 8% (0.047 vs 0.051).
- LLM zero-shot (no search, 4 designs per target, `llm_zero_shot.py`): best 0.102 / 0.049 / 0.100 /
  0.070 (seq / lav-first / burst / alternating). Already better than every checkpoint method under
  literature physics on 3 of 4 targets.
- LLM round 2 (OPRO-style: the same LLM got the simulated losses, onsets, peak ratios and delivered
  fractions of its 16 round-1 designs and proposed 16 new ones, still without tools; `llm_round2.py`):
  best per target 0.112 / **0.039** / **0.060** / 0.094 vs round 1 0.102 / 0.049 / 0.100 / 0.070.
  Feedback helped where the fix was a single physical knob (burst: lengthen the lavender layer to lower
  its peak, -40%; lavender first: fine thickness tweaks, -20%) and hurt where it had to trade two
  effects (sequential, alternating). The LLM correctly diagnosed fat retention (cocoa butter traps
  lavender) and the peak-height ceiling of a 0.5 mm outer coat, but cannot do precise bookkeeping:
  this is the argument for LLM = prior / warm start, search = refinement.
- Bug found and fixed: final evaluation used the simulator WITH the 0.45 mm design filter. For hard
  one-hot designs this changes nothing (identical to 4 decimals), but for graded designs it smooths
  concentration steps and flattered them (0.025 filtered vs 0.033 as built). All final numbers are now
  from the unfiltered simulator (`common.Problem.sim_j`, `rescore.py`).
- BO first attempt (q = 32 joint batches in 41-D) did not finish one run in 20 min; rerun with
  sequential-greedy q = 16 and a 1000-evaluation budget.

**Results** (median over 5 seeds of the loss of the design as built, unfiltered simulator,
`rescore.py` -> `runs/v2/bench_rescored.json`; seed spread is the std).

| method (budget 3500 FSE) | sequential | lavender first | burst | alternating |
|---|---|---|---|---|
| checkpoint topology optimisation (voxels, 3 x 200 Adam steps) | 0.351 | 0.354 | 0.178 | 0.357 |
| random search, 6 shells | 0.056 | 0.062 | 0.073 | 0.069 |
| CMA-ES, 6 shells | 0.039 | 0.055 | 0.048 | 0.058 |
| MLP-ensemble surrogate + guarded CMA, 6 shells | 0.050 | 0.045 | 0.056 | 0.062 |
| LLM zero-shot -> CMA-ES warm start, 4 shells | 0.049 | 0.026 | 0.051 | 0.048 |
| random search + exact aroma QP (`random_bl`) | 0.036 | 0.022 | 0.049 | 0.044 |
| **CMA-ES + exact aroma QP (`cmaes_bl`, ours)** | **0.033 +- 0.000** | **0.020 +- 0.001** | **0.047 +- 0.001** | **0.037 +- 0.001** |

Same budget, 500 designs (best-so-far read from the traces; BO could not afford more):

| method (500 designs) | sequential | lavender first | burst | alternating | wall time per design |
|---|---|---|---|---|---|
| random, 6 shells | 0.066 | 0.080 | 0.084 | 0.086 | 1 ms |
| CMA-ES, 6 shells | 0.056 | 0.058 | 0.072 | 0.063 | 2 ms |
| BoTorch GP + qLogEI, 6 shells | 0.039 | 0.028 | 0.049 (n=4) | not finished | 12 s |
| LLM warm start -> BO, 4 shells | 0.052 | 0.026 | 0.066 | 0.049 (n=2) | 11 s |
| cmaes_bl (QP inner loss, before rescoring) | 0.031 | 0.018 | 0.044 | 0.040 | 3 ms |

Reading:
- The voxel topology optimiser of the checkpoint is now the WORST method by a factor 5-10 under
  literature physics: its gradients cannot switch a cell's material, and the slow isomalt
  (5 um/s before the bite) makes most of the landscape flat. The checkpoint's win came from the
  placeholder rates.
- **Exact aroma placement is worth more than a better search algorithm**: random search with the QP
  beats CMA-ES, BO and the surrogate without it. Splitting the problem (discrete materials and
  thicknesses outside, convex aroma placement inside) is the main methodological result.
- BO is the most sample-efficient black-box method (at 500 designs it matches CMA-ES at 3500),
  but its GP overhead is 5000x the simulator cost here; it would win if each evaluation were a
  lab experiment, which is how we propose to use it (see the proposal).
- The surrogate did not beat plain CMA-ES: the 41-D landscape is too rugged for 5 MLPs trained on
  a few hundred points.
- LLM warm starts help most where its physical intuition is right (lavender first: 0.026 vs 0.055).
- Not finished (session interrupted, GPUs then taken by other users): BO alternating (K = 6), one
  BO burst seed, BO without LLM at K = 4, 3 seeds of LLM->BO alternating.

## E4. Price of fabricability: loss vs. minimum shell thickness (`e4_resolution.py`)
Same optimiser (cmaes_bl, K = 8 shells, 3500 designs, 3 seeds); t_min stands for the process.

| t_min (mm) | process | sequential | lavender first | burst | alternating |
|---|---|---|---|---|---|
| 0.1 | panning | 0.015 | 0.011 | 0.019 | 0.021 |
| 0.2 | panning | 0.015 | 0.011 | 0.020 | 0.021 |
| 0.3 | dip coating | 0.025 | 0.016 | 0.031 | 0.035 |
| 0.5 | proposal's minimum layer | 0.033 | 0.020 | 0.045 | 0.036 |
| 0.8 | extrusion printing | 0.058 | 0.034 | 0.065 | 0.050 |
| 1.2 | moulding | 0.084 | 0.064 | 0.089 | 0.058 |

Seeds agree to within 0.003 (spread 0.000-0.0032; corrected 2026-12-07, the earlier text said < 0.001, which the
result files do not support). **The loss roughly doubles per process step.** Below 0.2 mm nothing more is gained
(the simulator grid, 0.05 mm, is not the limit). Both aromas pass f2 >= 50 at t_min <= 0.3 mm on
sequential, lavender first and alternating, and on none at 1.2 mm; burst never passes (its sharp
lime burst is harder than any coat can make). This is the temporal-resolution limit: a layer of
thickness l eroding at v releases over l / v seconds (0.5 mm of gelatin: 5 s; of isomalt after the
bite: 10 s), so the process resolution sets how sharp an aroma "note" can be.

## E5. Robust design under parameter uncertainty (`robust.py`)
Uncertain inputs (dissolution speeds, chew factors, fat retention, clearance, bite time) are sampled
log-uniformly over the ranges in `PARAMS.md`. The robust design minimises the mean loss over S = 8
samples (exact robust QP for the aroma); both designs are judged on 64 held-out samples. 3 seeds,
budget 1500.

| target | design | loss at nominal | held-out median | held-out p90 | f2 pass rate |
|---|---|---|---|---|---|
| sequential | nominal | 0.033 | 0.075 | 0.153 | 0.20 |
| | robust | 0.051 | 0.079 | 0.151 | 0.10 |
| lavender first | nominal | 0.020 | 0.093 | 0.226 | 0.28 |
| | robust | 0.041 | 0.070 | 0.179 | 0.16 |
| burst | nominal | 0.046 | 0.118 | 0.305 | 0.05 |
| | robust | 0.077 | 0.107 | 0.294 | 0.07 |
| alternating | nominal | 0.038 | 0.096 | 0.224 | 0.26 |
| | robust | 0.069 | 0.093 | 0.187 | 0.01 |

Reading (a mostly negative result, reported as such):
- **Parameter uncertainty dominates design quality**: every design's held-out median is 2-5x its
  nominal loss. With literature ranges as wide as they are, improving the optimiser further is
  pointless until the rates are measured: this motivates the measurement step of the proposal.
- The robust design trades nominal fit for a better tail (p90 lower on all 4 targets, barely on sequential; median
  lower on 3 of 4), but the f2 pass rate gets WORSE on 3 of 4: averaging the loss flattens the
  curves, and f2 punishes a flat curve everywhere. A robust objective should target the pass rate
  (chance constraint) rather than the mean; not done.

## E6. Fit vs. number of coats (`e6_pareto.py`)
cmaes_bl at dip-coating resolution (t_min = 0.3 mm), 3 seeds; K = number of coats = number of
manufacturing steps (course L22: two-objective trade-off).

| K coats | sequential | lavender first | burst | alternating |
|---|---|---|---|---|
| 2 | 0.076 | 0.064 | 0.103 | 0.107 |
| 3 | 0.052 | 0.053 | 0.051 | 0.057 |
| 4 | 0.049 | 0.019 | 0.044 | 0.046 |
| 5 | 0.029 | 0.016 | 0.037 | 0.038 |
| 6 | 0.024 | 0.016 | 0.036 | 0.037 |
| 8 | 0.025 | 0.016 | 0.031 | 0.035 |

Entries are the median of the 3 seeds. Seeds do NOT always agree at small K: sequential K = 4 gives
0.033 / 0.049 / 0.049, alternating K = 5 gives 0.038 / 0.045 / 0.038, and burst K = 4 spreads by 0.005;
for K >= 6 the spread is <= 0.0023. E16's 5-seed reruns confirm this (sequential K = 5, t_min 0.5: four seeds at
0.033, one at 0.052). So at K <= 5 a single cmaes_bl run can land in a worse basin; report the best of
several seeds. With the best seed, sequential K = 4 (0.033) is already close to K = 5.
The knee is at 4-5 coats for every target: beyond that, extra steps buy < 0.01. Lavender first
needs only 4. A recipe with 5 dips is the recommended operating point.

## E8. Independent solvers (`check_independent.py`, `indep/`)
The 3500-budget designs (cmaes_bl seeds 0-1 and CMA-ES seed 0, all targets; `runs/v2/e8_inputs.jsonl`)
re-simulated with two solvers that share no code with `aroma_sim`: an eikonal arrival-time solver
(same physics, different numerics) and a cellular-automaton erosion WITH aroma diffusion inside
hydrated gelatin (D = 5e-10 m^2/s) and leakage ahead of the front (extra physics).

| target | design | main | eikonal | CA + diffusion |
|---|---|---|---|---|
| sequential | cmaes_bl s0 / s1 | 0.033 / 0.033 | 0.024 / 0.024 | 0.044 / 0.041 |
| | CMA-ES s0 | 0.033 | 0.024 | 0.042 |
| lavender first | cmaes_bl s0 / s1 | 0.020 / 0.022 | 0.021 / 0.015 | 0.056 / 0.037 |
| | CMA-ES s0 | 0.055 | 0.045 | 0.059 |
| burst | cmaes_bl s0 / s1 | 0.047 / 0.047 | 0.049 / 0.047 | 0.084 / 0.085 |
| | CMA-ES s0 | 0.082 | 0.070 | 0.079 |
| alternating | cmaes_bl s0 / s1 | 0.039 / 0.037 | 0.022 / 0.018 | 0.054 / 0.061 |
| | CMA-ES s0 | 0.058 | 0.046 | 0.090 |

- No design relies on an artefact of the main solver: the eikonal solver gives the same or lower
  loss everywhere.
- The CA solver gives losses 0.01-0.04 higher, and on burst it ranks the cmaes_bl design slightly
  behind CMA-ES (0.084 vs 0.079). **Correction (E14):** we first attributed this to gel diffusion. It is
  not: switching diffusion off inside the CA changes its losses by at most 0.004. The gap comes
  from the CA's erosion rule, whose front runs 10-15% ahead of the analytic solution (see E14).
- On sequential, CMA-ES and cmaes_bl found the SAME functional design (lime coat 0.5 mm, blank gelatin
  delay 0.75 mm, lavender coat 0.5 mm; everything inside is irrelevant filler). As PILL-CoDe notes,
  many designs give the same curve: the inner core is free for other goals (cost, texture, sugar).

## E7. From design to manufacturing instructions (`fabricate.py`)
The recommended operating point (E6: 5 dip coats at t_min = 0.3 mm) converted to inside-out
coating recipes with per-coat aroma dose and process notes: `runs/v2/recipes/<target>_K5.md`
(simulated loss 0.027 / 0.016 / 0.037 / 0.038). Example (sequential): moulded gelatin core,
3.1 mm isomalt coat (the "timer"), 0.35 mm gelatin coat with 2 mg lavender, 1.0 mm blank gelatin
delay coat, 0.37 mm outer gelatin coat with 2 mg lime. The isomalt timer is the same idea as the
lag layer of pulsatile pharma capsules (Bussemer & Bodmeier 2003), found by the optimiser rather
than designed. `bead_gcode()` writes multi-tool ring G-code for bead-grid designs (two hemispheres
printed flat side down, then joined).

## E9. Designing for the f2 pass rate (`chance.py`)
f2 >= 50 <=> X = msd / 99 <= 1, where msd is the mean squared deviation (in % of the total) of the
cumulative release at 5 s steps. With the coats fixed X is a convex quadratic in the doses, so
risk-aware dosing stays an exact convex program. Tried, all at dip-coating resolution (t_min = 0.3 mm),
CMA-ES over 6 coats, budget 1500, 3 seeds, judged on the same 64 held-out draws as E5:

| objective (inner dosing; outer CMA-ES ranks by the same unless noted) | sequential | lavender first | burst | alternating |
|---|---|---|---|---|
| checkpoint loss at nominal parameters | 0.28 | 0.28 | 0.09 | 0.22 |
| f2 deviation at nominal (+ loss) | 0.28 | 0.28 | 0.11 | 0.26 |
| mean loss over 8 draws (E5 robust) | 0.27 | 0.25 | 0.12 | 0.02 |
| entropic risk of X over 8 draws, tau 0.25 (first try, t_min 0.5) | 0.06 | 0.00 | 0.03 | 0.00 |
| hinge E[(X-1)+] inside, outer ranks by pass share of 16 draws | 0.12 | 0.15 | 0.04 | 0.03 |

(held-out share of draws where BOTH aromas pass f2). Held-out median loss, same order:
0.074 / 0.081 / 0.126 / 0.097 (nominal), 0.059 / 0.064 / 0.094 / 0.086 (mean over draws).

- Optimising f2 at nominal gives the same designs as the checkpoint loss: the loss was already aligned.
- The robust mean-loss design lowers the held-out median and 90th percentile by 15-25% on every
  target, but no objective lifts the pass rate above about 28%.
- Risk measures that chase the pass line do WORSE: the entropic risk is dominated by draws in which no
  design can pass; the pass-count search over 16 draws overfits them (training pass share high,
  held-out low). With literature-wide ranges, about 70% of eaters get a curve too early or too late
  whatever the design: robustness cannot replace information. This motivates E10-E11.

## E10. Which parameter to measure first (`e10_sensitivity.py`)
Best nominal design per target (cmaes_bl seed 0), 1024 log-uniform draws over the `robust.RANGES`;
first-order Sobol index of log(loss) per parameter by the given-data (binning) estimator, 16 bins,
bootstrap 5-95% in brackets. The estimator's noise floor is about 0.015 (16 bins / 1024 draws).

| parameter | sequential | lavender first | burst | alternating |
|---|---|---|---|---|
| v_iso | 0.01 [0.01, 0.04] | 0.01 [0.01, 0.04] | 0.04 [0.03, 0.07] | 0.01 [0.02, 0.05] |
| v_gel | 0.29 [0.26, 0.33] | 0.33 [0.31, 0.37] | 0.05 [0.04, 0.08] | 0.37 [0.34, 0.40] |
| v_cb | 0.02 [0.01, 0.05] | 0.02 [0.02, 0.05] | 0.02 [0.02, 0.05] | 0.01 [0.02, 0.04] |
| c_iso | 0.02 [0.01, 0.04] | 0.02 [0.01, 0.04] | 0.06 [0.05, 0.09] | 0.02 [0.01, 0.04] |
| c_gel | 0.02 [0.03, 0.06] | 0.02 [0.02, 0.07] | 0.02 [0.02, 0.06] | 0.02 [0.03, 0.06] |
| c_cb | 0.01 [0.01, 0.04] | 0.01 [0.02, 0.04] | 0.01 [0.02, 0.04] | 0.01 [0.02, 0.05] |
| k_lime | 0.01 [0.02, 0.04] | 0.01 [0.02, 0.05] | 0.02 [0.02, 0.05] | 0.01 [0.02, 0.05] |
| k_lav | 0.02 [0.01, 0.04] | 0.02 [0.02, 0.05] | 0.01 [0.01, 0.04] | 0.02 [0.02, 0.05] |
| lam | 0.08 [0.07, 0.12] | 0.03 [0.03, 0.06] | 0.08 [0.06, 0.12] | 0.02 [0.02, 0.05] |
| t_bite | 0.02 [0.01, 0.05] | 0.02 [0.01, 0.05] | 0.02 [0.02, 0.06] | 0.02 [0.02, 0.05] |

Held-out f2 pass share of these designs: 0.14 / 0.18 / 0.07 / 0.18.
- The sucking (dissolution) speed of gelatin alone explains 29-37% of the variance on three targets;
  clearance is second on sequential and burst. Every other parameter is at the noise floor.
  Practical reading: the first lab experiment is a gelatin disc dissolving in artificial saliva.
- Burst has no dominant parameter (isomalt chew factor, clearance, both speeds): its design relies
  on the bite, and the first-order indices sum to 0.3 only, so interactions dominate.

## E11. Measure what matters: a virtual lab (`e11_measure.py`)
16 hidden "true" parameter vectors per target (drawn from the literature ranges). One experiment
measures one parameter with 10% log-normal error; measured parameters are narrowed to the reading,
the rest stay at the literature range; the capsule is redesigned (robust mean loss over 8 draws of
this narrowed uncertainty, 6 coats at 0.3 mm, budget 800) and tested AT the hidden truth.

| plan | k experiments | sequential: median loss at truth | pass | lavender first: median loss | pass |
|---|---|---|---|---|---|
| literature only | 0 | 0.077 | 0.06 | 0.076 | 0.06 |
| measure top-k by E10 | 1 | 0.056 | 0.38 | 0.067 | 0.19 |
| measure k random | 1 | 0.081 | 0.06 | 0.065 | 0.06 |
| measure top-k by E10 | 2 | 0.057 | 0.19 | 0.048 | 0.38 |
| measure k random | 2 | 0.070 | 0.25 | 0.058 | 0.31 |
| measure top-k by E10 | 4 | 0.051 | 0.25 | 0.039 | 0.44 |
| measure k random | 4 | 0.062 | 0.19 | 0.063 | 0.19 |
| measure everything | 10 | 0.044 | 0.31 | 0.041 | 0.44 |

Paired over truths: sequential: k=1 sensitivity better in 56% of truths (Wilcoxon p=0.33), k=2 sensitivity better in 56% of truths (Wilcoxon p=0.56), k=4 sensitivity better in 75% of truths (Wilcoxon p=0.01); lavender first: k=1 sensitivity better in 50% of truths (Wilcoxon p=0.59), k=2 sensitivity better in 62% of truths (Wilcoxon p=0.82), k=4 sensitivity better in 81% of truths (Wilcoxon p=0.00).

- **Targeted measurement beats random measurement, significantly from 4 experiments on**: with 4
  experiments chosen by E10 the loss at the truth is lower than with 4 random ones in 75% (sequential,
  Wilcoxon p = 0.01) and 81% (lavender first, p < 0.01) of truths, and reaches the measure-everything
  level (0.046 vs 0.045 mean on sequential; 0.039 vs 0.041 median on lavender first).
- With 1-2 experiments the medians favour the targeted choice (sequential: measuring the gelatin speed
  alone gives median 0.056 vs 0.081 random and 0.077 with no measurement), but the paired difference is
  not significant (p = 0.33-0.82 over 16 truths). We claim the 4-experiment result only.
- Pass shares rest on 16 truths each (one truth = 0.06), so differences under about 0.2 are noise;
  the median loss is the more reliable read.
- Even measuring everything, a capsule passes f2 for only 31-44% of hidden truths: the remaining gap
  is the process resolution at 0.3 mm (E4) for eaters with extreme parameters, plus 10% measurement error.

## E12. Designing for what is smelled (`e12_perception.py`)
Perception model (flavour-science forms, parameters approximate): adaptation a' = (C - a)/tau,
perceived P = max(C - beta a, 0)^n with n = 0.5, tau = 20 s, beta = 0.6. It is exactly invertible, so
a sketched PERCEIVED target can be turned into the mouth-air target that produces it ("perceptual
pre-compensation", as gamma correction does for displays) and the exact convex dosing reused.
Round-trip error 1e-14. cmaes_bl, 3500 designs, 3 seeds; perceived curves compared after
rescaling to the target's area (perceived units are arbitrary).

| target | design for raw target: perceived loss | design for pre-compensated target: perceived loss |
|---|---|---|
| sequential | 0.030 | 0.032-0.040 |
| lavender first | 0.021 | 0.025 |
| burst | 0.047-0.050 | 0.055-0.058 |
| alternating | 0.040 | 0.038-0.040 |

- **Negative result**: pre-compensation does not help. Inverting a compressive power law squares the
  target, i.e. demands sharper pulses than coats can make (the l/v resolution limit of E4); and to be
  PERCEIVED as constant, the "sustain" of burst needs a concentration still rising at 42 s, which a
  dissolving capsule cannot deliver.
- The compression also forgives: designs for the raw target already have perceived losses equal to
  their concentration losses (e.g. 0.030 vs 0.033 on sequential). Within this model, designing in
  concentration space is good enough; a perception panel would be needed to say more.

## E13. A capsule size chart (`e13_sizes.py`)
Mass customisation: B variants, each designed robustly (mean loss over 8 draws, 6 coats at 0.3 mm,
budget 1500) for one equiprobable band of the gelatin sucking speed (E10's top parameter); each of the
64 held-out eaters gets the variant of the band their MEASURED speed falls in (a calibration with 10%
error). 3 seeds, means.

| variants B | sequential: median / p90 / pass | lavender first | alternating |
|---|---|---|---|
| 1 | 0.061 / 0.154 / 0.24 | 0.070 / 0.207 / 0.26 | 0.089 / 0.202 / 0.03 |
| 2 | 0.052 / 0.135 / 0.27 | 0.058 / 0.165 / 0.23 | 0.074 / 0.195 / 0.18 |
| 3 | 0.051 / 0.112 / 0.31 | 0.051 / 0.151 / 0.29 | 0.075 / 0.168 / 0.12 |
| 4 | 0.048 / 0.115 / 0.35 | 0.052 / 0.130 / 0.31 | 0.066 / 0.149 / 0.19 |

- Four variants instead of one cut the median held-out loss by 21-26% and the 90th percentile by
  25-37% on all three targets; the pass share rises by 5-16 points. Most of the gain comes with
  2-3 variants.
- The remaining spread is from the parameters that are not banded (clearance, bite time, ...) and the
  0.3 mm resolution: a size chart in one variable cannot reach the measure-everything level of E11.
- Product reading: sell 3 variants ("slow / medium / fast dissolver") with a 1-minute calibration
  sweet; this is cheaper than one fully personalised capsule and captures most of the gain.

## E14. Diffusion-aware exact dosing, and a correction to E8 (`diffusion.py`, `e14_attrib.py`)
Gel diffusion is linear in the aroma field, so the mouth-air curve stays linear in the per-coat doses
even with diffusion: `diffusion.py` simulates erosion exactly as `aroma_sim` plus per-material
diffusion in the intact solid (D as in the CA solver; cells under 20% solid act as sinks, which keeps
the explicit scheme stable), one unit-dose channel per coat, so the exact convex dosing applies
unchanged (`make_vec_eval_bld`). Check: with D = 0 it reproduces aroma_sim to 1e-6.

Before optimising with it, we measured how much diffusion matters (the 12 E8 designs):

| solver | loss change from switching diffusion on (median, range) |
|---|---|
| ours (`diffusion.py`) | -0.0025 (-0.0046 to -0.0004): a slight improvement |
| independent CA (`indep/hifi_ca.py`) | -0.0005 (-0.0036 to +0.0007): none |

So diffusion is negligible on the 60 s timescale in BOTH solvers (L^2/D: 0.3 mm of gelatin takes
about 3 minutes), as the first version of RELATED_PHARMA.md had said. The 0.01-0.04 gap of the CA in
E8 is numerical: on a uniform gelatin sphere (analytic released fraction 1 - ((R - d(t))/R)^3) the
CA releases 0.456 at 10 s and 0.764 at 20 s versus 0.400 and 0.690 analytic, i.e. its front runs
10-15% fast (its diagonal-exposure rule); aroma_sim gives 0.395 and 0.681 (within 1.5%). A 10-15%
faster front is equivalent to a faster eater, which E5 shows costs this much.
Consequences: we did not run the diffusion-aware optimisation (expected gain < 0.005); E8's
conclusion is that two independent discretisations agree (main, eikonal) and the third (CA) is off by
a known front-speed artefact; earlier statements that "diffusion costs 0.01-0.04" are withdrawn.

## E15. Design space in the QbD sense (`e15_design_space.py`, `runs/v2/figs/design_space.png`)
Where does each capsule meet the spec (f2 >= 50, both aromas)? 20 x 20 log grid over the two
parameters that matter most (E10), gelatin sucking speed (0.05-0.15 mm/s) x mouth clearance
(0.1-0.5 /s), all other parameters nominal; designs at 0.3 mm coats.

| share of the map that passes | sequential | lavender first | alternating |
|---|---|---|---|
| nominal 5-coat recipe (E7) | 19% | 20% | 15% |
| robust, mean loss over 8 draws (E9) | 30% | 30% | 7% |
| 3-variant size chart by gelatin speed (E13) | 47% | 44% | 34% |
| 6-variant chart, 3 speed x 2 clearance bands (E13b) | 44% | 52% | 41% |

- The pass region is a diagonal band: a faster dissolver is compensated by a faster clearance (both
  shorten the time the aroma spends before and in the mouth air). A design is a band, not a point.
- Slow clearance (below about 0.15 /s, a mouth-air time constant of 7 s or more) is almost out of
  reach: 0-11% of those cells pass for any design. The mouth itself blurs the pulses, consistent with
  E4's resolution argument. We have not proved it is a hard limit.
- The size charts more than double the pass region, but they have a hole at the typical eater (the
  grid cell nearest nominal fails for every chart on all three targets, losses 0.042-0.073). We guessed
  this came from randomising clearance inside each variant's training draws. E13b tested that and the
  guess was wrong: banding on clearance too leaves the hole. The likelier cause is that each variant is
  trained with the OTHER 8 rates randomised, while the map holds them at nominal, so the typical eater
  is not where any variant is centred. E15b tests the obvious fix below; it only partly works.

## E13b. A 2D size chart: gelatin speed x clearance (`e13_sizes.py --B 3 --Blam 2`)
Six variants (3 gelatin-speed bands x 2 clearance bands, each measured with 10% error), otherwise as
E13. 3 seeds, the same 64 held-out eaters. Means over seeds:

| | sequential p50 / p90 / pass | lavender first | alternating |
|---|---|---|---|
| 3 variants (E13) | 0.051 / 0.112 / 31% | 0.051 / 0.151 / 29% | 0.075 / 0.168 / 12% |
| 6 variants (3 x 2) | 0.049 / 0.092 / 32% | 0.053 / 0.099 / 28% | 0.068 / 0.130 / 17% |

The second axis does little for the median or the pass share, but it cuts the 90th percentile by 18%,
34% and 23%. Its value is for the worst-served eaters (fast or slow clearance), which E15 also shows.
It costs a second calibration (clearance, e.g. from a breath measurement of a single puff) and twice
as many variants.

## E15b. Anchoring the typical eater in each size variant (`e13_sizes.py --anchor 1`)
Same as the 3-variant chart (E13, B = 3), but 1 of each variant's 8 training draws is the typical
eater: nominal rates, with gelatin speed at the band centre. 3 seeds per target.

| | sequential | lavender first | alternating |
|---|---|---|---|
| held-out p50 / p90 / pass, E13 | 0.051 / 0.112 / 31% | 0.051 / 0.151 / 29% | 0.075 / 0.168 / 12% |
| held-out p50 / p90 / pass, anchored | 0.051 / 0.108 / 31% | 0.052 / 0.141 / 29% | 0.072 / 0.164 / 18% |
| loss at the typical-eater cell of the map (seed 0), E13 -> anchored | 0.042 -> 0.038 | 0.049 -> 0.040 | 0.067 -> 0.078 |
| map pass share (seed 0), E13 -> anchored | 47% -> 50% | 44% -> 48% | 34% -> 34% |

Partial: the loss at the typical eater falls on two targets but still fails f2, and held-out results
barely move. One draw in eight is too little weight against the other seven, which all randomise the
remaining rates. A cheaper practical fix is to keep the nominal 5-coat recipe as a fourth "standard"
variant. It passes at the typical eater on lavender first and alternating (E15 maps). We have not run
that, or a higher weight on the anchor.

## Statistical clean-up after an independent review (E20, E10 fix, E11 Holm, E21)
A review by a separate agent pointed out three problems:
- the 64 held-out eaters (seed 777) were used both to choose between objectives and charts and to
  report them;
- the E10 intervals could exclude their own estimates;
- E11 ran six tests without correction.
All three are addressed below. The review's fourth claim, that the dosing step used a different time
grid from the score, was wrong (E21).

### E20. Every final design re-tested on 256 fresh eaters (`e20_fresh.py`, `e20_analyse.py`)
256 new eaters (seed 2027) with fresh calibration noise; every design frozen. Two f2 versions:
- "all points": as before, every 5 s from t = 0;
- "FDA rule": t = 0 dropped and at most one point after both curves pass 85%, as in the FDA
  dissolution guidance.

Reconstruction of the designs from their saved descriptions reproduces the stored losses exactly. Each
cell is median loss / pass share (all points) [95% bootstrap CI over eaters] / pass share (FDA rule),
averaged over the 3 seeds (1 for the recipe):

| design | sequential | lavender_first | burst_then_sustain | alternating |
|---|---|---|---|---|
| 5-coat recipe, nominal (E7) | 0.072 / 18% [13-22] / 3% | 0.092 / 20% [16-25] / 4% | 0.102 / 12% [8-16] / 2% | 0.105 / 18% [13-22] / 5% |
| E9 loss at nominal | 0.071 / 18% [14-23] / 4% | 0.084 / 23% [18-27] / 4% | 0.127 / 8% [6-10] / 0% | 0.106 / 15% [11-19] / 5% |
| E9 f2 deviation at nominal | 0.072 / 17% [12-21] / 5% | 0.094 / 20% [16-25] / 3% | 0.130 / 8% [6-10] / 0% | 0.110 / 17% [12-21] / 5% |
| E9 mean loss over 8 draws | 0.063 / 19% [16-22] / 2% | 0.074 / 20% [17-23] / 4% | 0.098 / 12% [9-14] / 1% | 0.093 / 2% [1-3] / 0% |
| E9 pass share over 16 draws | 0.072 / 14% [11-16] / 0% | 0.081 / 13% [10-15] / 1% | 0.117 / 4% [3-6] / 0% | 0.095 / 2% [1-3] / 0% |
| E13 one robust variant | 0.056 / 26% [22-31] / 2% | 0.061 / 24% [19-27] / 5% | – | 0.080 / 4% [2-5] / 0% |
| E13 2 variants | 0.049 / 33% [29-38] / 9% | 0.049 / 36% [31-40] / 7% | – | 0.069 / 18% [15-21] / 3% |
| E13 3 variants | 0.047 / 34% [29-38] / 10% | 0.048 / 33% [29-37] / 9% | – | 0.071 / 17% [14-20] / 2% |
| E13 4 variants | 0.047 / 35% [30-39] / 9% | 0.048 / 33% [28-38] / 9% | – | 0.065 / 24% [20-27] / 5% |
| E13b 3 x 2 variants | 0.045 / 38% [33-43] / 12% | 0.043 / 39% [35-43] / 12% | – | 0.062 / 26% [21-30] / 7% |
| E15b 3 variants, anchored | 0.046 / 35% [31-40] / 10% | 0.049 / 33% [29-37] / 9% | – | 0.066 / 21% [18-25] / 3% |

Paired bootstrap differences on the same eaters (`runs/v2/e20_fresh_summary.json`), * = 95% CI
excludes 0:

| comparison | sequential | lavender first | alternating |
|---|---|---|---|
| 3 variants - 1 variant, pass | +8 pts* | +9 pts* | +13 pts* |
| 3 variants - 1 variant, median loss | -0.009* (-16%) | -0.013* (-21%) | -0.009* (-11%) |
| 3 x 2 - 3 variants, pass | +4 pts* | +6 pts* | +9 pts* |
| 3 x 2 - 3 variants, p90 loss | -0.019* (-17%) | -0.024* (-18%) | -0.018* (-12%) |
| anchored - plain 3 variants, pass | +1 pt | +1 pt | +4 pts* |
| E9 pass-share objective - mean-loss objective, pass | -5 pts* | -7 pts* | +1 pt (burst -7*) |

Corrections to earlier sections:
- **E9's "cap near 28%" was optimistic.** Fresh eaters give 2-23% for any single design under the
  same ranges. The robust mean-loss objective lowers the median and p90 loss (significant on all 4
  targets) but does not raise the pass share; on alternating it lowers it (15% -> 2%). Optimising
  the pass share directly is significantly WORSE on 3 of 4 targets: selection on 16 draws overfits.
- **E13's gains hold but are smaller.** The median falls by 11-21% with 3 variants (not 21-26%). The
  pass share rises by 8-13 points, all significant.
- **E13b does help the pass share.** On 64 eaters it looked flat; here 6 variants add 4-9 points
  (significant on all 3 targets) and cut p90 by 12-18%. The best product overall is the 3 x 2 chart.
- **f2 rule:** under the FDA rule almost nothing passes: at most 12% for the 6-variant chart and at
  most 5% for single designs. The plateau after 85% release inflated our "all points" f2. Our score
  should be called "f2-style"; the regulatory-style version is much stricter.

### E10 fix: bias-corrected sensitivity indices (`e10_ci.py`, `runs/v2/e10_ci.json`)
The binning estimator reads about 0.015 for a parameter with no effect, and the percentile bootstrap
added more bias, so several old intervals excluded their own point estimates. From the saved draws (no
new simulations): index minus its mean under 500 permutations of the parameter, basic-bootstrap
intervals, and a permutation test.

| target | distinguishable from zero (bias-corrected index) |
|---|---|
| sequential | gelatin speed 0.27, clearance 0.07 |
| lavender first | gelatin speed 0.32, clearance 0.02, gelatin chew 0.01 |
| burst | clearance 0.06, isomalt chew 0.04, gelatin speed 0.03, isomalt speed 0.03 |
| alternating | gelatin speed 0.35 |

Everything else is indistinguishable from zero. The conclusion of E10 stands: measure gelatin speed
first, then clearance. Burst is the exception, with no dominant rate.

### E11 with Holm correction (`runs/v2/e11_holm.json`)
Six one-sided Wilcoxon tests (targeted vs random, k = 1, 2, 4, two targets):
- k = 4 survives the correction: sequential p = 0.033, lavender first p = 0.008.
- k = 1 and k = 2 do not (adjusted p ≥ 0.66).

### E21. Dosing operator time resolution (`e21_sub.py`, `runs/v2/e21_summary.json`)
The review suggested the dosing QP is scored on a 4x finer grid than the simulator. It is not:
`bilevel.response` simulates 4x finer only to integrate the clearance filter, then samples the scored
grid. That integration is the source of the QP's slight optimism: on random designs, sub = 4
underestimates the simulated loss by 1-14%, while sub = 16 matches it to < 0.001. Rerunning cmaes_bl
(3 seeds x 4 targets) with sub = 16 brings the QP loss to within 1% of the rescored loss. The final
designs change by -2.6% to +0.9%, so the benchmark conclusions are unaffected.

## E23. Model-form check: swelling and saliva flow (`e23_modelform.py`, `e23b_calib.py`)
Two mechanisms the simulator leaves out, added to a copy of its erosion step that reproduces it exactly
when both are off:
- **swelling:** gelatin speed x (1 + a(1 - e^(-t/10 s))), with a = +0.5 (it softens) or -0.3 (a
  swollen skin forms);
- **saliva:** clearance x (1 + b sigmoid(t - t_bite)), with b = 1 (doubles after the bite).

All 45 benchmark designs per target were re-scored. We asked whether design rankings survive (Kendall τ
against the base model, criterion ≥ 0.8). Then we asked whether a lab calibration of CONSTANT effective
rates (time-averaged speed and clearance, i.e. what fitting the base model to data would return) restores
the ranking. Shape-only loss: the target is rescaled to the design's area, because faster clearance lowers
all concentrations.

| τ vs truth, shape loss | base model | calibrated base model |
|---|---|---|
| saliva (b = 1) | 0.63-0.81 | **0.96-0.98** |
| swelling a = +0.5 | 0.07-0.65 | 0.60-0.90 |
| swelling a = -0.3 | 0.10-0.38 | 0.74-0.79 |
| swelling + saliva | -0.18-0.42 | 0.76-0.97 |

- **Saliva flow is absorbed by calibration.** A measured effective clearance gives almost the same
  ranking, and shape losses barely change.
- **Swelling is not fully absorbed** (τ 0.60-0.90). Without calibration it reshuffles designs badly. A
  time-varying gelatin speed is a real model-form risk, so the lab protocol (`docs/LAB_PROTOCOL.md`,
  stage A) measures gelatin speed in two time windows to detect it.
- Method ranking (mean over seeds, raw loss): cmaes_bl stays first or second under saliva flow on all
  four targets. Under swelling (uncalibrated) it drops to third on lavender first (slower gel) and
  burst (both swelling types), and to sixth on alternating (slower gel). The method that wins under the
  nominal model is tuned to the nominal gelatin speed, so its advantage relies on calibration.

## Lab protocol (`docs/LAB_PROTOCOL.md`)
A pre-registered plan for the first real data:
- **A:** gelatin discs, with an early/late rate ratio as a swelling test.
- **B:** clearance from a single-puff headspace decay.
- **C:** build the sequential 5-coat capsule.

It fixes the predictions in advance: lavender onset 9.4 s at nominal rates, 5.6-11.9 s across eaters,
and 12.1 s / 7.8 s at 0.75x / 1.25x gelatin speed. It also fixes the failure criteria.

## E22. Jointly optimised size charts, with an optional "standard" variant (`e22_lloyd.py`, `e22_analyse.py`)
E13 cut gelatin speed into equal log bands and then designed one variant per band. Here the bands and
the variants are optimised together on 64 training eaters, never the test set. The procedure is
Lloyd-style:
1. Simulate every training eater with every variant.
2. Choose the band cut points on the MEASURED gelatin speed that minimise the summed loss. This is an
   exact dynamic program over contiguous bands, trying every order of the variants.
3. Redesign each variant on the eaters of its band.

Three rounds, warm-started from E13's designs for the same seed.
- "lloyd3" has 3 learned variants.
- "lloyd3std" adds the nominal 5-coat recipe as a fixed fourth variant, so the bands decide who
  gets it.

Results are judged on E20's 256 fresh eaters with the same calibration noise, so the comparison with
E13 is paired. Means over 3 seeds, given as median loss / pass share (all points) / pass share (FDA rule):

| chart | sequential | lavender first | alternating |
|---|---|---|---|
| E13, 3 equal bands | 0.047 / 34% / 10% | 0.048 / 33% / 9% | 0.071 / 17% / 2% |
| lloyd3 (3 learned) | 0.048 / 33% / 8% | 0.047 / 37% / 7% | 0.068 / 17% / 4% |
| E13, 4 equal bands | 0.047 / 35% / 9% | 0.048 / 33% / 9% | 0.065 / 24% / 5% |
| lloyd3std (3 learned + standard) | 0.045 / 36% / 8% | 0.046 / 36% / 7% | 0.063 / 26% / 8% |
| E13b, 3 x 2 (also by clearance) | 0.045 / 38% / 12% | 0.043 / 39% / 12% | 0.062 / 26% / 7% |

Paired bootstrap of per-eater loss (`runs/v2/e22_summary.json`, * = 95% CI excludes 0):

| comparison | sequential | lavender first | alternating |
|---|---|---|---|
| lloyd3 - E13 3 bands, mean loss | +0.000 | -0.003 | -0.003 |
| lloyd3std - E13 4 bands, mean loss | -0.004* | -0.004 (p90 -0.014*) | -0.005* |
| lloyd3std - E13b 3 x 2, mean loss | +0.003* | +0.005* | +0.002 |

- **Learning the bands alone gives no measurable gain** over equal log bands with 3 variants.
- **A standard variant plus learned bands beats 4 equal bands** (significant on mean loss for
  sequential and alternating, and on p90 for lavender first). It needs only the gelatin-speed
  calibration.
- **The 3 x 2 chart is still the best on sequential and lavender first, and tied on alternating.** It
  uses a second calibration (clearance). The recommendation stands: measure gelatin speed and clearance,
  then sell six variants. With only one calibration available, use learned bands plus the standard
  recipe.

## E17. Printed beads with dilution inks for the burst target, and a physical bound (`e17_bead_burst.py`)
Burst (lime burst, then sustained lavender) is the one target no coat design passes (E4, E6). Can finer
printing fix it? Each 0.8 x 0.4 mm (or 0.6 x 0.3 mm) bead carries one material and one aroma at 1, 2 or 3
dilution levels (L). Designs are refined with E2b's safe refinement, warm-started from the 6-coat
designs, 3 seeds each.

Nominal eater (mean over 3 seeds; f2 is the similarity score, pass >= 50):

| bead | L = 1 | L = 2 | L = 3 |
|---|---|---|---|
| 0.8 x 0.4 mm | 0.033, lime f2 41-43 | 0.031, lime 42-43 | 0.031, lime 42-43 |
| 0.6 x 0.3 mm | 0.036, lime 42-43 | 0.034, lime 42-44 | 0.035, lime 42-44 |

Dilution changes nothing. Lavender always passes (f2 61-82) and lime never does, so no design passes at
the nominal eater and no G-code was exported (the pre-set success criterion failed).

**Physical bound** (`runs/v2/e17_bound.json`). Take any non-negative lime release schedule whose
shortest note lasts l / v (layer thickness over erosion speed), pass it through the mouth's first-order
clearance, and maximise lime f2 exactly (NNLS):

| shortest layer l (mm) | 0 (instant) | 0.1 | 0.2 | 0.3 | 0.4 | 0.8 |
|---|---|---|---|---|---|---|
| best lime f2 at nominal clearance (0.2 /s) | 56.2 | 55.2 | 51.5 | 47.4 | 43.6 | 33.3 |

The bead designs reach 43.3, right at the bound for their 0.4 mm layers. **Burst is limited by physics,
not by the design representation.** The target puts 84.5% of the cumulative lime exposure in the first 5 s,
but a 5 s clearance time constant allows at most 63%, even for an instant release. Passing needs the lime
in a gelatin layer of 0.22 mm or less (panning), and only for typical or faster clearance. With slow clearance
(0.1 /s) even an instant release reaches only 36.5; at 0.3 /s it reaches 78.9.
The bound is slightly optimistic: it uses gelatin's speed, while isomalt after the bite is slower.

**Fresh held-out eaters** (n = 256, `RB.sample_cfgs(256, 2027)`, `runs/v2/e17_heldout.json`):

| design | median loss | pass both | lime passes |
|---|---|---|---|
| beads 0.6 mm, L = 1-3 (9 designs) | 0.089-0.144 | 9-16% | 39-44% |
| beads 0.8 mm, L = 1-3 (9 designs) | 0.121-0.139 | 5-9% | 34-43% |
| 6 coats, cmaes_bl seeds 0-2 | 0.110-0.143 | 1-6% | 22% |
| 5-coat recipe | 0.103 | 12% | 38% |

Off-nominal, eaters with fast clearance do pass, and small beads pass more often (up to 16%) than the
6-coat designs (1-6%). The 5-coat recipe is about as good, though, and no paired test was run. The
conclusion stands: burst needs either a thinner lime layer than dip coating can make, or eaters with
fast clearance. A size chart (E13) is the realistic route.

## E26. Can the shop certify its pass rate? Learn-then-Test on the size chart (`e26_certify.py`)
Idea (from conformal risk control, Angelopoulos et al. 2021, arXiv 2110.01052): sell only to eaters the
calibration predicts will pass, and certify "at least 1 - alpha of the eaters we serve pass f2" with
probability 1 - delta (delta = 0.1).

**Setup.** E20's 256 fresh eaters, the same measurement noise, and their f2 per eater under each frozen
product; no new simulation. Each of 200 random splits divides the eaters into train, calibration and
test thirds:
- the score is the pass share of the 15 nearest training eaters in (measured gelatin speed, measured
  clearance);
- the selling threshold is chosen on the calibration third by fixed-sequence binomial tests;
- the test third reports the share served and the realised pass share among them.

**Result: nothing useful can be certified.** Across all targets and products, certifying >= 40% serves at
most 4% of eaters, >= 50% serves <= 0.4%, and >= 60% serves nobody. The base pass share is 17-39%.

Why: pass/fail is only partly predictable from the two calibrations.

| product | pass share | AUC of the measured-rate score (seq / lav / alt) | pass share in the top quarter by score |
|---|---|---|---|
| 5-coat recipe | 18-20% | 0.84 / 0.82 / 0.81 | 43-46% |
| 3 variants (E13) | 17-37% | 0.72 / 0.66 / 0.60 | 25-51% |
| 3 x 2 chart (E13b) | 26-41% | 0.69 / 0.60 / 0.58 | 35-50% |

The chart has already used most of what the calibration knows: AUC falls from about 0.83 to about 0.6
once eaters get their variant. Even the most promising quarter of eaters passes only about half the
time, because the remaining failures come from the 8 unmeasured rates. A kNN on all 10 TRUE rates does no
better (AUC 0.61-0.76): with 256 eaters, kNN in 10 dimensions is data-starved, so this is not an upper bound.
Sample size also hurts. About 85 calibration eaters per split make the binomial tests weak: certifying
50% needs roughly 20 served eaters at a true pass share of 70% or more.

**Consequences.** A certificate needs a better predictor (E19's designed calibration sweet, or measuring
more rates, E11) and more calibration eaters (about 1000). It is a falsifiable target for the lab study:
with 2 calibrations, a guarantee cannot be sold.

## E25. Proposal checkup: are the proposal's own success criteria met? (`e25_proposal_check.py`)
**Hypothesis.** The current pipeline meets the success criteria written in the proposal
(`proposal/proposal.tex`, section 4), tested with today's literature-rate simulator rather than the placeholders.

**Target.** The proposal's goal: lime at 5 s, lavender at 20 s. `targets/sequential.json` encodes these as
the curves' PEAK times; their onsets (10% of peak, the proposal's definition of "start") are 1.0 s and 11.4 s.
Both readings are checked. Literally, "start at 5 s / 20 s" would be a different target; its reachability
is in the timing map below.

**Design choices.**
- Baselines are the proposal's own: (a) mixed matrix (best of 3 materials), (b) coated particle (best of a
  hand grid), (c) trial and error (best of 20 random 4-layer designs, 5 seeds). They are built by the
  original `baselines.py` code, so the comparison is the one promised.
- Ours: the 5-coat recipe (0.3 mm dip coating; the deliverable in `docs/LAB_PROTOCOL.md`) and cmaes_bl with
  K = 6 (E3).
- "Holds up": each of the 10 literature rates changed by +-10%, one at a time, as the proposal specifies.
- "Trust": the time step halved twice.
- Timing map (proposal step 3): 2000 random designs in the proposal's 4-layer space (layers >= 0.5 mm) and
  2000 random 5-coat designs (0.3-1.5 mm coats).

**End to end.** Design -> simulator at the nominal eater -> mouth-air curves -> onset (10% of peak), peak
time, overlap, f2, loss.

**Results.**

| design | loss | lime / lavender onset (s; target 1.0 / 11.4) | peak (s; target 5 / 20) | overlap | f2 lime / lav | order, both within 3 s |
|---|---|---|---|---|---|---|
| (a) mixed matrix | 0.215 | 1.0 / 1.0 | 11 / 11 | 1.00 | 22 / 41 | no |
| (b) coated particle | 0.120 | 1.0 / 8.1 | 8 / 21 | 0.42 | 36 / 34 | onset misses by 3.3 s |
| (c) trial and error, 5 seeds | 0.62-0.88 | 6-26 / 7-37 | 16-47 / 19-60 | 0.04-0.29 | 5-20 / 5-55 | no |
| **(d) 5-coat recipe** | **0.027** | **1.0 / 9.4** | **5 / 19** | 0.25 | **50 / 64** | **yes** |
| (d) cmaes_bl K6 | 0.033 | 1.0 / 9.2 | 5 / 19 | 0.28 | 46 / 64 | yes |

- **Hits the target: met.** Lime comes first and both onsets and peaks are within 3 s. The lime onset sits
  at the first output sample (1 s), as in the target. **The overlap clause is not met literally**: some
  random designs overlap less (0.04) because they separate the aromas at the wrong times. The target curves
  themselves overlap, so overlap alone is the wrong criterion; we report it but judge timing and f2.
- **Holds up: met.** All 20 changes of +-10% keep lime first with both onsets and peaks within 3 s. The
  lavender onset moves at most 0.9 s (gelatin speed) and 0.7 s (gelatin chew factor); 6 of the 10 rates
  change nothing because the recipe is all gelatin. f2 dips below 50 for 0.9x gelatin speed (48) and
  0.9x clearance (47): timing is robust, the f2 pass is borderline. This anticipates E9/E20, where the full
  literature ranges (factors of 2-4, not 10%) break it.
- **Model trust: met, with one exception.** Onsets move 0.08 s when dt goes from 0.05 to 0.0125 s
  (criterion < 0.5 s). The analytic sphere is a unit test, and two independent solvers agree on rankings
  (E8). **Not done:** reproducing a published release curve (Harrison 1998); still open.
- **Timing map** (`figs/e25_timing_map.png`). No random design in the proposal's 4-layer space lands in
  the target window (0 of 2000, onset or peak). Of random 5-coat designs, 2.1% hit the onset window, 0.8%
  the peak window and 0.1% both; cmaes_bl hits both on every seed. Random search, the proposal's planned
  map-then-BO route, would rarely find the target. This is the quantitative case for the optimiser.
- **Changed from the proposal:**
  - the FEM crack rule was replaced by a bite model with per-material chew factors (`sim/README.md`, v1
    scope);
  - BO was kept only as a baseline, because it is slower than cmaes_bl at equal budget (E3);
  - the main finding became the eater-to-eater spread, which the proposal's +-10% check could not reveal.

**Figures.**
- `figs/e25_timing_map.png`: reachable (lime, lavender) onset and peak pairs. The box is the target +-3 s;
  the circle is the recipe; the cross is the literal "start 5 s / 20 s". The diagonal line is designs that
  put both aromas in the same coat.
- `anim/recipe_sequential.gif`: the recipe eroding, with its curves filling in against the target.
- `anim/eaters_sequential.gif`: the same capsule for slow (x0.7), typical and fast (x1.4) gelatin eaters.
  f2 for lime / lavender is 47 / 33, 53 / 69 and 59 / 44: lavender arrives about 6 s late or early,
  which is why a size chart is needed.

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
Figures: `figs/e24_validation.png` (convergence and agreement), `figs/e24_slices.png` (3D capsule slices
over time), `figs/e24_fracture_curves.png` (curves with and without a crack); animations
`anim/e24_sequential.gif`, `anim/e24_alternating.gif`.

## E29. An exact solver for concentric coats, and what E24's finding changes (`shell_exact.py`)
**Hypothesis.** E24's diagnosis is right: `aroma_sim` smears the erosion front, so buried aromas start
releasing several seconds early at the grids we optimised on.

**Independent check (written without E24's code).** All gelatin, literature bite, lavender only in a
coat 1.2-1.3 mm deep. The exact front reaches 1.2 / 1.25 / 1.3 mm at 12.60 / 13.10 / 13.60 s.

| aroma_sim | lavender released 10% / 50% / 90% (s) |
|---|---|
| dx 0.15, dt 0.05 | 8.73 / 13.14 / 18.88 |
| dx 0.15, dt 0.0125 | 8.68 / 13.15 / 18.97 |
| dx 0.1 | 9.52 / 13.17 / 17.66 |
| dx 0.05 | 10.48 / 13.12 / 16.17 |
| exact | about 12.7 / 13.1 / 13.5 |

The mean timing is right but the release is spread over about +-5 s instead of +-0.5 s. Refining the grid
helps only slowly; the time step does not matter. This is numerical diffusion of the first-order upwind
level set, the textbook failure of a volume-fraction phi under upwinding. **Confirmed.** The E8
independent eikonal solver already disagreed with aroma_sim (sequential 0.024 vs 0.033); that warning was
read as a model-form difference instead of a numerical error.

**The fix.** For concentric coats (every design from E3 on) the front position has a closed form, so no
grid is needed:
- inside a coat of material j the front advances v_j (W_j(t) - W_j(t_in)), where W_j integrates the
  smooth bite factor (softplus closed form); coat crossing times follow by exact 1D inversion;
- a sphere eroded to depth d has lost (4/3) pi (R^3 - (R - d)^3), so each coat releases its dose in
  proportion to its eroded volume;
- fat retention and the mouth-air clearance are as before (the clearance is integrated per sub-step of
  T / 2400).

Same inputs and outputs as `aroma_sim`; it also gives the per-coat unit responses the dose QP needs.

**Validation** (5-coat recipes, nominal eater):

| target | exact | 3D finest (E24) | 2D eikonal h 0.05 | aroma_sim dx 0.15 |
|---|---|---|---|---|
| sequential | 0.0222 (onsets 1.0 / 14.3 s) | 0.0220 (1.0 / 14.3) | 0.0220 | 0.0268 (1.0 / 9.4) |
| lavender first | 0.0329 (19.3 / 1.0) | 0.0333 (19.3 / 1.0) | 0.0319 | 0.0160 (13.1 / 1.0) |
| burst | 0.0393 (1.0 / 17.1) | 0.0392 (1.0 / 17.1) | 0.0395 | 0.0366 (1.0 / 11.5) |
| alternating | 0.0233 (1.0 / 15.7) | 0.0234 (1.0 / 15.6) | 0.0231 | 0.0380 (1.0 / 10.7) |

Three independent methods agree to within 0.0004 loss and 0.1 s onset. The exact solver needs about 1.5 ms
per run on a loaded CPU core.

**What this changes.** Every number from E1-E28 was computed with the smeared solver. Designs were
optimised to compensate for the smear, so they are slightly wrong in the real (exact) physics, and some
rankings flip (lavender first, Kendall tau -0.93). The lab predictions also change (lavender onset 14.3 s,
not 9.4 s). Which conclusions survive (eater spread dominating, size charts helping, the burst bound) must
be re-established by re-optimising and re-testing with the exact solver. The plan follows in E30.

## E27. The bite as a control input

**Hypothesis (set in advance, from IDEAS_cross_field.md D1).** The bite time is a free control input. Telling
each eater when to bite, from their calibration, raises the pass share of the products we already have; a
capsule designed together with the bite cue raises it more.
**Pass/fail criteria (pre-registered):**
- (a) gain of at least 2 points in pass share somewhere (otherwise (b) is not run);
- (b) success if ONE co-designed capsule + bite policy reaches the pass share of the 6-variant E13b chart
  (38 / 39 / 26%), or if a chart + bite beats the chart by >= 5 points (paired bootstrap CI excluding 0);
- failure if (a) gains < 2 points and (b) does not beat E13b.

**End to end, for one eater.**
1. In: the eater's measured gelatin speed v_gel and clearance lam (calibration sweet + breath puff, 10% error).
2. Variant: the size-chart rule (`assign`) picks the variant from the measured rates (single products: no choice).
3. Bite cue: the plug-in policy simulates the NOMINAL model (all 8 other rates at their literature values,
   v_gel and lam at the measured values) for that variant at each bite time of the grid
   {1.5, 3, 5, 7.5, 10, 15, 20, 25} s and picks the lowest loss.
4. Execution: the eater bites at cue x exp(0.15 N(0,1)) (one draw per eater, seed 2057, shared by all products).
5. Simulator at the eater's TRUE 9 rates with that bite time -> mouth-air curves of lime and lavender.
6. Out: the checkpoint loss against the target curves, and f2 (all points; FDA rule) for both aromas;
   "pass" = both aromas f2 >= 50.

**Design choices and why.**
- *Bite grid* 1.5-25 s: from the earliest realistic bite (the lower end of `robust.RANGES`) to well inside the
  60 s window; the ideas probe showed fast eaters gain up to 25 s. A grid (not a continuous optimum) keeps the
  cue speakable ("bite at the second beep") and the policy exact.
- *Execution error 15%* (log-normal): an eater told "bite at 10 s" bites between about 7.5 and 13 s (95%).
  It is a guess for a timed cue (no source); the oracle row shows what a perfect bite would add.
- *Plug-in policy with nominal rates*: it uses only what the shop measures; the unmeasured rates stay
  nominal. This is deliberately simple (no posterior averaging), so it is a lower bound on what a policy can do.
- *Products*: the nominal 5-coat recipe (one capsule, 1 seed), E13's one robust capsule (B1) and 3-variant
  chart (B3), and E13b's 3x2 chart (3 seeds each): the single designs and the best chart of E20.
- *Controls*: the eater's own bite (the E20 baseline), the best FIXED bite for everybody (chosen on these same
  eaters by pass share, so it is optimistic), and the oracle (best grid bite at the true rates, a ceiling).
- *Paired bootstrap* over eaters (1000 resamples; seeds averaged as in E20): every product sees the same eaters,
  calibration noise and execution errors, so differences are paired and far tighter than unpaired CIs.

### E27a. Rescore of frozen products (`e27a_bite.py`, `e27a_analyse.py`, `runs/v2/e27/a_summary.json`)
Median loss / pass share (all points) / pass share (FDA rule), means over seeds:

| product | bite | sequential | lavender first | alternating |
|---|---|---|---|---|
| 5-coat recipe | own (E20) | 0.072 / 18% / 3% | 0.092 / 20% / 4% | 0.105 / 18% / 5% |
| | **policy** | 0.047 / **34%** / 9% | 0.052 / **34%** / 2% | 0.068 / **27%** / 11% |
| | fixed 15 s for all (in-sample) | 0.054 / 27% / 7% | 0.067 / 29% / 3% | 0.078 / 20% / 8% |
| | oracle (ceiling) | 0.044 / 38% / 11% | 0.042 / 44% / 6% | 0.059 / 41% / 19% |
| E13 one robust capsule | own | 0.056 / 26% / 2% | 0.061 / 24% / 5% | 0.080 / 4% / 0% |
| | **policy** | 0.051 / **34%** / 7% | 0.055 / **32%** / 8% | 0.073 / **13%** / 2% |
| | fixed (7.5-10 s) | 0.051 / 32% / 6% | 0.058 / 29% / 7% | 0.073 / 17% / 1% |
| | oracle | 0.038 / 45% / 15% | 0.036 / 46% / 14% | 0.059 / 26% / 6% |
| E13 3 variants | own | 0.047 / 34% / 10% | 0.048 / 33% / 9% | 0.071 / 17% / 2% |
| | **policy** | 0.041 / **41%** / 13% | 0.046 / **36%** / 11% | 0.066 / **23%** / 4% |
| | fixed | 0.043 / 37% / 10% | 0.047 / 37% / 11% | 0.072 / 23% / 6% |
| | oracle | 0.031 / 49% / 22% | 0.032 / 49% / 20% | 0.052 / 38% / 14% |
| E13b 3x2 chart | own | 0.045 / 38% / 12% | 0.043 / 39% / 12% | 0.062 / 26% / 7% |
| | **policy** | 0.039 / **42%** / 14% | 0.039 / **43%** / 13% | 0.060 / **28%** / 8% |
| | fixed | 0.041 / 40% / 11% | 0.040 / 40% / 10% | 0.060 / 30% / 11% |
| | oracle | 0.027 / 53% / 21% | 0.026 / 57% / 21% | 0.046 / 48% / 24% |

Paired bootstrap, policy minus own bite (pass share in points; * = 95% CI excludes 0):

| product | sequential | lavender first | alternating |
|---|---|---|---|
| 5-coat recipe | +16.4* [+11.7, +21.5] | +14.1* [+9.0, +18.8] | +9.8* [+5.1, +14.8] |
| E13 one robust | +7.6* [+3.8, +11.2] | +8.9* [+5.7, +12.4] | +8.7* [+6.0, +11.8] |
| E13 3 variants | +7.2* [+4.2, +9.9] | +3.6* [+1.7, +5.9] | +6.1* [+3.9, +8.6] |
| E13b 3x2 | +4.3* [+1.3, +7.0] | +3.5* [+0.7, +6.5] | +2.7 [+0.0, +5.3] |

The median and mean loss fall significantly for every product and target (mean loss -0.004 to -0.050). The
FDA-rule pass share rises by 1-6 points (significant for 7 of 12 cells; the recipe on lavender first falls by 2,
n.s.).

Policy minus the best fixed bite for everybody (is it *personalisation*, or just "bite later"?):

| product | sequential | lavender first | alternating |
|---|---|---|---|
| 5-coat recipe | +7.0* | +5.5 (CI [0, +10]; p50 -0.015*) | +7.0* |
| E13 one robust | +1.7 | +3.1* | **-4.4*** |
| E13 3 variants | +4.4* | -0.8 | +0.1 (p50 -0.006*) |
| E13b 3x2 | +2.0 | +2.7 | -1.6 |

Policy + chart vs. the chart alone (criterion (b) preview with frozen designs): E13 B3 + policy vs E13b 3x2
(own bite): +3.4 / -2.6 / -2.6 points, n.s.; one robust capsule + policy vs E13b: -4.2 (n.s.) / -6.6* / -12.8*.

**Reading.**
- **Criterion (a) is met on every product and target**: the bite cue adds 3-16 points of pass share; all
  12 product x target cells are positive and 11 are significant. E27b is therefore run.
- **The cue rescues the simplest product most.** The nominal 5-coat recipe with a bite cue (34 / 34 / 27%)
  matches the 3-variant size chart with the usual bite (34 / 33 / 17%), with ONE product and no chart. Here the
  gain is personalisation, not just a later bite: the policy beats the best fixed bite by 5-7 points.
- **For the robust designs much of the gain is "bite later".** One fixed bite of 7.5-10 s for everybody gets most
  of it (the robust designs were trained with bites of 1.5-6 s, so they are not tuned to their own best bite). On
  alternating, the plug-in policy is significantly worse than a fixed bite for the one robust capsule (-4.4).
- **The plug-in policy is far from the ceiling.** The oracle bite (true rates) would reach 38-57%, 10-20 points
  above the policy. The policy picks the earliest bite (1.5 s) for 50-63% of eaters on the designed products,
  because the nominal model with the other rates at their literature values disagrees with the true eaters; the
  unmeasured rates (isomalt chew factor, other speeds) matter for the bite response. A policy that averages over
  the unmeasured rates (posterior expected loss) is the obvious next step and costs no new fabrication.
- **The size chart is still the better use of a calibration for one capsule**: one robust capsule + cue stays
  below E13b on lavender first and alternating. A chart plus cue is the best product found so far (42 / 43 / 28%),
  but the gain over the chart is 3-4 points, below the 5-point bar of criterion (b).

Figures:
- `runs/v2/figs/e27_rescore.png`: pass share per product and target for own bite (grey), policy (blue), best
  fixed bite (orange) and oracle (green). Look at the grey-to-blue step: largest for the recipe; and at the
  green bars: how much a better policy could still add.
- `runs/v2/figs/e27_map_{seq,lav,alt}_{recipe,e13B1s0}.png`: E15's QbD pass map (v_gel x lam, other rates
  nominal) with the usual 3 s bite and with the personal bite; third panel: which bite is chosen; fourth panel:
  mouth-air curves of a fast and a slow gelatin eater with both bites. Look at how the pass region (white
  contour) extends to faster dissolvers (to the right) when fast eaters bite late; slow eaters (left) gain
  little, because the bite can only speed release up.
  Map pass shares (other rates nominal, so the policy equals the oracle there), 3 s bite -> personal bite:
  recipe 19 -> 30% / 20 -> 34% / 15 -> 29%; E13 one robust capsule (seed 0) 54 -> 60% / 50 -> 58% / 10 -> 39%
  (sequential / lavender first / alternating).
- `runs/v2/anim/e27_recipe_bite_seq.gif` (60 frames): the recipe for a fast gelatin eater, biting at 3 s vs at the cue:
  cross-section dissolving and mouth-air curves filling in against the target. For this eater (v_gel 0.13,
  other rates nominal) the cue is 20 s; loss 0.087 -> 0.052, min f2 38 -> 46. Look at the lavender pulse: with the
  usual bite it comes about 7 s too early; the late bite keeps the isomalt shell slow until 20 s and moves it
  onto the target.


**Caveat (added after E29).** E27a ran on the old `aroma_sim` (dx 0.15), whose front diffusion releases
buried aromas 3-4 s early. "Bite later" delays every coat after the first and so partly cancels that
error. Part of the gain, especially the fixed "bite at 7.5-10 s" effect for the robust designs, may be a
numerical artifact. E27 must be repeated with the exact solver (E30) before any claim. E27b and E28 are
still running on the old solver at the user's request, to record them and compare.

## E30. Plan: recompute the project with the exact solver
The jobs running on the old solver are allowed to finish and are recorded as "old solver": BO, E16, E18,
E19, E6b, E27b and E28. Each comparison of old against exact is itself a result: how much a numerical error
in the simulator changes design conclusions.

**Hypotheses to re-test** (pass/fail as originally stated):
- H1: separating doses (exact QP) from coats (CMA-ES) is the best search (E3).
- H2: the loss roughly doubles per process step (E4).
- H3: the knee is at 4-5 coats (E6).
- H4: no single capsule passes for most eaters, and robust objectives do not change that (E9, E20).
- H5: gelatin speed and clearance dominate the error (E10).
- H6: size charts add pass share, and 3 x 2 is best (E13, E13b, E20, E22).
- H7: burst is bounded by physics (E17).
- H8: the proposal's criteria are met (E25).
- H9: personalised bite timing helps (E27).

**Steps.**
1. **Solver.** `shell_exact.py` replaces `bilevel.response` inside `cmaes_bl`. Coats are split into
   sub-shells (e.g. 4 per coat) so the QP keeps graded doses within a coat, as the old QP allowed. Check:
   exact responses against `aroma3d` at dx 0.05 on 20 random designs.
2. **Core re-optimisation, nominal eater.** cmaes_bl for 4 targets x 10 seeds x K in {2, 3, 4, 5, 6, 8} at
   0.3 mm (E6), and t_min in {0.1, ..., 1.2} (E4). New recipes go to `runs/v2/recipes_exact/`.
3. **Fresh-eater test.** Rerun E9's robust objectives and E13/E13b/E22's size charts with exact responses,
   then evaluate on E20's 256 fresh eaters with the same noise seeds, with paired bootstrap.
4. **Information.** E10 Sobol (bias-corrected), E11 virtual lab, E26 certificate.
5. **Proposal checkup (E25), lab predictions** (`docs/LAB_PROTOCOL.md` stage C), and animations re-rendered.
6. **Search methods (E3).** cmaes_bl and random_bl with the exact solver. Voxel methods (checkpoint, LLM,
   surrogate) are rescored with `aroma3d` at dx 0.1, since their designs are not concentric.
7. **Then:** E16 (enumeration is cheap with the exact solver), E18/E19, E27 (bite policy: is the gain real?),
   E28, and fracture-robust design in 3D (E24 next steps).
8. **Report.** A table of every headline number, old vs exact, and which conclusions survived.

**Cost.** The exact solver needs about 1.5 ms per forward run, against about 100 ms+ for `aroma_sim` at
dx 0.15. Steps 1-6 should take hours, not days, once the CPU is free.

## E30 results, step 2: core re-optimisation on the exact solver (`e30_run.py`, `e30_core_analyse.py`; `runs/v2/e30/core_tables.md`, `figs/e30_core.png`)
**Input -> output.** For each target, coat count K and minimum coat thickness, 10 seeds of cmaes_bl on the
exact solver (3,500 designs each, ~4 ms per design) -> best-of-seeds and median loss, f2, onsets, and the new
recipes (`runs/v2/recipes_exact/{target}_K5.json`, best of 10 seeds at K 5, t_min 0.3).
**Design choices.** Same design vector, softmax depth map and dose QP as the old cmaes_bl, so differences come
from the physics alone. 10 seeds instead of 3 (E6b asked whether one run finds the best basin). The old designs
are also re-scored with the exact solver, which separates "old optimiser on smeared physics" from "the old
numbers were optimistic".
**Correction during the run.** The first E4 grid used K 8 at t_min 0.8 and 1.2 mm. Eight coats of >= 1.2 mm do
not fit in R = 6 mm, so the softmax map allowed thinner coats than t_min, which made "no price of fabricability"
look like a finding. These 80 runs were moved to `runs/v2/e30/core/invalid_Kt/`, `exact_bl.make_eval` now
refuses K x t_min > R, and the runs were redone with K 6 at 0.8 mm and K 4 at 1.2 mm, as in the old E4.

**E6 (loss vs coats, t_min 0.3; best / median of 10 seeds; old = old-solver median of 3 seeds, then the old
design re-scored exactly):**

| K | sequential | lavender first | burst then sustain | alternating |
|---|---|---|---|---|
| 2 | 0.066 / 0.066 (old 0.076 -> 0.066) | 0.056 / 0.056 (0.064 -> 0.056) | 0.101 / 0.101 (0.103 -> 0.102) | 0.103 / 0.103 (0.107 -> 0.103) |
| 3 | 0.037 / 0.037 (0.052 -> 0.042) | 0.042 / 0.042 (0.053 -> 0.042) | 0.048 / 0.048 (0.051 -> 0.051) | 0.044 / 0.045 (0.057 -> 0.048) |
| 4 | 0.019 / 0.019 (0.049 -> 0.038) | 0.010 / 0.010 (0.019 -> 0.023) | 0.035 / 0.035 (0.044 -> 0.039) | 0.028 / 0.029 (0.046 -> 0.030) |
| 5 | 0.014 / 0.014 (0.029 -> 0.018) | 0.009 / 0.010 (0.016 -> 0.033) | 0.022 / 0.025 (0.037 -> 0.039) | 0.020 / 0.022 (0.038 -> 0.023) |
| 6 | 0.013 / 0.014 (0.024 -> 0.023) | 0.009 / 0.009 (0.016 -> 0.033) | 0.021 / 0.021 (0.036 -> 0.035) | 0.015 / 0.022 (0.037 -> 0.022) |
| 8 | 0.013 / 0.013 (0.025 -> 0.024) | 0.009 / 0.009 (0.016 -> 0.033) | 0.020 / 0.021 (0.031 -> 0.105) | 0.014 / 0.015 (0.035 -> 0.021) |

**E4 (loss vs minimum coat thickness; K 8, 6 at 0.8 mm, 4 at 1.2 mm; best / median; old median):**

| t_min (mm) | sequential | lavender first | burst then sustain | alternating |
|---|---|---|---|---|
| 0.1 | 0.013 / 0.013 (old 0.015) | 0.009 / 0.009 (0.011) | 0.017 / 0.018 (0.019) | 0.013 / 0.014 (0.021) |
| 0.2 | 0.013 / 0.013 (0.015) | 0.009 / 0.009 (0.011) | 0.018 / 0.018 (0.020) | 0.014 / 0.015 (0.021) |
| 0.3 | 0.013 / 0.013 (0.025) | 0.009 / 0.009 (0.016) | 0.020 / 0.021 (0.031) | 0.014 / 0.015 (0.035) |
| 0.5 | 0.020 / 0.020 (0.033) | 0.010 / 0.010 (0.020) | 0.032 / 0.033 (0.045) | 0.015 / 0.015 (0.036) |
| 0.8 | 0.047 / 0.047 (0.058) | 0.023 / 0.023 (0.034) | 0.056 / 0.056 (0.065) | 0.033 / 0.033 (0.050) |
| 1.2 | 0.072 / 0.072 (0.084) | 0.055 / 0.055 (0.064) | 0.080 / 0.080 (0.089) | 0.046 / 0.046 (0.058) |

**Graded doses within a coat** (K 5, each coat split into 4 sub-shells for the QP; best of 10): sequential
0.0137 -> 0.0127, lavender first 0.0094 -> 0.0086, burst 0.0216 -> 0.0168, alternating 0.0201 -> 0.0125.

**New recipes (K 5, t_min 0.3, uniform doses, best of 10 seeds):** sequential 0.0137 (f2 57/75, onsets
1.0/12.7 s, peaks 4/20 s); lavender first 0.0094 (f2 82/60); burst then sustain 0.0216 (f2 46/89: lime fails);
alternating 0.0201 (f2 61/67).

**Verdicts.**
- H3 (knee at 4-5 coats): **holds.** Gains after K 5 are <= 0.002 except alternating (0.020 -> 0.014 at K 8).
  **Correction (E32a):** the K <= 4 entries are pessimistic. `exact_bl` maps x to logits in [-3, 3], so at small K
  no coat can be thinner than about 0.55 mm when the core is thick. Exhaustive enumeration with exact gradients
  finds sequential K 4 = 0.0137 (not 0.019) and burst K 4 = 0.0213 (not 0.035): the knee is at **4 coats** for
  sequential, lavender first and burst, and at 5 for alternating. K >= 5 results are within 0.1-5% of the optimum.
- H2 (loss roughly doubles per process step): **holds only above 0.3 mm.** From 0.1 to 0.3 mm the loss is
  flat for every target (the old solver said 0.015 -> 0.025 for sequential; that rise was front smear, which
  hurts thin coats most). From 0.3 mm up it climbs 1.1-1.6x to 0.5 mm, 1.6-2.4x to 0.8 mm and 1.4-2.4x to
  1.2 mm. Dip coating (0.3 mm) therefore loses nothing against panning (0.1-0.2 mm); moulding (1.2 mm)
  costs 3.5-6x.
- Seed reliability (E6b question): from K 5 up, 10 seeds agree within 0.002 in most cells. At K 3-4, single
  runs still land in worse basins (sequential K 4: 0.019 to 0.037), so best-of-seeds matters for small K.
- Old against exact: optimised capsules are 1.5-2x better than the old numbers. Old designs re-scored exactly
  are worse than the re-optimised ones by up to 3.6x (lavender first K 5: 0.033 against 0.009), so designs
  tuned on the smeared solver partly exploited the smear (E29).
- Graded doses help on the exact solver (7-38%), most for alternating. Uniform-dose recipes are kept as the
  deliverable because a graded dose within a 0.3-0.5 mm coat is hard to make; graded variants are logged.

## E30 results, step 5: proposal checkup and lab predictions on the exact solver (`e30_checkup.py`; `runs/v2/e30/checkup.json`, `lab_predictions_exact.json`, `figs/e30_timing_map.png`)
Same baselines and criteria as E25. Exact solver, sequential target (onset targets 1.0/11.4 s, peaks 5/20 s):
mixed matrix loss 0.211 (fails every criterion), coated particle 0.110 (order and onsets pass, peaks fail),
best-of-20 trial and error 0.64-0.94 over 5 seeds (fails), old recipe re-scored exactly 0.022 (all timing
criteria pass, f2 55/71), new exact recipe 0.0137 (all pass, f2 57/75). Under +-10% one-at-a-time changes of
every rate, the order, onsets within 3 s and peaks within 3 s hold for every case, and min f2 is 53.2 (the old
solver gave 47). Random designs rarely hit the timing window: 0/2000 proposal-style 4-layer designs (>= 0.5 mm),
and 1/2000 5-coat designs (>= 0.3 mm) hit both the onset and the peak windows. H8: **holds**, more strongly than
on the old solver.

## E33. A print kit for the capsules (`e33_printkit.py`, `e33_predict.py`, `e33_figs.py`; note `runs/v2/E33_PRINTKIT_NOTE.md`)
The four 5-coat exact recipes turned into files a fab lab can use: one two-part spherical mould per coat for
building the capsule inside out, as printed masters for food-grade platinum-silicone moulds (recommended) or as
directly printed test moulds. Each mould has registration pins, a sprue with funnel, a vent, a needle hole and
3-point standoffs that centre the previous part and hold it against buoyancy. Both halves print flat back down
with no supports. Cavities carry a linear shrinkage allowance: gelatin 0.3% (water density, assumption),
isomalt 0.3% (assumption), cocoa butter 2% (Lovegren & Feuge 1965). There is also a coloured multi-body 3MF
cut-away teaching model at 4x, and a build sheet per recipe (BOM with masses and aroma doses, temperatures and
set times from E7, risks, checks, predicted timing). Meshes are made with manifold3d booleans.
Checks: 154/154 meshes watertight, manifold and support-free; assembled cavity volume within 1.5% of the intended
sphere for all 20 moulds (0.31% without the standoffs).
Findings: (1) most coats are thin. Of 16 coats only 4 are clearly castable (>= 1 mm), and 8 are < 0.5 mm and
should be dip-coated with the mould as a gauge. The sequential and burst cores are about 1 mm across. (2) Pouring
isomalt (about 125 C) onto a gelatin or cocoa-butter part is a real process risk. Isomalt cups joined around
the part are offered as the alternative. (3) Build tolerance (exact solver, one boundary at a time): onsets stay
within 1 s for boundary errors of 0.025 to >= 0.3 mm, tightest next to the inner aroma coat. f2 is far more
sensitive: 25-50 µm costs 5 points on most boundaries. Measured f2 should therefore be expected below the design
value even when the onsets are right.
Figures: figs/e33_printkit.png, anim/e33_build.gif. Kit: runs/v2/printkit/ (README, BUILD.md per recipe, zips).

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

## E31. 3D design: fracture-robust coats, non-axisymmetric features, printed capsule (`e31_*.py`; note `runs/v2/E31_3D_NOTE.md`)

**Question.** E24/E29 showed that a bite cracking the capsule moves the inner aroma by 7-14 s. Three questions follow:
- (a) can coats be designed to expect cracks?
- (b) do printable non-axisymmetric features beat the best exact concentric design?
- (c) does the printed object reproduce the simulation?

Hypotheses and thresholds are in `runs/v2/e31/PREREG.md`, written before any run, with an addendum before the print-aware runs.

**Setup.**
- 3D voxel solver (`e31_core.py`, the E24 physics) with planar cracks at t_bite (full or partial depth; blind or brittle-only) and an exact multi-scenario dose QP.
- Crack distribution: P(0..3 cracks) = .25/.35/.25/.15 (assumed); isotropic; offset up to 0.5 R; half partial with depth U(1, 4) mm (first-bite cracks start at the indentation: Agrawal & Lucas 2003; brittle-only from the toughness/modulus argument: Agrawal et al. 1997).
- Robust designs: CMA-ES over 5 coats with the expected-loss QP over 10 training cracks + nominal. Evaluation on 40 held-out cracks and on 64 fresh eaters.
- Baselines: exact concentric optima (`shell_exact`/`exact_bl`, E30, K5, t_min 0.3).

**Results.**
- *Fracture* (dx 0.1, held-out):
  - the exact optima degrade 3.4x (burst) and 3.6x (alternating) in expected loss (H1 pass);
  - re-dosing alone gains 2-15% (H2 FAIL);
  - robust coats cut the expected loss to 0.67x (burst) and 0.58x (alternating), and to 0.34x for lavender_first, with no train/held-out gap (H4 pass);
  - but the nominal loss rises by 0.010-0.014, so H3 fails on its nominal clause;
  - mechanism: the late aroma moves into thick, slow layers so a crack face exposes little of it.
- *Brittle-only cracks*: the best design is simply "no isomalt" (crack-immune, 0.45x for burst). The two fracture models call for opposite designs, so a fracture measurement must decide.
- *Eaters*: across 64 eaters the benefit is not significant for burst (p 0.5-0.8); it is for one alternating seed (p 8e-5) (H6 FAIL). Eater variability (about 0.1) exceeds the crack effect (about 0.05).
- *3D features* (pocket and channel sets, min feature 0.3 mm): on a fine grid they match but do not beat the best concentric design with up to 8 coats (alternating 0.0145 vs 0.0144; H7 FAIL, as predicted). They add nothing under fracture (H8 FAIL). Burst lime f2 stays at 45.6-46.5, under the E17 bound (H9 pass).
- *Printing*:
  - a fine-grid 3D design exported at 0.4 x 0.3 mm loses +0.052 (H10 FAIL);
  - optimising the as-printed voxels fixes this; the export reproduces the optimiser bit-exactly at the same dx, and within 0.0003-0.006 at dx 0.05;
  - printed 3D beats printed K5 by 12-32% (H11b pass), but against a printed K8 concentric design the gain is -15% to +4.5% depending on solver resolution, i.e. unresolved.
  - G-code and ink tables: `runs/v2/e31/c/`.

**Conclusion.**
- Fracture robustness comes from geometry, not doses, and it costs nominal accuracy.
- 3D features are a way to add dose regions, not a new mechanism.
- What gets printed must be optimised as printed.

Figures `figs/e31_robust.png`, `e31_robust_curves.png`, `e31_3d.png`, `e31_fab_*.png`; animations `anim/e31_robust_{burst_then_sustain,alternating}.gif`, `anim/e31_3d_alternating.gif`.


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



## E34. Same-budget baselines and the closest state-of-the-art method, on the exact solver (`e34_baselines.py`, `e34_pillcode.py`, `e34_analyse.py`; `runs/v2/e34/table.md`, `summary.json`)

**Why.** The final report must compare against baselines with the same budget and against the state of the art
under the same conditions. E3 did this on the old (smeared) solver only.
**Hypothesis (stated when the runs were launched; not in a pre-registration file).** On the exact solver, at
K 5, t_min 0.3 mm, 3,500 designs and 10 seeds, our method (CMA-ES + exact dose QP, the E30 core runs) has a lower
median loss than every baseline on all four targets (one-sided Mann-Whitney p < 0.05).
**Methods (all scored by the same exact solver and loss).** random + QP and scrambled Sobol + QP (same evaluator
as ours, no search); CMA-ES over thicknesses, materials AND doses (no QP; doses as softmax logits); a
PILL-CoDe-style gradient method (Padhy et al. 2026): a radial density field of 20 shells × 0.3 mm, soft material
mix per shell (linear interpolation of speed, chew factor and fat retention), soft dose shares per shell, Adam
with a sharpening schedule, 3 restarts × 1,150 steps (one step counted as one evaluation), then hardened (argmax
material) and scored exactly. The exact solver's bisection inverse has no useful gradient, so it is wrapped
with one Newton step around a stop-gradient solution; the gradients match finite differences to 1e-10.
**Correction during the run.** The first PILL-CoDe-style setting (sharpness 1→16, Adam 0.05) left a large
relaxation gap: relaxed loss 0.014 (as good as ours, but by mixing materials that do not exist), hardened loss
0.12–0.21 on sequential. A 3-setting check showed sharpness 1→64 with Adam 0.1 closes the gap; all reported
runs use it. The first runs are kept in `runs/v2/e34/pill_b16_lr005/`.

**Results** (final loss, median [min–max] of 10 seeds; both-f2 ≥ 50 count):

| method | sequential | lavender first | burst then sustain | alternating |
|---|---|---|---|---|
| **ours: CMA-ES + exact dose QP** | **0.0138** [0.0137–0.0139], 10/10 | **0.0097** [0.0094–0.0100], 10/10 | 0.0246 [0.0216–0.0265], 0/10 | **0.0216** [0.0201–0.0274], 10/10 |
| random + QP | 0.0148, 10/10 | 0.0108, 10/10 | 0.0279, 0/10 | 0.0294, 9/10 |
| Sobol + QP | 0.0154, 10/10 | 0.0108, 10/10 | 0.0284, 0/10 | 0.0295, 9/10 |
| CMA-ES, no QP | 0.0140 [–0.0379] | 0.0104 [–0.0422] | 0.0344 [–0.0770] | 0.0436 [–0.1004] |
| PILL-CoDe-style gradient density, 20 shells | 0.0224, 10/10 | 0.0113, 10/10 | **0.0212**, 0/10 | 0.0515, 0/10 |
| ours with graded doses (5 coats × 4 dose sub-shells = 20 dose regions; E30 n4) | 0.0127 | 0.0086 | 0.0168 | 0.0126 |

**Verdict: holds in 15 of 16 cells** (p ≤ 0.04). The exception is burst then sustain against the
PILL-CoDe-style method (0.0212 vs 0.0246). The cause is the representation, not the optimiser: its 20 shells carry
20 dose values, a graded dose. With the same number of dose regions, our method beats it on all four targets
(0.0127 / 0.0086 / 0.0168 / 0.0126 vs 0.0224 / 0.0113 / 0.0212 / 0.0515, p < 1e-4 each).
- **The exact dose QP is the main ingredient.** Random sampling with the QP is only 7–14% worse than CMA-ES with
  it on three targets (36% on alternating). CMA-ES without the QP matches on its good seeds but its worst seeds
  are 3–5× worse. This repeats E3's old-solver conclusion on exact physics.
- **Gradient density design pays for its relaxation.** Material choice is discrete; mixtures that do not
  exist give relaxed optima that the hardened design cannot keep, and on alternating every hardened run fails
  f2. Annealing to a high sharpness fixes the gap only partly.
- Not like for like: the PILL-CoDe-style design has 20 dose shells, which needs 20 dips (or printing), against
  5 for ours; its budget counts a gradient step as one evaluation (generous to it).

## E35. Certified bounds, search-free design and a timing map (`novelty/*.py`; outputs `runs/v2/novelty/`; pre-registration `runs/v2/novelty/PREREG.md`; overview `runs/v2/NOVELTY_PROPOSALS.md`)

**Question.** How far are our capsules from the best any concentric capsule could do? Can the inverse problem
be solved without search? Which timing targets are physically reachable? All results are model-only (exact
concentric solver, literature rates, typical eater unless stated).

**Hypotheses.** Round 1 and round 2 targets were written in `PREREG.md` before the runs they cover. The two
diagnostics seen before round 2 are listed there.

**Input -> output.**
- Bound (round 1, `novelty/bound.py`). Target curves and an eater go in. The design is replaced by the
  release of each aroma per solver sub-step (2,400 values). Constraints: release >= 0, total <= dose, and per
  sub-step <= dose x (largest share of a 0.3 mm coat that the fastest material can erode then). Mouth air is
  the exact clearance of that release. The minimum loss over this convex set is a lower bound for every
  concentric capsule (any K, materials, doses, coats >= 0.3 mm). Without the rate cap it holds for any release
  mechanism (3D, cracks). The certificate is a Lagrange dual value (one LP per step).
- Branch and bound (round 2, `novelty/bnb.py`, `bnb_run.py`). A node fixes the material and a thickness
  interval for the outer coats. While the front is surely inside such a coat, release must equal one
  concentration times the eroded volume (bounded above and below). In transition sub-steps it is capped by
  the coats that can hold the front. Node bounds are solved by fully corrective Frank-Wolfe with the dual
  certificate (LP by HiGHS). Global bound = min over open leaves and the best known loss. 4,000 nodes per
  target, 3 workers.
- Relax-and-round (`novelty/r2_round.py`). Relaxed release, then every material sequence (3^K), then a
  dynamic programme for coat thicknesses (0.05 mm grid, coats >= 0.3 mm) with the sequence's own front, then
  the exact dose QP for all sequences at once, then an L-BFGS polish with exact gradients for the best 5.
- Timing map (`novelty/r2_map.py`). 15 x 15 sequential-type targets (lime peak 2-10 s, sigma 2 s; lavender
  peak delay 2-30 s, sigma 4 s) plus the proposal target and the project target. For each: certified f2
  upper bounds and a relax-and-round + polish design with K = 5.

**Design choices and rationale.**
- The bounds use the solver's own sub-step grid, so the comparison with designs is exact, not approximate.
- The dual certificate is valid for any iterate. A badly converged solver can only make the bound weaker,
  never invalid.
- Branching on the outer coats was chosen because the per-aroma split showed that most of the round-1 gap was
  the early aroma, which the outer coats release.
- Best known losses come from every source on file (E30 K <= 8, E32a enumeration K <= 6, and the round-2
  polish), each with uniform doses and coats >= 0.3 mm.

**Results.**

| target | round-1 LB | **B&B LB** | best known (K) | best / LB | E30 5-coat recipe / LB | best 5-coat found / LB |
|---|---|---|---|---|---|---|
| sequential | 0.01191 | **0.01301** | 0.01340 (K 8, E30) | **1.030** | 0.01372 -> 1.054 | 0.01348 (R2) -> 1.036 |
| lavender first | 0.00727 | **0.00879** | 0.00910 (K 6, R2) | **1.035** | 0.00936 -> 1.065 | 0.00913 (R2) -> 1.039 |
| burst then sustain | 0.01796 | **0.01976** | 0.02032 (K 6, R2) | **1.028** | 0.02159 -> 1.093 | 0.02048 (E32a) -> 1.037 |
| alternating | 0.01150 | **0.01314** | 0.01443 (K 8, E30) | **1.098** | 0.02006 -> 1.526 | 0.02017 (E32a) -> 1.535 |

- **H-R2-1 (best / LB <= 1.10 on all 4): PASS,** just, on alternating (1.098). The bound rose on every target
  (secondary: pass).
- Reading: no concentric capsule with coats >= 0.3 mm can beat our best designs by more than 3-10%. The 5-coat
  recipes are within 5-9% of that limit, except alternating, where 5 coats cost about 50% and 8 coats are
  needed.
- **Bug found and fixed during the run.** The first B&B version capped a coat's concentration with the
  largest possible slice volume, which is not valid. The R2-4 stress test caught it (bound violated by up to 27
  in concentration units). The cap now uses the smallest slice volume. All four B&B runs were redone with
  the fixed code. The buggy runs are kept in `runs/v2/novelty/r2_bnb_buggy/`. The fixed and buggy global
  bounds agree to 4 digits.
- Consistency check (`r2_nodecheck.json`): for every polished design, the bound of the narrow node containing
  it is below its loss (48 of 48). With the whole design fixed (K = 3, L = 3), the bound is within 1.3-2.3% of
  the loss, so the node relaxation itself is tight.

**R2-2, closing the gap from above: PASS.** The polish from relax-and-round beats the E32a enumeration at the
same K by more than 1% on 3 cells:
- sequential K 5: 0.01348 vs 0.01372 (-1.7%);
- lavender first K 5: 0.00913 vs 0.00924 (-1.3%);
- alternating K 4: 0.02743 vs 0.02774 (-1.1%).

It also sets new overall bests for lavender first (0.00910, K 6) and burst (0.02032, K 6). All were re-scored
with `shell_exact` and an exact NNLS dose solve (`r2_verify.json`).

**R2-3, fast relax-and-round.** Time = DP plus scoring of all sequences, after compilation. The relaxed solve
(about 1 s) is excluded.

| K | time (s) | rounded / E32a (seq, lav, burst, alt) | polished / E32a |
|---|---|---|---|
| 3 | 0.2 | 1.16, 1.10, 1.07, 1.10 | 1.00, 1.00, 1.00, 1.01 |
| 4 | 0.6-0.7 | 1.03, 1.03, 1.16, 1.01 | 1.00, 1.00, 1.00, 0.99 |
| 5 | 1.9-2.2 | 1.02, 1.01, 1.12, 1.21 | 0.98, 0.99, 1.03, 1.01 |
| 6 | 6.9-7.4 | 1.02, 1.02, 1.09, 1.09 | 1.00, 1.00, 1.00, 1.02 |

- H-R2-3a (< 2 s): **FAIL** at K 5 (2 of 4 targets just over) and K 6 (about 7 s). It passes at K <= 4.
- H-R2-3b (rounded within 10% at K 4-6): **FAIL** for burst (K 4, 5) and alternating (K 5). Within 20% at
  K 3: pass. With the polish (a further 1-6 s), every cell is within 3.2% of the enumerated optimum, against
  E32a's 0.5-40 min per cell.

**R2-4, validity stress test: PASS** (`r2_valid_*.json`; after the fix above). The test covered 2,400
designs:
- K 1-8, all coats at exactly 0.3 mm, all-isomalt, all-cocoa-butter, all-gelatin, random, one-hot doses;
- the nominal eater and all 256 test eaters.

Results:
- Round-1 cap: max ratio 0.992, no violation.
- Node constraints: max violation 1.5e-14 (rounding).
- On the subset checked (1 in 10 nominal designs), design losses are above their node and round-1 bounds.
- Clearance-only tier: 196 E31 3D and cracked curves. Clearance-weighted release >= -1.1e-7 of the dose
  (float32 noise) and total <= 0.91 of the dose.

**R2-5, timing map** (`r2_map_*.json`, `fig_r2_timing_map.png`). 224 of 225 grid targets are decided:
- 60 are certified impossible: every target with lime peak <= 3.7 s (the lime aroma's f2 bound is < 50);
- 164 have a 5-coat capsule that passes f2 for both aromas;
- 1 is open (lime peak 4.3 s, delay 30 s);
- 0 contradictions.

The pre-registered prediction of a short-delay impossible band was wrong: delays down to 2 s are reachable.
The boundary is set by lime alone, between a lime peak of 3.7 and 4.3 s. **H-R2-5: PASS.** The proposal's
target (lime onset 5 s, lavender onset 20 s) passes with a 5-coat capsule (f2 59.6 / 75.0; bound 66.6 / 82.6).

**R2-6, tolerance and eaters for relax-and-round sequential designs** (`r2_tol.json`). Settings: E32b error
model, 4,096 draws, and the 256 test eaters.

| design (outside in) | nominal loss | bath 15%: P(pass) | metered 15%: P(pass) | eaters pass | eaters, paired diff vs recipe |
|---|---|---|---|---|---|
| E30 recipe (gel, iso, iso, iso, gel) | 0.0137 | 8.5% | 93.7% | 22.7% | n/a |
| round-1 all-gelatin (0.35/0.75/0.30/0.55/4.05) | 0.0139 | 19.2% | 95.4% | 20.3% | -2.3 [-9.0, +4.3] |
| round-2 polished (gel 0.34, iso 0.33, gel 0.36, iso 0.30, gel core) | 0.0135 | 20.6% | 96.1% | 27.7% | **+5.1 [+0.8, +9.4]** |

- **H-R2-6: PASS** for the all-gelatin design: metered 95.4% >= 93.7%, and bath 19.2% >= 2 x 8.5%.
- The polished design also raises the fresh-eater pass share by 5 points. The interval excludes 0 under
  bath and metered errors too. It was one of 3 candidates scored, so treat this as a lead, not a confirmed
  gain.

**Verdicts.**

| hypothesis | verdict |
|---|---|
| R2-1 | pass |
| R2-2 | pass |
| R2-3a | fail |
| R2-3b | fail (rounded), pass with polish |
| R2-4 | pass, after a bug fix that the test itself found |
| R2-5 | pass |
| R2-6 | pass |

**Caveats.**
- Every bound is a bound of the model.
- The bounds assume dose regions of at least 0.3 mm. Graded doses (E30 n4, E34) use thinner dose regions
  and score below these bounds (sequential 0.0127 < 0.0130), which is consistent, not a contradiction.
- The population ceiling (round 1, N1d) is an upper bound on servable eaters. It says that at least 21%
  (sequential), 12% (lavender first), 45% (burst) and 0% (alternating) of the 256 test eaters cannot be served
  by any concentric capsule. It does not say that the rest can.

Figures:
- `runs/v2/novelty/fig_r2_certificate.png`: per target, best capsule (blue), branch-and-bound bound (black),
  round-1 bound (open grey), any-mechanism bound (grey tick). Look at how close blue and black sit.
- `runs/v2/novelty/fig_r2_timing_map.png`: grey = certified impossible, blue = a capsule passes, open = not
  decided. Look at the sharp lime-peak boundary at about 4 s.
