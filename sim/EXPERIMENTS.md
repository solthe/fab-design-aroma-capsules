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

## E3. Matched budget, 5 seeds (`bench.py`), in progress
Budget 3500 FSE = cost of checkpoint method E (3 starts x 200 steps x 5.8). BO and the surrogate
also run at 1000 because their own overhead (GP refits, ensemble training) dominates.
- NEW method `cmaes_bl`: CMA-ES over shell thicknesses and materials only; each candidate's aroma is
  placed by the exact convex QP (graded concentrations allowed). 0.9 ms per design batched on GPU.
  The QP's linear operator agrees with the full simulator to about 8% (0.047 vs 0.051).
- LLM zero-shot (no search, 4 designs per target, `llm_zero_shot.py`): best 0.102 / 0.049 / 0.100 /
  0.070 (seq / lav-first / burst / alternating). Already better than every checkpoint method under
  literature physics on 3 of 4 targets.
- Bug found and fixed: final evaluation used the simulator WITH the 0.45 mm design filter. For hard
  one-hot designs this changes nothing (identical to 4 decimals), but for graded designs it smooths
  concentration steps and flattered them (0.025 filtered vs 0.033 as built). All final numbers are now
  from the unfiltered simulator (`common.Problem.sim_j`, `rescore.py`).
- BO first attempt (q = 32 joint batches in 41-D) did not finish one run in 20 min; rerun with
  sequential-greedy q = 16 and a 1000-evaluation budget.

## E4. Price of fabricability: loss vs. minimum shell thickness (`e4_resolution.py`)
Same optimiser (cmaes_bl, K = 8 shells, 3500 designs, 3 seeds); t_min stands for the process.

| t_min (mm) | process | sequential | lavender first | burst | alternating |
|---|---|---|---|---|---|
| 0.1 | panning | 0.015 | 0.011 | 0.019 | 0.021 |
| 0.3 | dip coating | 0.026 | 0.016 | 0.031 | 0.035 |
| 0.5 | proposal's minimum layer | 0.033 | 0.020 | 0.044 | 0.037 |
| 0.8 | extrusion printing | 0.058 | 0.034 | 0.065 | |
| 1.2 | moulding | | | | |

Seeds agree to < 0.001. **The loss roughly doubles per process step.** At 0.1 mm both aromas pass
f2 >= 50 on all targets; at 0.8 mm none does. This is the temporal-resolution limit: a layer of
thickness l eroding at v releases over l / v seconds (0.5 mm of gelatin: 5 s; of isomalt after the
bite: 10 s), so the process resolution sets how sharp an aroma "note" can be.
