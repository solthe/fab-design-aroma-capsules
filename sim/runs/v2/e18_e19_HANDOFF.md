# E18 / E19 handoff (fork interrupted by migration)

Run everything from `/data/rbg/users/pblascof/compfab/fab/sim` with `JAX_PLATFORMS=cpu`. Python: `/data/rbg/users/pblascof/envs/aroma/bin/python`.
No existing file was edited, and nothing was written to `runs/v2/bench`.

## What they do
- **E18 (`e18_evppi.py`)**: ranks which rates to measure by value of information, as EVPPI/EVSI, instead of by the E10 Sobol index.
  - Pool: 48 designs per target, each optimised (cmaes_bl exact dosing, 0.3 mm coats, budget 800) for one random eater (`theta_draws(64, 31337)[i]`), plus the existing recipe, E9 (`e9t03_*`) and E13 variant designs.
  - The pool is evaluated on 1024 draws (`theta_draws(1024, 2718)`) with a new rate-vectorised simulator (`make_theta_sim`). The `check` mode showed it matches `RB.evaluate` exactly: losses identical to 5 decimals, f2 within 2e-5.
  - EVPPI(S) = min_d E[L_d] − E[L of the design chosen from a cross-fitted kNN estimate of E[L_d | theta_S]]. The choice is scored on the realised losses, so the estimate has no optimism bias. A standard error comes from the per-draw improvement.
  - EVSI uses the same estimator with 10% log-normal measurement noise.
  - Also computed: greedy sets of up to 4 rates, a pass-share version, a GBM check of the top 4, and Sobol plus debiased Sobol (minus 15/1023) for comparison.
- **E19 (`e19_probe.py`)**: designs the calibration sweet by Bayesian experimental design.
  - Probe: 3 coats plus a core (x in [0,1]^23: thicknesses 0.3–2.5 mm, materials, lime/lavender loading).
  - Observable: rise and fall times of each aroma crossing an absolute threshold, 4 numbers, noise σ = 1 s. The threshold is 10% of the peak the gelatin-disc probe gives the typical eater.
  - Estimator: nested Monte Carlo / importance weights over a prior bank (all 10 rates; the other 8 are nuisance). It reports the RMS posterior SD of log v_gel and log lam (≈ relative SD) and the EIG over all rates.
  - Objective: sd_v²/0.1² + sd_lam²/0.2², minimised by CMA-ES (popsize 12). Success: sd_v ≤ 0.10 and sd_lam ≤ 0.20.

## Jobs still running (do not restart)
- `e18_evppi.py eval --target {sequential,lavender_first,alternating}`. Logs: `runs/v2/e18_eval_{seq,lav,alt}.log`. Output: `runs/v2/e18_eval_{t3}.npz` (L, F, TH, names). They had run for 24+ min with no npz yet; the machine is saturated (load ~265).
- `e19_probe.py opt --seed {0,1,2,3} --bank 1024 --evals 180`. Logs: `runs/v2/e19_opt_s{0..3}.log`; each line is n_evals, best objective, sd_v, sd_lam. Output: `runs/v2/e19_opt_s{seed}.json`. About 12 evals per 10 min, so roughly 2.5 h each.

## Results so far
- Pool designs: `runs/v2/e18_pool_{seq,lav,alt}_{0..47}.json`, all 144 done (about 10 s each).
- E19 baselines (`runs/v2/e19_baselines.json`, bank 2048, 256 truths). Prior SD: log v_gel 0.317, log lam 0.472.

  | probe | sd log v_gel | sd log lam | EIG all rates (nats) |
  |---|---|---|---|
  | gelatin disc | 0.232 | 0.368 | 2.52 |
  | naive 2-coat (1 mm lime gelatin over lavender gelatin core) | 0.151 | 0.093 | 4.06 |

  The disc fails both criteria. The naive 2-coat probe meets lam but not v_gel.
- E19 optimisation, partial after 12 evals: s0 objective 2.82 (sd_v 0.153, sd_lam 0.136). Seeds 1–3 are at 7.5–9.3, worse than the naive probe so far.

## Commands after the jobs finish
```
# E18 EVPPI tables (per target; writes runs/v2/e18_evppi_{t3}.json, prints ranking)
for t in sequential lavender_first alternating; do python e18_evppi.py analyze --target $t; done
# E18 virtual lab: only if the EVPPI/EVSI order (rank_evsi / greedy_noisy) differs from Sobol (v_gel, lam, ...).
# Same protocol as e11_measure.run (truths 0-15, budget 800, t_min 0.3).
python e18_evppi.py vlab --target sequential --plan <k1>,<k2> --ks 1 2 --ids 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 --tag evppi
#   (parallelise by splitting --ids). Compare loss_at_truth paired per truth with the existing E11 'sensitivity'
#   rows in runs/v2/e11_{seq,lav}_*.json (same k): Wilcoxon signed-rank, Holm over the k x target tests.
#   Also re-run --plan v_gel,lam --tag sobolcheck for 2 truths to confirm the results reproduce the E11 rows.
# E19: rescore all probes (baselines + optimised) on a larger bank, to check that bank resolution is not limiting
python e19_probe.py rescore --bank 8192
```
Not yet written:
- E19 propagation: use the probe posterior means (`*_postmean` in the rescore json) to assign the E13b 3x2 chart, and report held-out p50/p90/pass on `RB.sample_cfgs(256, 2027)`.
- Figures: `figs/e18_*.png` (EVPPI vs Sobol bars) and `figs/e19_*.png` (probe cross-sections, posterior scatter).

## Known issues
- E19 CMA-ES starts from random x. It should also be seeded near the naive 2-coat probe; three of four seeds start far worse.
- E19 bank 1024 limits posterior resolution: median ESS for the naive probe was 31 at bank 2048. Report final numbers only from the bank-8192 rescore.
- Thresholds are absolute and lam-dependent, so the probe's information on lam partly comes from the overall intensity level. That is intended, but it assumes a fixed detection threshold per person.
- The EVPPI is limited to the pool's designs (a catalogue choice), so it is a lower bound on the value of redesign. kNN uses k = 40 with 5 folds.

## Draft EXPERIMENTS.md text
```
## E18. Value of information: which rate to measure (`e18_evppi.py`)
E10 ranked rates by how much they move ONE design's loss (first-order Sobol). The decision-relevant
quantity is how much knowing a rate improves the CHOICE of design: EVPPI (Strong, Oakley & Brennan 2014).
Pool: 48 designs each optimised for one random eater + recipe/E9/E13 designs; 1024 draws; cross-fitted
kNN regression; the choice is scored on realised losses (no optimism bias). EVSI: same with 10% error.
| rate | EVPPI (loss) | EVSI 10% | pass-share gain | Sobol (E10) |   <- fill from e18_evppi_{t3}.json
Reading: [does the ranking agree with E10? greedy sets of 2-4; EVPI ceiling with all rates; vlab result]

## E19. Designing the calibration sweet (`e19_probe.py`)
Bayesian experimental design (nested MC; Rainforth et al., Stat. Sci. 2024; Foster et al. 2019) of a
3-coat probe whose smell on/off times (sigma 1 s) pin down gelatin speed and clearance, other 8 rates
as nuisance. Prior SD: log v_gel 0.32, log lam 0.47.
| probe | SD v_gel | SD lam | EIG (nats) |
| gelatin disc | 23% | 37% | 2.5 |
| naive 2-coat | 15% | 9% | 4.1 |
| optimised (CMA-ES) | ... | ... | ... |
Reading: E13's assumed 10% for v_gel is NOT met by a plain gelatin sweet (23%); a 2-coat probe nearly
gets there and reads clearance well. [optimised result; propagation to the size chart]
```

## Update (just before migration)
- The pool evaluations FINISHED: `runs/v2/e18_eval_{seq,lav,alt}.npz` exist.
- `e18_evppi.py analyze --target {sequential,lavender_first,alternating}` was launched under `timeout 900`. Logs: `runs/v2/e18_analyze_{seq,lav,alt}.log`. Output: `runs/v2/e18_evppi_{t3}.json`.
- If those jsons are missing, the analysis was killed by the timeout or the migration. Rerun it without timeout (CPU only, a few minutes per target; greedy sets fit many kNN models):
  `for t in sequential lavender_first alternating; do python e18_evppi.py analyze --target $t > runs/v2/e18_analyze_${t:0:3}.log 2>&1 & done`
