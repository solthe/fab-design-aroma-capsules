# Timed aroma capsules: simulator and optimizers

Differentiable 2D (axisymmetric) dissolution simulator in JAX, a topology optimizer that turns two sketched
release curves into a capsule map, five-way baseline comparison, and a sensitivity test.

## v2 (branch `sim-v2`): answers to the checkpoint feedback

Everything tried after the checkpoint, including what failed, is logged in
[`EXPERIMENTS.md`](EXPERIMENTS.md); related pharma work is in [`../docs/RELATED_PHARMA.md`](../docs/RELATED_PHARMA.md),
and a plain-language guide in [`../docs/CONCEPTS_GUIDE.md`](../docs/CONCEPTS_GUIDE.md).
The v1 results below used placeholder rates and are kept for the record.

**Headline results** (literature parameters, as-built designs, 5 seeds, equal budget of 3500 simulations):

| | sequential | lavender first | burst | alternating |
|---|---|---|---|---|
| checkpoint E (voxel topology optimisation) | 0.351 | 0.354 | 0.178 | 0.357 |
| best black-box baseline (CMA-ES / BO / surrogate / LLM warm start) | 0.039 | 0.026 | 0.048 | 0.048 |
| **ours: CMA-ES over coats + exact convex aroma placement** | **0.033** | **0.020** | **0.047** | **0.037** |
| ours at dip-coating resolution, 5 coats (the recipe we would make) | 0.027 | 0.016 | 0.037 | 0.038 |

1. With literature rates the checkpoint's voxel optimiser loses to everything (E1, E3). Its win came
   from the placeholder rates.
2. With the coats fixed, the mouth-air curve is linear in the aroma doses, so dosing is an exact
   convex problem (`bilevel.py`). Doing it exactly is worth more than the choice of search algorithm (E3).
3. Price of fabricability: the loss roughly doubles per process step (panning 0.1 mm -> dip 0.3 ->
   extrusion 0.8 -> moulding 1.2 mm) because a coat of thickness l eroding at v releases over l/v
   seconds (E4). Five coats is the knee of the fit-vs-steps trade-off (E6).
4. Literature uncertainty in the rates makes held-out losses 2-5x the nominal ones. Robust design
   helps the tail but not the f2 pass rate (E5), so measuring the rates comes before more optimisation.
5. Gradient refinement in a printable bead grid, started from the best coats, gains another 10-36% (E2);
   started from random layers it stays 10x worse.
6. Designs hold up in an independent eikonal solver; a cellular-automaton solver is 0.01-0.04 worse,
   traced to its front running 10-15% fast (E14); gel diffusion is negligible (< 0.004) (E8, E14). Recipes with
   per-coat doses are in `runs/v2/recipes/` (E7). Safe refinement (simulate the built design, keep
   the best) removes the snap collapse of plain refinement (E2b).
7. Robustness cannot replace information. On 256 fresh held-out eaters (E20), no single design passes
   the f2-style test for more than 2-23% of eaters under literature ranges. Robust objectives cut the
   median and p90 loss but not the pass share, and optimising the pass share directly is significantly
   worse (E9, E20). Gelatin speed explains 27-35% of the log-loss variance (bias-corrected; clearance
   next) (E10). In a virtual lab, 4 measurements chosen by sensitivity beat 4 random ones (Holm-adjusted
   p = 0.03 and 0.008) (E11). Size charts help significantly:
   - 3 variants by gelatin speed: median -11-21%, pass share +8-13 points (E13);
   - adding clearance (3 x 2 = 6 variants): a further +4-9 points and p90 -12-18% (E13b), the best product;
   - learning the bands jointly helps only together with a "standard" variant (E22).
   Under the stricter FDA-rule f2 (no plateau points), at most 12% pass (E20). Designing for perceived
   intensity did not help (E12).
8. Design space in the Quality-by-Design sense (E15): each capsule passes in a diagonal band of
   (gelatin speed, clearance); size charts more than double the band, slow clearance (< 0.15 /s) is
   almost out of reach, and the charts leave a hole at the typical eater (E15b: anchoring only partly
   fixes it).
9. Model form and the lab (E14, E21, E23): gel diffusion is negligible. Saliva-driven clearance is
   absorbed by calibrating a constant clearance (ranking tau 0.96-0.98). Gelatin swelling is only partly
   absorbed (tau 0.60-0.90), so `docs/LAB_PROTOCOL.md` tests for it first, with pre-registered
   predictions and failure criteria. A printed bead design cannot make the burst target pass: an exact
   bound shows it needs lime layers of 0.22 mm or thinner (E17).

![matched budget](runs/v2/figs/bench.png)
![curves](runs/v2/figs/curves.png)
![design space](runs/v2/figs/design_space.png)
![resolution](runs/v2/figs/resolution.png) ![coats](runs/v2/figs/pareto.png)

**New files**

| File | What |
|---|---|
| `aroma_sim.py` (extended) | `chew` (per-material bite factors after t_bite) and `kappa` (fat retention) in `Config`; `literature_config()`. Defaults reproduce v1. |
| `PARAMS.md` | Parameter sources and uncertainty ranges. |
| `common.py` | Targets, `Problem`, metrics (loss, onset, overlap, FDA f2, peak ratio). |
| `designspaces.py` | Fabricability ladder: voxels -> printable bead grid -> K concentric coats (min thickness). (The 4-layer checkpoint structure is in `baselines.py`.) |
| `bilevel.py` | Exact aroma placement (FISTA on a simplex) and the bilevel optimiser. |
| `bench.py`, `rescore.py` | Matched-budget benchmark (random, CMA-ES, BoTorch BO, MLP surrogate, topology, LLM warm starts, ours). |
| `llm_zero_shot.py`, `llm_round2.py` | LLM designs scored as-is, and a second round with simulator feedback. |
| `e1_checkpoint_lit.py`, `e2_ladder.py`, `e4_resolution.py`, `e6_pareto.py`, `robust.py` | Experiments E1, E2, E4, E6, E5. |
| `check_independent.py`, `indep/` | E8: eikonal and cellular-automaton + gel-diffusion solvers. |
| `e2b_ladder.py` | E2b: refinement that simulates the built design and keeps the best. |
| `chance.py` | E9: f2-aware convex dosing (entropic risk, hinge + pass-share search) and the E5 objectives at any t_min. |
| `e10_sensitivity.py`, `e11_measure.py`, `e13_sizes.py` | E10 sensitivity (given-data first-order Sobol), E11 virtual lab, E13 size chart (`--Blam 2`: 2D chart, E13b). |
| `e15_design_space.py` | E15: pass/fail maps over gelatin speed x clearance for each design and chart. |
| `e12_perception.py` | E12: perception model (power law + adaptation), exact inversion, pre-compensated design. |
| `diffusion.py`, `e14_attrib.py` | E14: diffusion-aware transport (exact dosing still applies) and the diffusion/erosion attribution. |
| `export_page_data.py` | Data for the interactive report in `../page/`. |
| `fabricate.py` | E7: coating recipe with per-coat aroma doses; multi-tool ring G-code for bead designs. |
| `scores.py` | A small language for aroma scores (pulse / hold / ramp / decay) that compiles to target curves. |
| `export_curves.py`, `make_figs_v2.py` | Curves for the figures and page; figures in `runs/v2/figs/`. |

Run (GPU optional; set `JAX_PLATFORMS=cpu` without one, and `XLA_PYTHON_CLIENT_PREALLOCATE=false` when torch shares the GPU):

```bash
python bench.py --methods cmaes_bl cmaes random --K 6 --out runs/v2/bench_fast6.jsonl
```

```bash
python rescore.py && python export_curves.py && python make_figs_v2.py
```

## v1 scope decisions (2026-11-17; superseded in v2: bite model and literature rates are now on, see above)

- **No bite model for now.** `Config.chew_boost` defaults to 1.0 (off). The earlier 3x speed-up at 3 s had no
  source; it was a placeholder. The code path stays (`chew_boost`, `t_bite`) so the sensitivity test can switch it
  on, but no headline result uses it. Results from the boosted runs are kept in `runs/baselines_boost3.json`.
- **No FEM / FEniCSx for now.** The simulator and optimizer are grid-based and fully in JAX. A crack rule, if
  needed later, starts from the thin-shell formula in the proposal (Mercade-Prieto et al. 2011), not from a FEM study.
- **Physics considered:** a front receding at each material's speed, aroma released as the solid dissolves
  (mass conserved), one well-mixed mouth-air volume with first-order clearance, axisymmetric geometry.
- **Not considered:** diffusion in intact layers, temperature and melting, saliva flow, swelling, aroma binding,
  cracking, per-compound aroma properties, perception.
- **Placeholders:** isomalt, gelatin and cocoa butter speeds (0.15, 0.08, 0.02 mm/s), clearance (0.2 per s),
  relative aroma amounts (1.0 each).

## Files

| File | What |
|---|---|
| `aroma_sim.py` | Simulator: `Config`, `make_simulator`, metrics (`soft_onset`, `overlap`). |
| `optimize.py` | Target curves, loss, Adam topology optimizer, binarize, report. |
| `baselines.py` | A mixed matrix, B coated particles, C random layered, D Bayesian optimization, E topology optimization. Writes `runs/baselines.json` and `runs/design_<target>_<method>.npz`. |
| `sensitivity.py` | Re-simulates the fixed designs with parameters scaled. Writes `runs/sensitivity.json`. |
| `make_figs.py`, `make_targets_fig.py` | Slide figures (Roboto). |
| `test_aroma_sim.py`, `test_optimize.py` | Analytic, conservation, convergence and gradient tests. |
| `targets/*.json` | Hand-sketched target curves. |

## Set up and run

The `.venv` is not committed (it is about 450 MB). Recreate it with:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Then:

```bash
.venv/bin/python -m pytest -q
```

```bash
.venv/bin/python baselines.py && .venv/bin/python sensitivity.py
```

## Results (no bite model, speeds are placeholders)

Loss, lower is better (`runs/baselines.json`):

| Target | A mixed | B coated | C random | D Bayesian | E topology |
|---|---|---|---|---|---|
| sequential | 0.169 | 0.053 | 0.638 | 0.095 | 0.020 |
| lavender first | 0.219 | 0.057 | 0.513 | 0.058 | 0.014 |
| burst, sustain | 0.358 | 0.090 | 0.890 | 0.106 | 0.023 |

E used about 600 gradient steps and each baseline at most 72 runs with one seed. Topology designs are mostly isomalt (60 to 93% of the volume) when there is no bite.
Onset error for E is 2 s or less on every target and aroma.

## Sensitivity (`runs/sensitivity.json`)

Fixed designs re-simulated with one parameter scaled, mean loss over the three targets. E stays ahead on all
three targets for speeds x0.9 and x1.1, loses one target at x1.3, and loses most targets if a bite of x2 or x3 is added.

| Case | E loss | Best baseline | E wins |
|---|---|---|---|
| nominal | 0.019 | 0.067 (B) | 3/3 |
| all speeds x0.9 / x1.1 | 0.030 / 0.027 | 0.075 / 0.070 (B) | 3/3 |
| all speeds x0.7 / x1.3 | 0.126 / 0.069 | 0.143 / 0.084 | 3/3, 2/3 |
| clearance x0.5 / x2 | 0.081 / 0.023 | 0.128 / 0.057 | 3/3 |
| bite x2 / x3 at 3 s | 0.198 / 0.332 | 0.196 / 0.324 | 1/3 |

Designs were not re-optimized under the perturbed values, so this is a conservative test.

## Re-optimized with a bite (`compare_bite.py`, `runs/baselines_bite2.json`, `runs/baselines_bite3.json`)

Full A to E comparison rerun with the speed-up on after 3 s. E loss against the best baseline:

| Target | no bite | bite x2 | bite x3 |
|---|---|---|---|
| sequential | 0.020 vs 0.053 | 0.015 vs 0.049 | 0.015 vs 0.067 |
| lavender first | 0.014 vs 0.057 | 0.011 vs 0.032 | 0.011 vs 0.020 |
| burst, sustain | 0.023 vs 0.090 | 0.024 vs 0.090 | 0.023 vs 0.103 |

E wins every target at every bite setting. Designs do not transfer: mean loss of E designs optimized for one setting and scored under another
is 0.017 to 0.019 on their own setting and 0.096 to 0.475 on a different one. With a bite the optimizer uses more gelatin and cocoa butter
(isomalt share falls from 0.60 to 0.93 without a bite to 0.16 to 0.57 at x3).
