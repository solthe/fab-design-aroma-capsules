# Timed aroma capsules: simulator and topology optimizer

Differentiable 2D (axisymmetric) dissolution simulator in JAX, a topology optimizer that turns two sketched
release curves into a capsule map, five-way baseline comparison, and a sensitivity test.

## Scope decisions (2026-11-17)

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
