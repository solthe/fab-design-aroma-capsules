# E31 pre-registration, written 2026-12-07 23:06, BEFORE any E31 optimisation or evaluation run
(only solver checks had been run: runs/v2/e31/check.log; one exact burst design, nominal + 1 axis crack + 7 random scenarios)

## Baselines
Exact concentric optima from the E30 queue (shell_exact + exact dose QP), K = 5 coats, t_min = 0.3 mm, best seed per target
(runs/v2/e30/core/{seq,lav,bur,alt}_K5_t0.3_n1_s*.json). For E31b also the best exact design at t_min 0.3 for any K <= 8.

## Fracture distribution (training and held-out sets drawn from it; e31_core.py)
- number of cracks at t_bite: P(0,1,2,3) = 0.25 / 0.35 / 0.25 / 0.15. ASSUMPTION: no source found for these numbers; every
  result is also reported per crack count so it can be reweighted.
- orientation: isotropic random normals; offset from centre uniform in [-0.5 R, 0.5 R].
- opening: full (through the capsule) with p = 0.5, else partial: the crack face exists only within depth d_lim ~ U(1, 4) mm of
  the surface (crack started at the incisor indentation and not run through; Agrawal & Lucas 2003, Proc R Soc B 270:1277).
- material: main ("blind") = the crack opens in every material (worst case). Sensitivity ("brittle-only") = it opens only in
  isomalt (fragmentation scales with sqrt(toughness/modulus): glassy isomalt fragments, tough gelatin does not;
  Agrawal et al. 1997, Arch Oral Biol 42:1).
- training set: nominal + (4, 3, 3) scenarios with (1, 2, 3) cracks, seed 1001. Held-out: nominal + (16, 12, 12), seed 2002
  (blind) and the same geometry with brittle-only cracks. Objective = expected loss (weights above, split equally per stratum).

## Hypotheses and pass/fail targets (evaluated at dx 0.1 mm on the HELD-OUT set unless stated)
E31a
- H1 degradation: for burst and alternating, the exact optimum's expected held-out loss >= 2x its nominal loss.
- H2 robust dosing only (coats fixed, doses from the expected-loss QP): expected held-out loss reduced by >= 15% for >= 2 of 4 targets.
- H3 robust coat design (CMA-ES over coats + expected-loss QP): expected held-out loss <= 0.7 x the exact optimum's
  (>= 30% reduction) for burst AND alternating, with its nominal loss rising by <= 0.01 (absolute). Stated in the form asked:
  "the robust design keeps its expected loss within 0.7x of the non-robust design's, while the exact optimum degrades by >= 2x (H1)".
- H4 generalisation: robust design |held-out - training| expected loss <= 20% (relative).
- H5 (exploratory, no threshold): the same comparisons on the brittle-only set; per crack count.
- H6 eaters (64 fresh eaters RB.sample_cfgs(256, 2027)[:64], dx 0.15, nominal + 12 held-out scenarios): the robust design's
  per-eater expected loss is lower than the exact optimum's, paired Wilcoxon p < 0.01, for burst and alternating.
E31b
- H7: the best 3D design (5 coats + octahedral pocket set + radial channel set, min feature 0.3 mm) beats the best exact concentric
  design at t_min 0.3 (any K <= 8) by >= 10% NOMINAL loss on at least one target. Prior expectation: FAIL (concentric coats already
  sequence the aromas; 3D features expose aroma more slowly).
- H8 (exploratory): under the blind fracture distribution a 3D design beats the robust concentric design by >= 10%.
- H9 sanity: every burst design keeps lime f2 <= 56.2 (E17 bound for an instant release); expected <= 47.4 (+-1.5 numerical
  tolerance), the E17 bound for 0.3 mm features.
E31c
- H10: re-simulating the as-built voxelisation of the exported design (0.4 mm raster x 0.3 mm layers) changes the loss by <= 0.005.

## Addendum, written 2026-12-07 23:55, after the first E31c diagnostic and BEFORE any print-aware run
Diagnostic (alternating 3D design s1): as-built at 0.4 x 0.3 mm loses 0.052 (H10 fails for designs optimised on the fine grid);
coats only 0.011; the same design at a 0.2 x 0.2 mm raster 0.0039. New, print-aware optimisation (the as-printed voxels in the
loop: fields sampled at print-cell centres, staircase solid, ink concentrations fixed per region):
- H11a: the printed concentric design (features off, optimised as printed at 0.4 x 0.3 mm) is within 0.005 loss of the exact
  concentric optimum (K5).
- H11b: the printed 3D design beats the printed concentric design on the same printer by >= 10% nominal loss on >= 1 target.
- H11c: re-simulating the exported print-aware design (e31c_fab.py, same raster) reproduces its optimised loss within 0.002.
