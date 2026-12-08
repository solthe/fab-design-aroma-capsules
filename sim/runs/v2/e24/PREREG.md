# E24 targets, written 2026-12-07 20:31 BEFORE the full validation finished and BEFORE any fracture run

Context: a quick validation run (validate_quick.log) had already shown that 3D and 2D aroma_sim at dx 0.15 differ
by more than 0.003 in loss; these targets were fixed after that run but before the full runs.

Hypotheses / pass-fail targets
- V1 analytic: 3D released-fraction error vs. closed form < 0.005 at dx <= 0.1 mm, first-order convergence (error halves per halving of dx).
- V2 grid convergence: 3D loss on the 5-coat recipes changes by < 0.001 between the two finest grids.
- V3 agreement (task target): on the same concentric designs, |loss_3D - loss_2D| < 0.003, where 2D is (a) aroma_sim as used by the
  optimisers (dx 0.15) and (b) the converged axisymmetric reference (independent 2D eikonal; aroma_sim at finest dx).
  Expected from the quick run: (a) FAILS, because aroma_sim at dx 0.15 is not converged; (b) passes.
- D1 fracture demo: a clean fracture plane opened at the bite (3 s) changes the onset of the inner aroma by MORE than 2 s, or
  the loss by more than 0.01, for at least half of the 8 designs (4 recipes + best cmaes_bl per target). If not, the 2D
  bite-as-speed-up model is adequate for these designs.
- D2 (exploratory, no threshold): exact re-dosing for a known fracture recovers part of the loss.
