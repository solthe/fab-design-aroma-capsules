# Novelty feasibility checks: pre-registration (written 2026-12-08 before any bound/rounding run)

## N1. Convex-relaxation lower bound on the loss of ANY concentric capsule ("physical bound / certificate")
Relaxation (per aroma, decoupled): release per solver sub-step r_j >= 0, sum r_j <= M/V (kappa <= 1),
and r_j <= (M/V) g_j, where g_j is the largest share of a coat of thickness >= h that the fastest material
can erode in sub-step j at any depth the front can have reached (sphere geometry). Every concentric design
(any K, any material sequence, any doses, coats >= h) is feasible for it, so min loss over the relaxation is a
lower bound (LB). Two tiers: "clearance-only" (no rate limit; valid for ANY release mechanism incl. 3D and
cracks) and "speed-limited" (h = 0.3 mm; concentric designs only). LB certified by a Frank-Wolfe duality gap.

- H-N1a (validity, sanity): on the 4 recipes + 200 random designs/eaters, zero constraint violations
  (tolerance 1e-6 relative) and LB <= every design's loss. Fail = any violation.
- H-N1b (tightness, primary): speed-limited LB at the nominal eater is >= 0.8 x the best known loss
  (E32a/E30 K<=8 optimum) on >= 2 of 4 targets, i.e. the known optima are certified within 25% of the global
  optimum over all concentric designs. Fail if ratio best/LB > 1.5 on >= 3 targets (bound useless).
- H-N1c (impossibility): the speed-limited max lime f2 for burst at the nominal eater, h = 0.3 is < 50
  (a proof that no concentric capsule with these materials passes burst; consistent with E17's 47.4).
- H-N1d (population ceiling): share of the 256 fresh eaters (RB.sample_cfgs(256, 2027)) for which the
  speed-limited relaxation allows f2 >= 50 on both aromas is >= 60% for sequential (2x the best single
  capsule's 30%), i.e. the single-capsule limit is not physics. Fail if < 45%.

## N2. Relax-and-round: search-free inverse design
All-gelatin front (closed form) -> relaxed optimal release r_a(t) -> concentration in depth rho_a(d) ->
optimal K-segment piecewise-constant fit by dynamic programming (segments >= 0.3 mm, 0.05 mm grid) ->
exact dose QP on those thicknesses. No sampling, no CMA-ES.
- H-N2: at K = 5 the rounded design is within 20% of the E32a enumerated optimum on >= 2 of 4 targets, in
  < 2 s per target. Fail if > 50% worse on >= 3 targets.

# Round 2 (written 2026-12-08 ~05:30, before any round-2 run except two diagnostics listed here)

Diagnostics seen before writing this section:
- All-gelatin designs of 15-20 uniform 0.3-0.4 mm coats with exact doses do not beat the E32a optima
  (lavender first 0.0099, alternating 0.0155). So the gap to the round-1 bound is not closed by adding coats.
- Per-aroma split of the E32a K = 6 optima: most of the gap is in the EARLY aroma (lavender first: lavender
  0.0080 vs bound 0.0065; alternating: lime 0.0094 vs 0.0074). Reading: the round-1 relaxation lets the first
  release take any shape under the rate cap, while a real outer coat releases a near-constant pulse.

## R2-1. Branch-and-bound bound with exact outer-coat structure
Node = materials and thickness intervals of the outer L coats. While the front is surely inside prefix coat i,
release of aroma a is c_ia * dV_j with dV_j bounded above and below (entry depth and time uncertain within the
node). Elsewhere the round-1 cap applies. Budget sum r <= M and sum of prefix doses <= M. Node bound = convex QP,
solved approximately (PDHG), CERTIFIED by one exact LP (Frank-Wolfe inequality, HiGHS); valid for any iterate.
Global LB = min(best known loss, min over leaves of the partition). Branching on coat 1 (level 1), then coat 2.
- H-R2-1 (coordinator target): best known / LB <= 1.10 on all 4 targets. FAIL if any target > 1.10.
- Secondary: LB rises on every target versus round 1 (any amount); fail if not.

## R2-2. Close the gap from above
Warm starts from relax-and-round (K 3..6, several material sequences) and from the B&B leaves, polished with
L-BFGS-B and exact gradients (e32_gap machinery). H-R2-2: at least one target gets a design better than the
E32a/E30 optimum at the same K by > 1%. (Prediction: fail; E32a was exhaustive over materials.)

## R2-3. Fast relax-and-round with materials
DP vectorized, QP jitted and batched, materials enumerated (3^K) with a front fixed-point. H-R2-3a: < 2 s per
(target, K) after compilation. H-R2-3b: within 10% of the E32a optimum at K = 4..6 on all 4 targets, and within
20% at K = 3. Fail otherwise.

## R2-4. Validity stress test
>= 2,000 designs (K 1-8, coats exactly 0.3 mm, all-isomalt, all-cocoa-butter, random), each of the 256 test
eaters, plus the recipes. Check round-1 caps AND the R2-1 node constraints for the node containing each design.
H-R2-4: zero violations (relative tolerance 1e-6).

## R2-5. Timing map
15 x 15 sequential-type targets: lime peak 2-9 s (sigma 2 s), lavender delay after lime 2-30 s (sigma 4 s),
built like targets/sequential.json. For each: certified f2 upper bound per aroma (round-1 relaxation, h 0.3),
and relax-and-round + polish f2. Prediction (not pass/fail): the "certified impossible" region is the short
lime-peak band (lime peak <= 3 s) and the short-delay band (delay <= 4 s). H-R2-5: the original proposal target
(lime onset 5 s, lavender onset 20 s) is in the achieved-pass region.

## R2-6. Tolerance and eaters for the all-gelatin sequential design
E32b model (15% thickness CV, 2% core), bath vs metered, nominal eater, 4096 draws, and 256 fresh eaters.
H-R2-6: metered P(pass) >= the E30 recipe's 94%, and bath P(pass) >= 2x the recipe's 8%.
