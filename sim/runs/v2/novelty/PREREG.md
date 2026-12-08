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
