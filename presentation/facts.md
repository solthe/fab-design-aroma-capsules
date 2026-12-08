# Facts for the final talk and report (one source of numbers)

Team: Pablo Blasco Fernandez, Sol Choi. Course 6.4420, final presentation and report, Thursday December 10, 2026.
Every number below names its file. `R` = `REPORT.md`, `X` = `sim/EXPERIMENTS.md`, `RW` = `related-work/notes.md`.
Numbers derived by arithmetic give the formula. MISSING = not in the material.

## 1. Motivation [motivation]
- Most of flavour is aroma smelled from inside the mouth (retronasal) and it changes over 30–60 s of chewing
  (proposal.tex §1).
- Structure sets timing: changing only the corrugation of a potato chip moved the fried-aroma peak dominance
  from 6 s (flat) to 10 s (fine) and 12 s (deep) (Wang et al. 2026, CRFS, p. 9; RW).
- Today timing is set by trial and error: timed-flavour gum releases its second flavour only after about
  2–3 min of chewing (Carroll et al., US 4,485,118, 1984, p. 6; RW); layered shells tuned by hand
  (Sadovoy 2013, not yet read: PDF pending).
- Users: food designers, chefs, flavour houses; use case: a 12 mm capsule that tastes of lime first and of
  lavender ~11 s later.
- Stake number: at random, 0 of 2,000 proposal-style 4-layer designs and 1 of 2,000 five-coat designs hit both
  timing windows (onsets and peaks within 3 s) (R §4.3; `sim/runs/v2/e30/checkup.json` map_share: 0.0005).

## 2. Problem statement [problem]
Given two target release timelines C*_a(t), a ∈ {lime, lavender}, t ∈ [0, 60] s (four targets:
sequential, lavender first, burst then sustain, alternating; `sim/targets/*.json`) and the nominal eater's
rates θ, find a capsule of radius R = 6 mm made of K concentric coats, x = (thicknesses h_k, materials
m_k ∈ {isomalt, gelatin, cocoa butter}, aroma doses q_{k,a} ≥ 0), that minimises the curve loss
L(C(x; θ), C*) subject to h_k ≥ t_min = 0.3 mm, Σ h_k = R, Σ_k q_{k,a} = Q_a (fixed total dose per aroma),
with 3,500 forward simulations per run (R §1, §3; `sim/exact_bl.py`).
Pass criteria (proposal, E25): FDA f2 ≥ 50 per aroma; correct order; onsets and peaks within 3 s.

## 3. Input and output [input-output]
- Input: two target curves (60 samples each, 1 s grid, normalised); materials palette with literature rates:
  sucking speeds isomalt 0.005, gelatin 0.08, cocoa butter 0.015 mm/s; chew factors 10×, 1.25×, 2.5× after
  the bite at 3 s; fat retention κ (cocoa butter: lime 0.2, lavender 0.67); clearance λ = 0.2 /s; total dose
  per aroma (R §2; `walkthrough/capsule3d.js` LIT); K, t_min, budget.
- Output: the recipe: K coats surface → core with thickness (mm), material and aroma mass per coat
  (`sim/runs/v2/recipes_exact/*.json`), its predicted curves, onsets, peaks, f2; plus the print kit (moulds as
  STL, build sheet) (`sim/runs/v2/printkit/`), and the spread over 256 simulated eaters.

## 4. State of the art [sota] (RW; numbers checked on the PDF pages given)
| Work | What it does | How we differ | Its number |
|---|---|---|---|
| Padhy et al. 2026, CAD (PILL-CoDe) | differentiable phase-field co-design of 2D pill shape + multi-excipient layout for a release curve | seconds not hours; two aromas + mouth air; discrete coats; exact solver; CMA-ES + QP | normalised RMSE 0.98% multi-material vs 17.4% single (p. 14) |
| Yoo et al. 2026, DDTR | printed PLA/PVA capsule; wall thickness sets lag time (empirical fit) | continuous release over 60 s, physical erosion model, optimised | T_lag 2.51 h at 1.2 mm to 10.35 h at 3.6 mm (p. 6) |
| Madžarević et al. 2019, Pharmaceutics | neural-network surrogate + desirability optimisation of printed tablet composition | physics model, no training data; geometry and coats | f2 prediction vs experiment 52.15 / 44.91 (p. 13) |
| Carroll et al. 1984, US 4,485,118 | gum with a second, encapsulated flavour | coated particles over minutes, no model, no target | second flavour after ~2–3 min (p. 6) |
| Wang et al. 2026, CRFS | chip shape changes aroma timing (measured) | forward observation, no design method | peak dominance 6 / 10 / 12 s (p. 9) |
| Shen et al. 2026, Adv. Sci. | multiscale simulation + deep net predicting retronasal aroma for lamb | forward prediction of a fixed food, no inverse design | held-out R² 0.88 (p. 19); peak at 30 s (p. 6) |
| Souto et al. 2022, Soft Matter | topology optimisation of printed chocolate for fracture/mouthfeel | mechanics of first bite, not release timing | J2/J1 = 14.85 (p. 8), not comparable |
Methods: Hansen 2016 (CMA-ES), FDA 1997 (f2, p. 11–12), Angelopoulos 2021 (Learn-then-Test), Sethian 1996
(fast marching), Sigmund 2001 (99-line topology optimisation).
Pending downloads (not read, cannot be cited with numbers): Meng 2026, Sadovoy 2013, Harrison 1998, Peltier
2026, Miyatake 2026, Li 2025, Mercadé-Prieto 2012, Novák 2018, Gupta 2015, Lee 2018, Saltelli 2010, Moore &
Flanner 1996 (`related-work/DOWNLOADS_TODO.md`).
No prior work reports a result on our metric (f2 vs a prescribed two-aroma timeline in seconds): the
comparison uses (a) the prior DESIGN families evaluated under our model (mixed matrix ≈ gum/emulsion recipes,
coated particle ≈ Sadovoy/Yoo/gum, trial and error = how it is done), and (b) the closest METHOD
(PILL-CoDe-style gradient density optimisation) re-implemented on our solver (E34).

## 5. Design and representation [representation]
- Fixed: sphere R = 6 mm, 3 materials, total dose per aroma (1 unit each; 2 mg in the kit, R §1).
- Varies: K coats (K = 5 deliverable; 4 suffice, E32a); per coat thickness h_k (mm), material m_k, doses
  q_{k,lime}, q_{k,lav}.
- Encoding (`sim/exact_bl.py`, `designspaces.shell_depths`): x ∈ [0,1]^(K−1+3K): K−1 logits → softmax →
  thicknesses with every coat ≥ t_min (valid by construction); 3K material scores → argmax; doses NOT in x:
  solved exactly by a convex QP for each geometry (linear in doses).
- Every x is a valid capsule (no rejection). Not differentiable in materials (argmax); doses exact.
- Cannot express: non-concentric features (covered by 3D voxel representation, E31b: pockets/channels give
  ≤ 0.0001 gain), graded doses within a coat (7–38% gain, logged, not used: a dip bath cannot make them).
- Picture: the sequential recipe drawn as a cross-section with h_k, m_k, q_k labelled.

## 6. Design space [design-space]
- K = 5: 4 continuous depth variables + 5 ternary materials (3^5 = 243 sequences) + 10 dose variables
  (2 equality constraints) → 19-dim search vector, 10 doses by QP.
- Constraints: h_k ≥ 0.3 mm (dip coating; E30: loss flat up to 0.3 mm, moulding at 1.2 mm costs 3.5–6×),
  Σh = 6 mm, doses ≥ 0 and fixed totals. K × t_min ≤ R guarded (ValueError).
- Sampling: uniform in x or scrambled Sobol (E34); 100% feasible by construction.
- Feasible w.r.t. timing: 5 coats random → onset windows 1.1%, peaks 0.4%, both 0.05% (checkup.json map_share).

## 7. Design to performance [mapping]
- Physics: saliva erodes from outside in; front speed v_j(1 + (c_j − 1)σ((t − t_bite)/w)); coat releases dose ∝
  eroded volume R³ − (R − d)³; κ fat retention; one well-mixed mouth-air volume dC/dt = r/V − λC (R §2).
- Exact solver (E29, `sim/shell_exact.py`): closed-form warped clock W_j(t) (softplus), crossing times by
  monotone inverse (bisection), clearance integrated exactly per sub-step (40 per s). ~1.5 ms per design;
  256 eaters in 0.12 s (vmap).
- Checks: vs 3D voxel eikonal solver (E24/E31): seq 0.0222 vs 0.0220, lav 0.0329 vs 0.0333, burst 0.0393 vs
  0.0392, alt 0.0233 vs 0.0234; 3D solver within 0.0035 of closed form at dx 0.1 (first-order convergence);
  vs independent 2D eikonal max diff 0.0014, onsets within 0.19 s (R §2). JS port matches to 2e-6 of peak.
- Correction found by the checks: the first (grid level set) simulator smeared fronts over ~1 mm; buried aroma
  released 3–4 s early; Kendall τ of rankings 0.14 to −0.93; everything recomputed (E29, E30, E30b).
- Noise: deterministic for one eater; eater variability modelled by 256 fresh simulated eaters (log-uniform
  over literature ranges, 10% measurement noise) (R §4.4).

## 8. Performance objectives [objectives]
- Objective: loss L = Σ_a [mean((cumC − cumC*)/max cumC*)² + 0.5 mean((C − C*)/max C*)²] (`optimize.curve_loss`),
  dimensionless, lower is better.
- Reported metrics (constraints for "pass"): FDA f2 = 50 log10(100/√(1 + mean d²)) on cumulative release every
  5 s, pass ≥ 50 per aroma (FDA 1997 p. 11–12); onset (10% of peak) and peak times within 3 s; order.
- Robustness: pass share over 256 fresh eaters (both f2 ≥ 50).
- Caveat: FDA guidance limits points after 85% release to one; our 5 s grid does not apply that rule
  (RW surprise 3). State as "f2-style similarity".

## 9. Inverse design [inverse-design]
- Bilevel: outer CMA-ES (popsize 32, σ0 0.3, box [0,1]; Hansen 2016) over the 19-dim x; inner exact convex QP
  for doses: the curves are linear in the doses (C_a = G_a^T q_a), so per aroma min_q L_a(G_a^T q) s.t. q ≥ 0,
  Σq = Q_a is a convex QP on a scaled simplex, solved by FISTA (projected accelerated gradient, step 1/(1.2 L),
  L by 30 power iterations, 300 iterations; `bilevel.place_aroma`) (R §3, `exact_bl.py`).
- Why: materials discrete and multimodal (243 sequences), cheap evaluations (~4 ms), doses linear → exact.
- Budget: 3,500 designs per run (≈ 1 min CPU), 10 seeds per setting, best kept; 486 E30 core runs.
- Pseudocode: see outline slide 9 / report Algorithm 1.

## 10. Results [results]
- Recipes (K 5, t_min 0.3; best of 10 seeds; `recipes_exact/`):
  | Target | Loss | f2 lime/lav | Onsets (s) | Peaks (s) |
  |---|---|---|---|---|
  | Sequential | 0.0137 | 57 / 75 | 1.0 / 12.7 (target 1.0 / 11.4) | 4 / 20 (target 5 / 20) |
  | Lavender first | 0.0094 | 82 / 60 | 14.3 / 1.0 | 26 / 5 |
  | Burst then sustain | 0.0216 | 46 / 89 | 1.0 / 13.6 | 4 / 26 |
  | Alternating | 0.0201 | 61 / 67 | 1.0 / 16.5 | 6 / 21 |
- Sequential recipe: 0.34 gelatin+lime · 0.44 isomalt (5% lav) · 0.38 isomalt+lav · 4.34 isomalt · core gelatin.
- Seeds: from K 5 up, 10 seeds agree within 0.002 (R §4.1). Convergence: E30 core traces (every 50 evals).
- Coats: loss knee at 4 coats (E32a exhaustive enumeration, 3^K × 64 starts + L-BFGS-B): seq K4 = 0.0137.
- Verification: ±10% each rate, all timing criteria hold, min f2 53.2 (R §4.3); 3D solver agrees (§7).
- Burst fails lime f2 (46): physical bound lime f2 ≤ 47.4 with these materials (E17); aerated gelatin ×3 passes (E32c).
- Eaters: best single capsule passes for 30% [25–34] of 256 fresh eaters; 3×2 size chart 42/41/30% (E30b).
- Fabrication: metered dosing keeps 82–95% pass under 15% thickness CV vs 8–25% with bath dosing (E32b).
- Cracks: crack at bite triples burst/alt loss; robust coats recover 30–65%; sequential +18% only (E31).

## 11. Comparison [comparison]
- Prior design families under our exact model, sequential (`e30/checkup.json` compare):
  mixed matrix 0.211 (f2 22/41), coated particle 0.110 (38/35), trial and error best of 20 random 4-layer
  0.64–0.94, old recipe under exact physics 0.022 (55/71), ours 0.0137 (57/75).
- Same-budget baselines (E34, 3,500 evals, 10 seeds, K 5, exact solver): random+QP, Sobol+QP, CMA-ES without
  QP, PILL-CoDe-style gradient density (20 shells × 0.3 mm, Adam lr 0.1, β 1→64, 3 × 1,150 steps).
  Median loss seq / lav / burst / alt (`sim/runs/v2/e34/summary.json`): ours 0.0138 / 0.0097 / 0.0246 / 0.0216;
  random+QP 0.0148 / 0.0108 / 0.0279 / 0.0294; Sobol+QP 0.0154 / 0.0108 / 0.0284 / 0.0295; CMA-ES no QP
  0.0140 / 0.0104 / 0.0344 / 0.0436; PILL-CoDe-style 0.0224 / 0.0113 / 0.0212 / 0.0515. Ours best in 15/16 cells
  (one-sided Mann-Whitney p ≤ 0.04); exception burst (PILL-CoDe-style 0.0212). With graded doses (4 per coat,
  E30 n4) ours 0.0127 / 0.0086 / 0.0168 / 0.0126 beats it on all 4 (p < 1e-4). f2 pass seeds: ours 10/10/0/10,
  PILL-CoDe-style 10/10/0/0. First untuned PILL-CoDe runs (β→16, lr 0.05, hardened 0.06–0.21) archived in
  `e34/pill_b16_lr005/`.
- 3D voxel check (`presentation/data/check_3d.json`): max curve diff (of larger aroma peak) 4–9% at dx 0.2 →
  1.2–4.5% at 0.1 mm; losses within 0.0006 (burst 0.0210 vs 0.0216).
- Old solver (E3, recorded, not exact): bilevel beat voxel gradient descent, random, BO, LLM-in-the-loop.

## 12. Conclusions / 13. Future work
See R §9–10. Limitations: literature rates (not measured), simple model (uniform erosion, one compartment),
gelatin swelling not absorbed (τ 0.60–0.90), assumed crack distribution, f2 a proxy for perception,
eater population assumed. Next: coupon rate tests; build sequential capsule with the kit; closed-loop dip
dosing; print-aware 3D; widen thickness parametrisation.
