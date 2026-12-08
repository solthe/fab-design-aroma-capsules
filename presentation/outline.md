---
title: Programming Aroma in Time: Inverse Design of Timed-Release Edible Capsules
members: Pablo Blasco Fernandez, Sol Choi
course: 6.4420 Computational Design and Fabrication
date: December 10, 2026
figure: figures/title_capsule.png
minutes: 10
---

## Motivation
items: motivation
seconds: 40
figure: figures/motivation_target.png
text:
- Flavour is mostly aroma, timed over **60 s**
- Today: trial and error
- Random designs hit the timing **1 in 2,000**
notes:
Flavour is mostly aroma smelled from inside the mouth, changing over a minute of chewing. Structure sets the timing: changing only the corrugation of a potato chip moves its aroma peak from
6 to 12 s (Wang et al. 2026, CRFS, p. 9). But nobody designs structure for a chosen time: timed-flavour gum
releases a second flavour only after 2 to 3 minutes and is tuned by hand (US patent 4,485,118, p. 6).
Our use case: a 12 mm capsule that tastes of lime first and of lavender about 11 s later.
The stake: of 2,000 random five-coat capsules, only 1 hits both onsets and peaks within 3 s
(sim/runs/v2/e30/checkup.json, map_share 0.0005). Trial and error does not work; computation does.

## Problem statement: input and output
items: problem, input-output
seconds: 55
math: \min_{x \in X}\; L(C(x;\theta),\, C^{*})
math: \mathrm{s.t.}\;\; h_k \geq 0.3\,\mathrm{mm},\;\; \sum_k h_k = 6\,\mathrm{mm},\;\; \sum_k q_{k,a} = Q_a
flow:
- in: Two target curves, 0–60 s
- in: Materials and their rates
- box: Bilevel inverse design, 3,500 simulations
- out: Recipe: coats, materials, doses
- out: Predicted curves, print kit
notes:
Given two target release curves for lime and lavender over 60 s, and the dissolution rates of three edible
materials (isomalt, gelatin, cocoa butter, from the literature), we find a capsule of radius 6 mm made of K
concentric coats: each coat's thickness h, its material, and how much of each aroma it carries. We minimise
the curve loss between the simulated mouth-air concentration and the target, subject to every coat being at
least 0.3 mm (what dip coating can make), the coats filling the capsule, and a fixed total dose per aroma.
Budget: 3,500 simulations per run, 10 seeds. Output: the recipe (a table of coats), its predicted curves,
onsets, f2, and a print kit with moulds. 

## State of the art
items: sota
seconds: 50
table:
| Publication | Does | We differ |
| Padhy et al., CAD 2026 | pills for a release curve | seconds, 2 aromas, coats |
| Yoo et al., DDTR 2026 | wall sets drug lag | whole timeline, optimised |
| Carroll et al., patent 1984 | gum, delayed flavour | modelled, not hand-tuned |
| Shen et al., Adv. Sci. 2026 | simulates food aroma | inverse, not forward |
notes:
Four groups of prior work (related-work/notes.md). The closest method is PILL-CoDe (Padhy et al., CAD 2026):
differentiable phase-field co-design of a 2D pill for a target drug release curve, normalised RMSE 0.98% with
multiple materials vs 17.4% with one (p. 14). Its time scale is hours in the gut, one drug, no mouth, a
continuous density. Yoo et al. 2026 set a pharma capsule's lag time by wall thickness: 2.5 h at 1.2 mm to
10.35 h at 3.6 mm (p. 6), from an empirical fit, no optimisation. In food, timed-flavour gum (Carroll et al.,
patent 1984) releases a second flavour after about 2 to 3 minutes (p. 6), tuned by hand. Shen et al. 2026
simulate aroma release only forward (R2 0.88, p. 19). Nobody reports a
result on our metric (a prescribed two-aroma timeline in seconds), so on the comparison slide we evaluate
their design families under our model and re-implement the PILL-CoDe-style method on our solver.

## Design representation: concentric coats
items: representation
seconds: 50
figure: figures/representation.png
text:
- Coat k: thickness, material, 2 doses
- Every vector is a valid capsule
- Doses solved exactly, not searched
notes:
We design a sphere of radius 6 mm made of K = 5 concentric coats, from the surface inwards; the last fills
the centre. Coat k has a thickness h_k, a material m_k (isomalt, gelatin or cocoa butter) and a dose of each
aroma. The optimiser sees a vector in [0,1]^19: 4 logits mapped by a softmax to thicknesses that are each at
least 0.3 mm (so every vector is a valid capsule) and 15 material scores (argmax). The doses are not searched:
for fixed coats the curves are linear in the doses, so we solve them exactly. The figure is the final
sequential capsule: an outer gelatin coat with lime, two thin isomalt coats with lavender, a 4.3 mm isomalt
spacer and a gelatin core. It cannot express pockets or channels; our 3D study (E31) found those add nothing.

## Design space: 5 coats, 19 search variables
items: design-space
seconds: 40
figure: figures/design_space.png
text:
- 3^5 = **243** material sequences
- Coats ≥ **0.3 mm** (dip coating)
- 100% feasible by construction
notes:
Twelve random designs from the space, same scale (figure drawn from sim/exact_bl.py describe of uniform
samples). Variables: 4 continuous thickness variables, 5 ternary materials (243 sequences), and 10 doses with
2 equality constraints solved inside. 0.3 mm is what dip coating makes; E30: moulding at 1.2 mm costs 3.5-6x. Why 5 coats: the knee of the loss
(E30; exhaustive enumeration E32a shows 4 already suffice for three targets). Every sample is buildable,
but only 0.05% of random designs hit the timing windows.

## Design to performance: exact erosion solver
items: mapping
seconds: 50
flow:
- in: Coats
- box: Front arrival
- box: Released volume
- box: Mouth air
- out: Curves, onsets, f2
figure: figures/mapping_check.png
notes:
Saliva erodes the capsule from outside in. In each material the front moves at the sucking speed, multiplied
by a chew factor after the bite at 3 s. For concentric coats the arrival time has a closed form (a softplus
clock that we invert by bisection), the released dose is the eroded volume, cocoa butter retains part of each
aroma, and the mouth air is one well-mixed volume cleared at 0.2 per second. One design costs about 1.5 ms.
Check (left): the same capsule simulated by an independent 3D voxel eikonal solver; right: the maximum
difference falls with voxel size at first order, 9.2 to 4.5% of the peak for sequential (presentation/data/
check_3d.json). These checks caught a bug in our first grid solver (smeared fronts, aroma 3-4 s early); we replaced it and
recomputed everything (E24, E29).

## Performance objectives
items: objectives
seconds: 40
math: L = \sum_a\; \mathrm{mean}_t\,(\Delta\,\mathrm{cum}\,C_a)^2 + \frac{1}{2}\,\mathrm{mean}_t\,(\Delta C_a)^2
figure: figures/objectives_space.png
notes:
The objective is the curve loss (Delta = difference to the target, normalised by the target's maximum): mismatch of the cumulative release plus half the mismatch of the curve, each
normalised per aroma (sim/optimize.py curve_loss). Pass criteria are constraints we report, not optimise:
FDA f2 similarity of each aroma's cumulative release at least 50 (FDA 1997 guidance, p. 11-12), the right
order, and onsets and peaks within 3 s. The plot is the performance space for the sequential target: 2,000
random designs in grey, the prior design families (mixed matrix, coated particle) in black, ours in blue; the
shaded square is where both aromas pass. The random designs already get exact QP doses; 1.5% of them pass, and
none exceeds lime f2 57.4 (presentation/data/perfspace.json): ours (57.3) sits at that ceiling, set by how fast
gelatin can release lime.

## Inverse design: CMA-ES outside, exact QP inside
items: inverse-design
seconds: 50
pseudocode:
  Input: targets C*, rates, K coats, budget 3,500
  repeat
    CMA-ES proposes 32 coat vectors x
    for each x: simulate unit responses G
      solve doses q by convex QP; score L(G q, C*)
    CMA-ES updates its search distribution
  until 3,500 designs
  Output: best recipe of 10 seeds
loop:
- Propose coats (CMA-ES)
- Simulate unit responses
- Solve doses (convex QP)
- Score the loss
notes:
Materials are discrete and the landscape is multimodal, so a global evolution strategy searches the coats
(CMA-ES, population 32, Hansen 2016). For fixed coats the mouth-air curve is linear in the doses, so the best
doses are a convex QP on a simplex, which we solve exactly with accelerated projected gradient (FISTA, 300
iterations). That split is the core of the method. Budget: 3,500 designs per run, about a minute on one CPU,
10 seeds, keep the best.

## Results: the sequential capsule
items: results
seconds: 55
video: figures/results_sequential.mp4 | figures/results_sequential_poster.png
figure: figures/convergence.png | best loss vs. evaluations, 10 seeds
notes:
Left, the video: the capsule dissolves from the outside in (front depth from the exact solver), and the curves draw
in against the dashed target as each coat goes; the plain isomalt core is what is left at 45 s.
The sequential recipe: lime onset 1.0 s, lavender onset 12.7 s (target 11.4), peaks at 4 and 20 s; f2 57 for
lime and 75 for lavender, both pass (recipes_exact/sequential_K5.json). All four targets: losses 0.0137 /
0.0094 / 0.0216 / 0.0201; three pass f2; burst fails for lime (46, at a proven bound of 47.4, E17). Right: convergence,
median and min-max band over 10 seeds; seeds agree within 0.0002 on sequential. Verification: under +-10%
change of every rate all timing criteria hold (min f2 53), and the 3D solver agrees within 0.0006 in loss.

## Comparison to the state of the art
items: comparison
seconds: 50
figure: figures/comparison_targets.png
notes:
Same exact solver, same budget, 10 seeds each (sim/runs/v2/e34/table.md). Prior design families under our model
(sequential): mixed matrix 0.211, coated particle 0.110, ours 0.0137. Baselines: random and Sobol sampling
with the same exact dose QP are 7 to 36% worse; CMA-ES without the QP has seeds 3 to 5 times worse. The
PILL-CoDe-style gradient method, re-implemented on our solver, is 1.2 to 2.4 times worse on three targets but
beats us on burst (0.021 vs 0.025). Why: its 20 shells carry 20 graded doses. With the same 20 dose regions
our method wins on all four (0.017 vs 0.021 on burst, p < 1e-4). So the representation explains its burst
win; the discrete search plus exact QP explains ours.

## Certified bound: within 3–10% of the best possible
items: results, comparison
seconds: 40
figure: figures/certificate.png
notes:
CMA-ES gives good designs but no guarantee, so we proved a lower bound on the loss of every concentric capsule
with coats of at least 0.3 mm, any number of coats. A convex relaxation of the release, tightened by branch and
bound over the outer coats, with each node bound an exact dual value. Our best designs are within 3.0, 3.5, 2.8
and 9.8 percent of that bound. The 5-coat recipes are within 5 to 9 percent on three targets. Alternating needs
about 8 coats. Checked on 2,400 designs, no violation. The same bound maps which timelines can be made at all
(backup): lime cannot peak before about 3.7 s.

## Conclusions and future work
items: conclusions, future-work
seconds: 40
figure: figures/title_capsule.png
text:
- Five 0.3 mm coats hit a **60 s** timeline
- Beats same-budget baselines in **15 of 16** cases
- Next: measure rates on coupons, build, test
notes:
Answer to the problem: a five-coat, 0.3 mm dip-coated capsule hits the sequential timeline (onsets 1.0 and
12.7 s, f2 57/75) with 3,500 simulations; it beats every same-budget baseline in 15 of 16 cases. What the
evidence does not support: the rates are from the literature, not measured; one capsule fits only 30% of
simulated mouths (a 3x2 size chart reaches 42%); cracks at the bite triple the loss of burst and alternating;
dose must be metered by weight (bath dosing drops pass to 8-25%). Future work, tied to these: measure the
three dissolution speeds and fracture on coupons and re-optimise (10 minutes of compute); build the
sequential capsule with the print kit and compare its onsets with our pre-registered predictions (lavender
onset 12.7 s, p10-p90 8.2-26.8 s); closed-loop dip coating that re-solves doses after each weighed dip.

# Backup

## Backup: one capsule does not fit every mouth
figure: figures/backup_eaters.png
notes:
E30b: 256 fresh simulated eaters, rates log-uniform over literature ranges, 10% measurement noise. Best single
capsule passes for 30% [25-34] of eaters on sequential, 27% on lavender first, 18% on alternating. A 3x2 size
chart (3 gelatin-speed x 2 clearance bands) reaches 42% [38-47], 41% and 30% (sim/EXPERIMENTS.md, E30b).
Learn-then-Test cannot certify a useful pass rate (E26).

## Backup: dose by weight, not by bath
figure: figures/backup_dosing.png
notes:
E32b: 4,096 draws of 15% coat-thickness error. Dosing by bath concentration ties dose to thickness: pass at the
typical eater 8-25%. Metered dose: 82-95%. Build sheets and lab protocol updated.

## Backup: cracks at the bite
figure: figures/backup_cracks.png
notes:
E31: 3D eikonal solver with planar cracks at the bite; crack counts 0-3 with assumed probabilities 25/35/25/15%.
Cracks triple the loss of burst and alternating optima; robust coats recover 30-65%. Sequential is nearly immune.

## Backup: all four recipes
figure: figures/recipes_all.png
notes:
recipes_exact/*.json. Sequential 0.0137 (f2 57/75), lavender first 0.0094 (82/60), burst 0.0216 (46/89),
alternating 0.0201 (61/67).

## Backup: which timelines can be made
figure: figures/timing_map.png
notes:
225 sequential-type targets. Grey: the relaxation's f2 bound is under 50, so no concentric capsule can pass
(all have lime peaking at or before 3.7 s). Blue: a 5-coat capsule passes. One open. The lavender delay never
limits. The proposal's target passes with f2 59.6 and 75.0.

## Backup: every experiment, E0 to E35
table:
| Group | Experiments | Outcome |
| Search, bounds | E1–E3, E16, E34, E35 | QP is key, within 3–10% |
| Fabrication | E4, E6, E7, E32, E33 | 0.3 mm, 4–5 coats |
| Eaters | E5, E9–E15, E20–E28, E30b | 30% one, 42% chart |
| Physics, 3D | E8, E14, E17, E23, E24, E29, E31 | solver fixed |
notes:
The full log with hypotheses, pass/fail targets, results and failures is sim/EXPERIMENTS.md and the report's
appendix (Table A1). Old-solver experiments are recorded and marked; headline results were recomputed exactly.
