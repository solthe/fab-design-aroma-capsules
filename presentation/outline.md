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
- Goal: lime first, lavender **11 s** later
- Random designs hit the timing **1 in 2,000**
notes:
Flavour is mostly aroma smelled from inside the mouth, changing over a minute. Structure sets the timing:
changing only the corrugation of a potato chip moves its aroma peak from 6 to 12 s (Wang et al. 2026, CRFS, p. 9).
But nobody designs structure for a chosen time: timed-flavour gum releases a second flavour after 2 to 3
minutes and is tuned by hand (US patent 4,485,118, p. 6). Our case, pictured: a 12 mm capsule that tastes of
lime first and of lavender about 11 s later. Of 2,000 random five-coat capsules, only 1 hits both onsets and
peaks within 3 s (sim/runs/v2/e30/checkup.json, map_share 0.0005). Trial and error does not work here.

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
seconds: 45
table:
| Work | Theirs | Ours |
| Padhy et al., CAD 2026 | pill, hours, NRMSE 1% | seconds, 2 aromas |
| Yoo et al., DDTR 2026 | lag 2.5–10 h | full timeline |
| Carroll et al., patent 1984 | gum, 2–3 min, by hand | optimised |
| Shen et al., Adv. Sci. 2026 | forward, R² 0.88 | inverse |
notes:
Closest method: PILL-CoDe (Padhy et al., CAD 2026), differentiable phase-field design of a 2D pill for a drug
release curve over hours, normalised RMSE 0.98% with several materials (p. 14). Yoo et al. 2026 set a capsule's
lag by wall thickness, 2.5 h at 1.2 mm to 10.35 h at 3.6 mm (p. 6), from an empirical fit. Timed-flavour gum
(Carroll et al., US patent 4,485,118, 1984) releases a second flavour after 2 to 3 minutes, tuned by hand (p. 6).
Shen et al. 2026 simulate aroma release forward only (R2 0.88, p. 19). Nobody reports our metric, a two-aroma
timeline in seconds, so on slide 11 we run their design families and a PILL-CoDe-style method on our solver.

## Design representation: concentric coats
items: representation
seconds: 45
figure: figures/representation.png
text:
- Coat k: thickness, material, 2 doses
- Every vector is a valid capsule
- Doses solved exactly, not searched
notes:
A sphere of radius 6 mm made of K = 5 concentric coats, from the surface inwards. The last fills the centre.
Coat k has a thickness h_k, a material (isomalt, gelatin or cocoa butter) and a dose of each aroma. The
optimiser sees 19 numbers in [0,1]: 4 map by a softmax to thicknesses of at least 0.3 mm, so every vector is a
valid capsule, and 15 are material scores. Doses are not searched: the curves are linear in them, so we solve
them exactly. Shown: the final sequential capsule. Pockets and channels cannot be expressed, and our 3D study (E31)
found they add nothing.

## Design space: 5 coats, 19 search variables
items: design-space
seconds: 40
table:
| Variable | Values | Count |
| thickness | ≥ 0.3 mm, sum 6 mm | 4 free |
| material | isomalt, gelatin, cocoa butter | 3⁵ = 243 |
| doses | 2 per coat, solved exactly | 10 |
figure: figures/design_space.png
notes:
Twelve random designs from the space, same scale (sim/exact_bl.py describe of uniform samples). Every one is
buildable: 100% feasible by construction. 0.3 mm is what dip coating makes. Moulding at 1.2 mm costs 3.5 to 6
times in loss (E30). Five coats is the knee of the loss (E30, and E32a shows 4 suffice for three targets). Only
0.05% of random designs hit the timing windows.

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
Saliva erodes the capsule from outside in: in each material the front moves at the sucking speed, times a chew
factor after the bite at 3 s. For concentric coats the arrival time has a closed form, the released dose is the
eroded volume, cocoa butter retains part of each aroma, and the mouth air is one well-mixed volume cleared at
0.2 per second. About 1.5 ms per design. Check: an independent 3D voxel solver agrees (left), and the
difference falls at first order with voxel size, 9.2 to 4.5% of the peak for sequential (right,
presentation/data/check_3d.json). These checks caught a bug in our first grid solver. We replaced it and
recomputed everything (E24, E29).

## Performance objectives
items: objectives
seconds: 40
math: L = \sum_a\; \mathrm{mean}_t\,(\Delta\,\mathrm{cum}\,C_a)^2 + \frac{1}{2}\,\mathrm{mean}_t\,(\Delta C_a)^2
figure: figures/objectives_space.png
notes:
The loss compares the cumulative release and the curve itself with the target, per aroma, normalised by the
target's maximum (sim/optimize.py curve_loss). Pass criteria are reported, not optimised: FDA f2 of each
aroma's cumulative release at least 50 (FDA 1997, p. 11-12), the right order, onsets and peaks within 3 s. The
plot is the performance space for sequential: 2,000 random designs with exact doses in grey, prior design
families in black, ours in blue. The shaded square is where both aromas pass. 1.5% of random designs pass and
none exceeds lime f2 57.4 (presentation/data/perfspace.json). Ours (57.3) sits at that ceiling, set by how fast
gelatin releases lime.

## Inverse design: CMA-ES outside, exact QP inside
items: inverse-design
seconds: 50
pseudocode:
  Input: targets C*, rates, K coats
  repeat until 3,500 designs
    CMA-ES proposes 32 coat vectors x
    for each x: simulate unit responses G
      solve doses q by convex QP
      score loss L(G q, C*)
    CMA-ES updates its search distribution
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
seconds: 65
video: figures/results_sequential.mp4 | figures/results_sequential_poster.png
figure: figures/convergence.png | best loss vs. evaluations, 10 seeds
notes:
Left, the video: the capsule dissolves from the outside in (front depth from the exact solver), and the curves draw
in against the dashed target as each coat goes. The plain isomalt core is what is left at 45 s.
The sequential recipe: lime onset 1.0 s, lavender onset 12.7 s (target 11.4), peaks at 4 and 20 s, f2 57 for
lime and 75 for lavender, both pass (recipes_exact/sequential_K5.json). All four targets: losses 0.0137 /
0.0094 / 0.0216 / 0.0201. Three pass f2, and burst fails for lime (46, at a proven bound of 47.4, E17). Right: convergence,
median and min-max band over 10 seeds. Seeds agree within 0.0002 on sequential. Verification: under +-10%
change of every rate all timing criteria hold (min f2 53), and the 3D solver agrees within 0.0006 in loss.

## Comparison to the state of the art
items: comparison
seconds: 50
figure: figures/comparison_targets.png | with 4 doses per coat, ours is lowest on all four targets
notes:
Same exact solver, same budget, 10 seeds each (sim/runs/v2/e34/table.md). Light blue: ours with 4 doses per coat, dark blue: ours as built, 1 per coat. Prior design families under our model
(sequential): mixed matrix 0.211, coated particle 0.110, ours 0.0137. Baselines: random and Sobol sampling
with the same exact dose QP are 7 to 36% worse. CMA-ES without the QP has seeds 3 to 5 times worse. The
PILL-CoDe-style gradient method, re-implemented on our solver, is 1.2 to 2.4 times worse on three targets but
beats us on burst (0.021 vs 0.025). Why: its 20 shells carry 20 graded doses. With the same 20 dose regions
our method wins on all four (0.017 vs 0.021 on burst, p < 1e-4). So the representation explains its burst
win, and the discrete search plus exact QP explains ours.

## Certified bound: within 3–10% of optimal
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
figure: figures/capsule3d_final.png
text:
- Five coats hit a **60 s** timeline
- Wins **15 of 16**, within **10%** of optimal
- Next: measure rates, build, taste
- Next: a size per eater type
notes:
A five-coat dip-coated capsule hits the sequential timeline (onsets 1.0 and 12.7 s, f2 57/75) with 3,500
simulations. It beats every same-budget baseline in 15 of 16 cases, and the certified bound puts our designs
within 3 to 10% of the best any concentric capsule can do. Limits: the rates are from the literature, not
measured. One capsule fits 30% of simulated mouths. Cracks at the bite triple the loss of burst and
alternating. Dose must be metered by weight. Next: measure the three dissolution speeds and fracture on
coupons and re-optimise (10 minutes of compute). Build the sequential capsule with the print kit and test our
pre-registered prediction (lavender onset 12.7 s, p10-p90 8.2-26.8 s). A 3x2 size chart reaches 42% of eaters.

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
E31: 3D eikonal solver with planar cracks at the bite, crack counts 0-3 with assumed probabilities 25/35/25/15%.
Cracks triple the loss of burst and alternating optima, and robust coats recover 30-65%. Sequential is nearly immune.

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
appendix (Table A1). Old-solver experiments are recorded and marked, and headline results were recomputed exactly.
