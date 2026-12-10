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
- Flavor is mostly aroma, timed over **60 s**
- Goal: lime first, lavender **11 s** later
- Random designs hit the timing **1 in 2,000**
notes:
Flavor is mostly aroma smelled from inside the mouth, changing over a minute. Structure sets the timing:
changing only the corrugation of a potato chip moves its aroma peak from 6 to 12 s (Wang et al. 2026, CRFS, p. 9).
But nobody designs structure for a chosen time: timed-flavor gum releases a second flavor after 2 to 3
minutes and is tuned by hand (US patent 4,485,118, p. 6). Our case, pictured: a 12 mm capsule that tastes of
lime first and of lavender about 11 s later. Of 2,000 random five-coat capsules, only 1 hits both onsets and
peaks within 3 s (sim/runs/v2/e30/checkup.json, map_share 0.0005). Trial and error does not work here.

## Problem statement
items: problem
seconds: 30
math: \min_{x \in X}\; L(C(x;\theta),\, C^{*})\quad \mathrm{within}\ 3{,}500\ \mathrm{simulations}
math: \mathrm{s.t.}\;\; h_k \geq 0.3\,\mathrm{mm},\;\; \sum_k h_k = 6\,\mathrm{mm},\;\; \sum_k q_{k,a} = Q_a
table:
| Symbol | Meaning |
| x | coats: thickness h, material, doses q |
| C* | target lime and lavender curves |
| θ | dissolution rates (literature) |
notes:
Find a capsule x, its coats, their materials and their aroma doses, whose simulated mouth-air curves C match the
two target curves C* as closely as possible. Theta are the dissolution rates of the three materials, from the
literature. Constraints: every coat at least 0.3 mm (what dip coating makes), the coats fill the 6 mm radius,
and each aroma has a fixed total dose. Budget: 3,500 simulations per run.

## Input and output
items: input-output
seconds: 30
flow:
- in: Two target curves, 0–60 s
- in: Materials and their rates
- box: Inverse design, 3,500 simulations
- out: Recipe: coats, materials, doses
- out: Predicted curves, print kit
figure: figures/io_example.png
notes:
Input: two target release curves over 60 s and three edible materials (isomalt, gelatin, cocoa butter) with
literature rates. Output: the recipe, a table of coats with thickness, material and doses, its predicted curves,
onsets and f2, and a print kit with molds. Below, the sequential example: input on the left, output on the right.
Budget: 3,500 simulations per run, 10 seeds.

## State of the art
items: sota
seconds: 45
table:
| Work | Theirs | Ours |
| Padhy et al., CAD 2026 | pill, hours, NRMSE 1% | seconds, 2 aromas |
| Yoo et al., DDTR 2026 | lag 2.5–10 h | full timeline |
| Carroll et al., patent 1984 | gum, 2–3 min, by hand | optimized |
| Meng et al., FH 2026 | order by emulsifier | designed |
notes:
Closest method: PILL-CoDe (Padhy et al., CAD 2026), differentiable phase-field design of a 2D pill for a drug
release curve over hours, normalized RMSE 0.98% with several materials (p. 14). Yoo et al. 2026 set a capsule's
lag by wall thickness, 2.5 h at 1.2 mm to 10.35 h at 3.6 mm (p. 6), from an empirical fit. Timed-flavor gum
(Carroll et al., US patent 4,485,118, 1984) releases a second flavor after 2 to 3 minutes, tuned by hand (p. 6).
Shen et al. 2026 simulate aroma release forward only (R2 0.88, p. 19). Meng et al. 2026 get two aromas in sequence from emulsifiers that break down in saliva at different rates, with no model. Nobody reports our metric, a two-aroma
timeline in seconds, so on slide 13 we run their design families and a PILL-CoDe-style method on our solver.

## The design and its representation
items: representation
seconds: 45
figure: figures/representation.png
text:
- Coat k: thickness, material, 2 doses
- Every vector is a valid capsule
- Doses solved exactly, not searched
notes:
A sphere of radius 6 mm made of K = 5 concentric coats, from the surface inward. The last fills the center.
Coat k has a thickness h_k, a material (isomalt, gelatin or cocoa butter) and a dose of each aroma. The
optimizer sees 19 numbers in [0,1]: 4 map by a softmax to thicknesses of at least 0.3 mm, so every vector is a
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
buildable: 100% feasible by construction. 0.3 mm is what dip coating makes. Molding at 1.2 mm costs 3.5 to 6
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
figure: figures/mapping_check.png | deterministic, 1.5 ms per design, 3D check converges at first order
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
The loss compares the cumulative release and the curve itself with the target, per aroma, normalized by the
target's maximum (sim/optimize.py curve_loss). Pass criteria are reported, not optimized: FDA f2 of each
aroma's cumulative release at least 50 (FDA 1997, p. 11-12), the right order, onsets and peaks within 3 s. The
plot is the performance space for sequential: 2,000 random designs with exact doses in gray, prior design
families in black, ours in blue. The shaded square is where both aromas pass. 1.5% of random designs pass and
none exceeds lime f2 57.4 (presentation/data/perfspace.json). Ours (57.3) sits at that ceiling, set by how fast
gelatin releases lime.

## Optimization / inverse design: CMA-ES + QP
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
seconds: 55
video: figures/results_sequential.mp4 | figures/results_sequential_poster.png
figure: figures/convergence.png | best loss vs. evaluations, 10 seeds
notes:
Left: the capsule dissolves from the outside in, and its curves draw in against the dashed target.
The sequential recipe: lime onset 1.0 s, lavender onset 12.7 s (target 11.4), peaks at 4 and 20 s, f2 57 for
lime and 75 for lavender, both pass (recipes_exact/sequential_K5.json). Three of four targets pass f2, and burst cannot (next slide). Right: convergence,
median and min-max band over 10 seeds. Seeds agree within 0.0002 on sequential. Verification: under +-10%
change of every rate all timing criteria hold (min f2 53), and the 3D solver agrees within 0.0006 in loss.

## Results: 6–8 coats come within 3–10% of best
items: results
seconds: 35
figure: figures/results_table.png
figure: figures/certificate.png
notes:
Left, the final numbers: three of the four recipes pass f2, and burst cannot pass with any concentric capsule. CMA-ES gives no guarantee, so we proved a lower bound on the loss of every concentric capsule with coats of at
least 0.3 mm, any number of coats: a convex relaxation, tightened by branch and bound over the outer coats. Our
best designs are within 3.0, 3.5, 2.8 and 9.8 percent of it. The 5-coat recipes are within 5 to 9 percent on
three targets, and alternating needs about 8 coats. Checked on 2,400 designs, no violation. Backup: the same
bound shows lime cannot peak before about 3.7 s.

## Comparison to the state of the art
items: comparison
seconds: 50
figure: figures/comparison_targets.png | we lose only on burst, to Padhy et al. 2026; with 4 doses per coat we win all four
notes:
Same exact solver, same budget, 10 seeds each (sim/runs/v2/e34/table.md). Dark blue: ours as built, light blue: 4
doses per coat. Prior design families (sequential): mixed matrix 0.211, coated particle 0.110, our best recipe 0.0137 (median of 10 seeds 0.0138). Baselines: random and Sobol sampling
with the same exact dose QP are 7 to 36% worse. CMA-ES without the QP has seeds 3 to 5 times worse. The
PILL-CoDe-style gradient method, re-implemented on our solver, is 1.2 to 2.4 times worse on three targets but
beats us on burst (0.021 vs 0.025). Why: its 20 shells carry 20 graded doses. With the same 20 dose regions
our method wins on all four (0.017 vs 0.021 on burst, p < 1e-4). So the representation explains its burst
win, and the discrete search plus exact QP explains ours.

## Conclusions
items: conclusions
seconds: 25
figure: figures/capsule3d_final.png
text:
- Five coats hit a **60 s** timeline
- Beats baselines in **15 of 16**
- 6–8 coats: within **10%** of best possible
- Simulation only: rates not yet measured
notes:
A five-coat dip-coated capsule hits the sequential timeline (onsets 1.0 and 12.7 s, f2 57 and 75) with 3,500
simulations. It beats every same-budget baseline in 15 of 16 cases, and the certified bound puts our best designs, with 6 or 8 coats,
within 3 to 10% of the best any concentric capsule can do (5-coat recipes: 5 to 9% on three targets, 53% on alternating). All of this is in simulation, with rates from the literature.

## Future work
items: future-work
seconds: 25
flow:
- in: Measure rates
- box: Re-optimize
- box: Build (print kit)
- out: Taste vs. prediction
figure: figures/future_eaters.png
notes:
Limits set the next steps. The rates are from the literature, not measured, so we measure the three dissolution
speeds and fracture on coupons and re-optimize. Then we build the sequential capsule with the print kit and test
our pre-registered prediction, lavender onset 12.7 s (p10 to p90, 8.2 to 26.8 s). One capsule fits 30% of
simulated eaters, and a 3x2 size chart reaches 42%.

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
225 sequential-type targets. Gray: the relaxation's f2 bound is under 50, so no concentric capsule can pass
(all have lime peaking at or before 3.7 s). Blue: a 5-coat capsule passes. One open. The lavender delay never
limits. The proposal's target passes with f2 59.6 and 75.0.

## Backup: references
table:
| Mouth and model | State of the art | Search and scoring |
| Wang et al., CRFS 2026 | Padhy et al., CAD 2026 | Hansen, arXiv 2016 |
| Peltier et al., bioRxiv 2026 | Yoo et al., DDTR 2026 | FDA guidance 1997 |
| Sethian, PNAS 1996 | Carroll et al., 1984 | Angeris et al., arXiv 2018 |
| Shen et al., Adv. Sci. 2026 | Meng et al., FH 2026 | Angelopoulos et al., 2021 |
notes:
Full references (all downloaded in related-work/papers; the report cites 24 works).
Padhy, R. K., Chandrasekhar, A., Mirzendehdel, A. M. PILL-CoDe: Inverse design of polypills via automatic differentiation for prescribed drug-release kinetics. Computer-Aided Design 199, 104136 (2026). doi:10.1016/j.cad.2026.104136
Yoo, S.-D., An, Y., Kim, G., Shin, B. S., Shin, S. A multi-compartment pulsatile drug delivery system for sequential release: in vitro and in vivo evaluation. Drug Delivery and Translational Research 16, 3804-3816 (2026). doi:10.1007/s13346-026-02071-3
Carroll, T. J., Feinerman, D., Huzinec, R. J., Piccolo, D. J. Gum composition with plural time releasing flavors and method of preparation. US Patent 4,485,118 (1984).
Shen, C. et al. Multiscale Coupling From Mastication to Retronasal Aroma Perception: The PG-DTCFN Model and Multiphysics Simulation. Advanced Science 13 (2026). doi:10.1002/advs.76523
Meng, W., Chen, J., Yang, K., Zhu, Y. Controlled oral destabilization of food emulsions for sequential aroma release and profiled flavour perception. Food Hydrocolloids 172, 111929 (2026). doi:10.1016/j.foodhyd.2025.111929
Wang, Y. et al. Structural design dictates flavor release kinetics in potato chips: Unraveling the mechanism by integrated temporal sensory and chemical analysis. Current Research in Food Science 12, 101432 (2026). doi:10.1016/j.crfs.2026.101432
Peltier, C., Mourabit, O., Coulibaly, K., Andriot, I., Trelea, I. C. Modeling aroma release during in vivo food oral processing using digimouth. bioRxiv (2026). doi:10.64898/2026.10.01.755679
Sethian, J. A. A fast marching level set method for monotonically advancing fronts. PNAS 93(4), 1591-1595 (1996). doi:10.1073/pnas.93.4.1591
U.S. FDA, CDER. Guidance for Industry: Dissolution Testing of Immediate Release Solid Oral Dosage Forms (1997).
Hansen, N. The CMA Evolution Strategy: A Tutorial. arXiv:1604.00772 (2016).
Angeris, G., Vučković, J., Boyd, S. Computational Bounds for Photonic Design. arXiv:1811.12936 (2018).
Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., Lei, L. Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control. arXiv:2110.01052 (2021).

## Backup: every experiment, E0 to E35
table:
| Group | Experiments | Outcome |
| Search, bounds | E1–E3, E16, E34, E35 | QP is key, 6–8 coats within 10% |
| Fabrication | E4, E6, E7, E32, E33 | 0.3 mm, 4–5 coats |
| Eaters | E5, E9–E15, E20–E28, E30b | 30% one, 42% chart |
| Physics, 3D | E8, E14, E17, E23, E24, E29, E31 | solver fixed |
notes:
The full log with hypotheses, pass/fail targets, results and failures is sim/EXPERIMENTS.md and the report's
appendix (Table A1). Old-solver experiments are recorded and marked, and headline results were recomputed exactly.
