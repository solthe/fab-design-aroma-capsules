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
Most of what we call flavor is actually aroma, smelled from inside the mouth, and it changes over about a minute.
The structure of a food sets that timing. Just changing the ridges on a potato chip moves its aroma peak from 6 to 12 seconds.
But nobody designs structure for a chosen timing. Timed-flavor gum, for example, is tuned by hand.
Our goal: a 12 mm capsule that tastes of lime first and lavender about 11 seconds later.
Guessing doesn't work: only 1 in 2,000 random capsules gets the timing right.
Sources: Wang et al. 2026 p. 9; US patent 4,485,118 p. 6; sim/runs/v2/e30/checkup.json.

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
In words: find the capsule whose predicted aroma curves are closest to the curves we want.
A capsule is its coats: how thick each one is, what it's made of, and how much of each aroma it holds.
The dissolution speeds of the materials come from the literature.
Rules: every coat is at least 0.3 mm, because that is what dip coating makes, and we get 3,500 simulations.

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
You give it two target curves over 60 seconds and three edible materials: isomalt, which is hard candy, gelatin, and cocoa butter.
It gives back a recipe: a table of coats with thickness, material and aroma amounts, plus the predicted curves and molds to build it.
On the left is the input, on the right the output, for our lime-then-lavender example.

## State of the art
items: sota
seconds: 45
figure: figures/sota_pictured.png
notes:
The closest work is PILL-CoDe: it designs drug pills to release over hours.
Others set a capsule's delay by its wall thickness, tune flavor gum by hand, or get two aromas in sequence by choosing emulsifiers.
None of them designs for a timeline of two aromas over seconds.
So on slide 13 we rebuild their designs, and a PILL-CoDe-style method, inside our simulator and compare fairly.
Sources: Padhy et al. 2026 p. 14; Yoo et al. 2026 p. 6; Carroll et al. 1984 p. 6; Meng et al. 2026; Shen et al. 2026 p. 19.

## The design and its representation
items: representation
seconds: 45
figure: figures/representation.png
text:
- Coat k: thickness, material, 2 doses
- Every vector is a valid capsule
- Doses solved exactly, not searched
notes:
Our capsule is like an onion: five coats around a center.
Each coat has a thickness, a material, and an amount of each aroma.
The search works on 19 numbers, and we chose them so that every set of numbers is a capsule you can actually build.
We don't search the aroma amounts: once the coats are fixed, we can calculate the best amounts exactly.
This is the capsule we ended up with.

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
Here are twelve random capsules from the design space. Every one is buildable.
The thinnest coat, 0.3 mm, is what dip coating makes. Thicker, molded coats make results 3 to 6 times worse.
Five coats is the sweet spot: more coats barely help.
Source: sim/runs/v2/e30 and e32a.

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
How do we predict the aroma curve? Saliva dissolves the capsule from the outside in, faster after the first bite at 3 seconds.
When a coat dissolves, its aroma goes into the air of the mouth, and breathing clears it out over a few seconds.
For round coats this has an exact formula, so one design takes 1.5 milliseconds.
We checked it against a full 3D simulation: they agree, and the gap shrinks as the 3D grid gets finer.
That check also caught a bug in our first solver, so we replaced it.
Source: presentation/data/check_3d.json; E24, E29.

## Performance objectives
items: objectives
seconds: 40
math: L = \sum_a\; \mathrm{mean}_t\,(\Delta\,\mathrm{cum}\,C_a)^2 + \frac{1}{2}\,\mathrm{mean}_t\,(\Delta C_a)^2
figure: figures/objectives_space.png
notes:
We score a design by how far its curves are from the targets.
To call a design a pass, we use the FDA's f2 score for comparing release curves: 50 or more passes. Each aroma must also start and peak within 3 seconds of the target.
In this plot each grey dot is a random design. The shaded square is where both aromas pass. Only 1.5% land there. Ours is the blue point at the top.
Sources: FDA 1997 p. 11-12; presentation/data/perfspace.json.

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
The search has two levels.
Outside, CMA-ES, an evolution strategy, proposes 32 coat layouts at a time. It suits choices like materials, where there are no gradients.
Inside, for each layout, we calculate the best aroma amounts exactly, because the curves depend on them linearly.
That split is the key idea. A run takes about a minute on one processor, and we run 10 seeds.

## Results: the sequential capsule
items: results
seconds: 55
video: figures/results_sequential.mp4 | figures/results_sequential_poster.png
figure: figures/convergence.png | best loss vs. evaluations, 10 seeds
notes:
Here is the result. The capsule dissolves from the outside in, and the curves follow the dashed targets.
Lime arrives at 1 second and lavender at 12.7 seconds, against 11.4 wanted. Both pass f2.
On the right, all 10 runs end almost at the same place.
It still works if every material dissolves 10% faster or slower.
Source: recipes_exact/sequential_K5.json.

## Results: 6–8 coats come within 3–10% of best
items: results
seconds: 35
figure: figures/results_table.png
figure: figures/certificate.png
notes:
The search gives no guarantee it found the best capsule, so we also calculated a lower limit: no capsule of this kind can do better.
Our best designs are within 3 to 10% of that limit.
The limit also tells us what's impossible. The sharp lime burst can't pass with these materials, and lime can never peak before about 3.7 seconds.
Source: sim/runs/v2 bound results.

## Comparison to the state of the art
items: comparison
seconds: 50
figure: figures/comparison_targets.png | we lose only on burst, to Padhy et al. 2026; with 4 doses per coat we win all four
notes:
Same simulator, same budget, 10 runs each.
Earlier designs, like mixing the aroma into one matrix, are 8 to 15 times worse.
Random search is 7 to 36% worse, and searching the aroma amounts instead of calculating them makes some runs 3 to 5 times worse.
PILL-CoDe beats us on one target, the burst, because it can vary the aroma inside a coat. Give our method that same freedom, the light blue bars, and we win all four.
Source: sim/runs/v2/e34/table.md.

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
To sum up: a five-coat dip-coated capsule hits the lime-then-lavender timing, found with 3,500 simulations.
It beats the other methods in 15 of 16 cases, and our best designs come within 3 to 10% of the best possible.
One honest limit: this is all simulation, using dissolution speeds from the literature.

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
So the next steps are clear.
First, measure how fast our three materials really dissolve, and run the design again, which takes about 10 minutes.
Then build the capsule and test our prediction: lavender at 12.7 seconds.
One more lesson: mouths differ, so one capsule works for about 30% of simulated eaters. Offering six sizes raises that to 42%.
Thank you.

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
