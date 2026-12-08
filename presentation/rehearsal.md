# Rehearsal sheet: Programming Aroma in Time

Talk: 15 slides, one per required item (Results has two), 9:30 planned (10 s title included). Limit 10:00. Rehearse with a timer at least twice and finish by 9:30.
Speakers: no split was given, so this sheet assumes Pablo takes slides 1 to 5, Sol slides 6 to 10 and Pablo slides 11 to 15. The hand-offs sit at the section boundaries (after the state of the art and after the inverse design). Change it freely.
Numbers come from `presentation/facts.md`, which lists each source.

## Per slide

| # | Slide | Speaker | s | Clock at end |
|---|---|---|---|---|
| 1 | Title | Pablo | 10 | 0:10 |
| 2 | Motivation | Pablo | 40 | 0:50 |
| 3 | Problem statement | Pablo | 30 | 1:20 |
| 4 | Input and output | Pablo | 30 | 1:50 |
| 5 | State of the art | Pablo | 45 | 2:35 |
| 6 | The design and its representation | Sol | 45 | 3:20 |
| 7 | Design space | Sol | 40 | 4:00 |
| 8 | Design to performance | Sol | 50 | 4:50 |
| 9 | Performance objectives | Sol | 40 | 5:30 |
| 10 | Optimization / inverse design | Sol | 50 | 6:20 |
| 11 | Results: the sequential capsule | Pablo | 55 | 7:15 |
| 12 | Results: within 3–10% of the best possible | Pablo | 35 | 7:50 |
| 13 | Comparison to the state of the art | Pablo | 50 | 8:40 |
| 14 | Conclusions | Pablo | 25 | 9:05 |
| 15 | Future work | Pablo | 25 | 9:30 |

**2. Motivation.** This is the capsule we designed, next to the timeline it should follow. Flavour is mostly aroma, and it changes over a minute of chewing. Chip corrugation alone moves the aroma peak from 6 to 12 s. Today timing is set by trial and error (timed gum, 1984). Of 2,000 random capsules, one hits both onsets and both peaks within 3 s.

**3. Problem statement.** Find the coats, materials and doses whose simulated curves match the two targets. Coats at least 0.3 mm, radius 6 mm, fixed aroma totals.

**4. Input and output.** Input: two target curves over 60 s and three edible materials with literature rates. Output: the recipe, its predicted curves and a print kit. The bottom row shows the sequential example. Budget 3,500 simulations, about one minute on one core.

**5. State of the art.** PILL-CoDe designs pills for a release curve over hours, with a continuous field. Yoo fits wall thickness to drug lag, with no optimisation. Timed gum is hand-tuned. Shen simulates food aroma forward only. Nobody designs a two-aroma timeline in seconds.

*Hand-off (Pablo to Sol):* "Sol will show how we describe a capsule, score it and search."

**6. The design and its representation.** Concentric coats: thickness, material, two doses each. Every search vector gives a valid capsule. Doses are solved exactly, not searched. It cannot express pockets or channels, and our 3D study says they add almost nothing.

**7. Design space.** 243 material sequences times 4 thicknesses = 19 search variables. 0.3 mm comes from dip coating. All samples are feasible, few are well timed.

**8. Design to performance.** Saliva erodes the capsule from the outside, faster after the bite. A closed-form solver gives the curves in 1.5 ms. An independent 3D voxel solver converges to it at first order, with losses within 0.0006. Our first simulator smeared fronts, and we recomputed everything after finding that.

**9. Performance objectives.** The loss compares the cumulative and the pointwise curves. We also report FDA f2 (pass at 50 or more). In the plot, no random design passes lime f2 much above 57, and our star sits in the pass box.

**10. Optimization / inverse design.** CMA-ES proposes coats. The curves are linear in the doses, so a convex QP finds the best doses exactly. That split is the key idea.

*Hand-off (Sol to Pablo):* "Pablo will show what the search found."

**11. Results: the sequential capsule.** The video shows the capsule dissolving while its curves draw in against the target. Lime at 1.0 s, lavender at 12.7 s against 11.4 s targeted, f2 57 and 75. Holds under ±10% of every rate (min f2 53). Ten seeds end within 0.0002 of each other. Three of four targets pass. Burst cannot pass with these materials, and we proved the bound.

**12. Results: within 3–10% of the best possible.** Left, the final numbers of all four recipes. CMA-ES gives no guarantee, so we proved a lower bound on the loss of any concentric capsule with coats of at least 0.3 mm. Our best designs are within 3–10% of it (5-coat recipes within 5–9% on three targets, alternating needs about 8 coats). The same bound shows lime cannot peak before about 3.7 s (backup: timing map).

**13. Comparison to the state of the art.** Same budget, 10 seeds, same solver. Best in 15 of 16 cases. PILL-CoDe-style wins burst because its 20 shells carry graded doses. With 4 doses per coat (light blue) we beat it on all four targets.

**14. Conclusions.** A designed 60 s timeline from five dip-coatable coats. Best in 15 of 16 same-budget cases, and within 10% of the best any concentric capsule can do. The limit: all of it is simulation with literature rates.

**15. Future work.** Measure the rates on coupons, re-optimise in ten minutes, build with the print kit and taste against our registered prediction (lavender onset 12.7 s). One capsule fits 30% of simulated eaters, and a 3x2 size chart reaches 42%.

## Likely questions

1. **Is the simulator right?** It agrees with an independent 3D voxel solver, converging at first order to within 0.0006 in loss, and with the analytic sphere. It is still a model with literature rates, so the lab test is the real check. *Slide 8.*
2. **Could the optimiser exploit a model error?** The recipes keep their timing under ±10% of every rate and on the 3D solver. Over 256 simulated eaters the sequential capsule passes for 30%, which is the honest number. *Backup: one capsule does not fit every mouth.*
3. **Why CMA-ES and not gradients?** Materials are discrete and the loss has many minima. A PILL-CoDe-style gradient method lost in 15 of 16 cases, mostly when hardening its soft materials. *Slide 13.*
4. **How many evaluations, and what would random sampling need?** 3,500 per seed. Random or Sobol sampling with the same dose QP is 7–15% worse on three targets and 36% on alternating, so most of the gain comes from the exact doses. *Slide 13.*
5. **Is the best run typical?** On sequential the 10 seeds end within 0.0002 of each other. An exhaustive search over all 243 material sequences found the same optimum. *Slide 11.*
6. **What can the representation not express?** Pockets, channels, and doses graded inside a coat. 3D features matched but did not beat 8 concentric coats. Graded doses help 27% but cannot be dip-coated. *Slide 6.*
7. **Manufacturing tolerances?** With 15% thickness error, dosing from a bath drops pass probability to 8–25%, and weighing each coat's aroma keeps it at 82–95%. Onsets stay within 1 s. *Backup: dose by weight.*
8. **What happens when the capsule cracks at the bite?** The burst and alternating optima lose about 3×. The sequential recipe changes 18%, because its buried lavender sits in slow isomalt. *Backup: cracks.*
9. **Why does burst fail?** No release schedule from these materials can exceed lime f2 47.4. Gelatin whipped to 3× speed would pass, so it is a material to measure. *Slide 11.*
10. **Is f2 the right metric?** It is the FDA dissolution metric applied to mouth-air release, an f2-style score, not regulatory. It measures concentration, not perception, and designing for a perception model did not lower the perceived loss. *Slide 9.*
11. **What did the AI tools do, and how did you check them?** They wrote code and ran experiments. Every result was checked against an independent solver or an exhaustive search, and failures are kept in the log (E0–E34). *Backup: every experiment.*
12. **What surprised you most?** Our first solver's smearing changed design rankings (Kendall τ as low as −0.93). We found it with the 3D solver, wrote an exact one and recomputed everything. *Slide 8.*

13. **Is your optimiser finding the optimum?** A certified lower bound (convex relaxation plus branch and bound, each node an exact dual value) puts our best designs within 3–10% of the best any concentric capsule can do. It was checked on 2,400 designs with no violation. *Slide 12.*

## Coverage

| Required item (instructor's order) | Slide |
|---|---|
| 1. Motivation | 2 |
| 2. Problem statement | 3 |
| 3. Input and output | 4 |
| 4. State of the art | 5 |
| 5. The design and its representation | 6 |
| 6. Design space | 7 |
| 7. Design to performance | 8 |
| 8. Performance objectives | 9 |
| 9. Optimization / inverse design | 10 |
| 10. Results | 11, 12 |
| 11. Comparison to the state of the art | 13 |
| 12. Conclusions | 14 |
| 13. Future work | 15 |
