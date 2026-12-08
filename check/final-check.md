# Final check, 2026-12-08

## Verdict
Ready to submit. All 13 required items are in the talk and in the report, in the required order, and every rule
passes. The fixes from this check are already made (list below). What is left is outside the files: rehearse to
under 10 minutes, and confirm the speaker split with Sol.

## What was fixed in this check
1. **INCORRECT, report references [7], [8].** Internal notes printed in the bibliography ("sources.py check cannot
   match the title"). Moved to non-printing `comment` fields in `related-work/references.bib`. Rebuilt.
2. **WEAK, submission README.** "Reproduce" showed a demo and an old benchmark, not how to get the report's
   results. Rewritten: one row per result (recipes, comparison, bound, timing map, 3D check, eaters, print kit)
   with its command and output, then figures, report and deck. Verified: `e34_analyse.py` and
   `e30_core_analyse.py` regenerate their outputs byte for byte, and a fresh `sequential` K 5 seed 0 run gives
   the stored loss 0.013834 and f2 57.3 / 74.0 exactly.
3. **INCORRECT, `sim/requirements.txt`.** Pinned jax 0.4.30 and missed cma, scikit-learn, trimesh, manifold3d.
   Re-pinned to the versions the results were computed with. Optional packages in `requirements-extra.txt`.
4. **WEAK, presentation scripts.** Absolute paths to this machine in make_figs, add_qr, check_3d and
   render_capsule3d. Now relative to the script.
5. **WEAK, talk timing.** Notes took 9:34 against the 9:30 aim. Trimmed slides 11 and 13 to 9:14.
6. Earlier today: final-numbers table (slide 12), limitations (slide 14), where we lose (slide 13), cost and
   accuracy of the mapping (slide 8), "the nominal and 256 test eaters" (report 4.5).

## Required items

| Item | Talk | Report |
|---|---|---|
| Motivation | OK, slide 2 (1 in 2,000 random designs hit the timing) | OK, 1 Motivation |
| Problem statement | OK, slide 3 (formula, 0.3 mm, 6 mm, Q_a) | OK, 1 Problem statement, Eq. 10 |
| Input and output | OK, slide 4 (flow + sequential example, 3,500 simulations) | OK, 1 Input and output |
| State of the art | OK, slide 5 (4 publications, their numbers, ours) | OK, 2.1, all cited works downloaded |
| Design and representation | OK, slide 6 (final design with h_k, materials; limits in notes) | OK, 4.1, Eq. 1-2, Fig. 2 |
| Design space | OK, slide 7 (variables table, gallery of 12; feasible 100%, timing 0.05% in notes) | OK, 4.2, Table 1, Fig. 3 |
| Design to performance | OK, slide 8 (pipeline, 3D check, 1.5 ms, deterministic) | OK, 4.3, Eq. 4-7, Fig. 4 |
| Performance objectives | OK, slide 9 (loss formula, f2 space, pass region, direction) | OK, 4.4, Eq. 8-9, Fig. 5 |
| Optimization / inverse design | OK, slide 10 (pseudocode, loop, budget) | OK, 4.5, Algorithms 1-2 |
| Results | OK, slides 11-12 (video, convergence of 10 seeds, final-numbers table, bound) | OK, 5, Table 3, Figs. 6-9 |
| Comparison to the state of the art | OK, slide 13 (same budget, 10 seeds, where we lose and why) | OK, 6, Table 4, Fig. 10 |
| Conclusions | OK, slide 14 (numbers, limitation) | OK, 8 (numbers, limitations paragraph) |
| Future work | OK, slide 15 (tied to the rates limitation) | OK, 9 |

## Rules

| Rule | Value | Pass |
|---|---|---|
| Talk length | notes 9:14 at 140 wpm | pass (rehearse) |
| Title slide: title and all members | both names | pass |
| Minimal text | at most 25 bullet words a slide | pass |
| Pseudocode | slide 10 | pass |
| Fonts | 18 pt floor | pass |
| Main slides | 15 (13 items, title, 2 results) | warn, set by the required items |
| LaTeX, one file per section, BibTeX | 11 files in `report/sections/`, plainnat | pass |
| Abstract under 150 words | 128 (131 counting hyphen parts) | pass |
| Introduction ends with contributions | 6 bullets | pass |
| Overview before details | 3 Method overview before 4 | pass |
| Results, comparison, ablations | 5, 6, 7 | pass |
| Cited works downloaded | 14 of 14 | pass |
| Uncited BibTeX entries | 12 (not printed) | warn only |

## Numbers
compare_numbers.py: every number traces to a results file, except the course number, the patent number and a
range in the log. The near-misses are different quantities: 0.0137 (best of 10 seeds) against 0.0138 (median of
10 seeds), and 57.3 (ours) against 57.4 (the ceiling over random designs).

## Not checked
- The talk's real duration: only a rehearsal measures it.
- The full reruns of E30 (480 runs) and E34 (120 runs): one seed was rerun and matched exactly.
