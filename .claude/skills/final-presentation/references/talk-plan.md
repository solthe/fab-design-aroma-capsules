# Talk plan: 10 minutes or less

The talk follows the order of the required items. Each slide carries one item (two on slides 3 and 12) and one
visual. The title of each slide names its item, so that graders find every item at a glance.

## The 10-minute plan (12 slides, 575 seconds)

| # | Title | Items | The visual | Seconds |
|---|---|---|---|---|
| 1 | Project name | (title slide) | project name, project members; a picture of the final design | 10 |
| 2 | Motivation | motivation | the object in use, or the problem it solves; one number for the stakes | 40 |
| 3 | Problem statement: input and output | problem, input-output | the problem as a formula (`math:`) and an inputs -> method -> outputs diagram (`flow:`) | 60 |
| 4 | State of the art | sota | a 3 to 4 row table of actual publications (authors, year, venue), what each does, how ours differs, its number; or prior designs pictured beside ours with their publications | 55 |
| 5 | Design representation | representation | one design with its representation drawn on it (labeled parameters, graph, mesh) | 50 |
| 6 | Design space | design-space | a gallery of sampled designs; a small table of the variables and ranges | 45 |
| 7 | Design to performance | mapping | the pipeline as a `flow:` diagram (design -> mesh -> solver -> metrics) and one plot that checks the model | 55 |
| 8 | Performance objectives | objectives | the performance space: sampled designs on the metric axes, feasible region, direction of improvement | 40 |
| 9 | Inverse design | inverse-design | high-level pseudocode of the algorithm (`pseudocode:`, 5 to 8 lines) beside the loop diagram (`loop:`) | 55 |
| 10 | Results | results | the final design(s) pictured, and the convergence curve with bands over repeats | 70 |
| 11 | Comparison to the state of the art | comparison | one plot or table: your method, baselines with the same budget, the state of the art; one line on which difference explains the gap | 55 |
| 12 | Conclusions and future work | conclusions, future-work | the final design and 2 to 3 short bullets for each | 40 |
|  | Backup | | slides for the likely hard questions (not counted in the time) | |

If the project has more than one algorithm (say, generating the dataset and optimizing), show the main one on
slide 9 and the others in backup; every algorithm the talk relies on gets pseudocode somewhere.

Use the item names as titles, or the item name and a few words: "Design space: 5 parameters",
"Results: 40 tests, 5 seeds". Keep titles to one line.

## If the slot is shorter

Keep every item, and merge slides rather than drop items.

8 minutes (10 slides, about 450 seconds): merge 5 and 6 into "Design representation and design space"
(the design with its parameters on the left, a gallery on the right), and merge 7 and 8 into
"Design to performance and objectives" (the pipeline above, the performance space below or beside it).

6 minutes (8 slides, about 340 seconds): in addition, merge 10 and 11 into "Results and comparison to the state of
the art" (the convergence plot with baselines and the state of the art on the same axes, and the final design), and
merge 2 into 3 ("Motivation and problem statement").

## Timing rules

- Speakers say about 130 to 150 words a minute. 45 seconds is about 100 words of speaker notes.
- The title slide takes 10 seconds: names and project, nothing else.
- Results and comparison get the most time. If the talk runs long, cut words in the middle slides; do not cut
  the results or rush them.
- Finish by 9:30 in rehearsal; talks are always longer in the room.
- Hand-offs between speakers at section boundaries (after 4, after 9), not in the middle of an item.
- During questions, leave the conclusions slide up; jump to a backup slide when a question needs it.
