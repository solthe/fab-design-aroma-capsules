# What to check, item by item

For each line, look at the talk (slide text, the rendered slide, the speaker notes) and at the report (the
section's .tex and the PDF page), and give one verdict per place:

- **OK**: stated precisely, with the evidence named. Quote the words or the number that make it OK.
- **WEAK**: present but vague, unsupported, or hard to find (no number, no units, no figure, wrong slide title).
- **MISSING**: not there.
- **INCORRECT**: contradicts the team's own files, the other document, the cited source, or itself.

Never mark OK from a title alone. A slide titled "State of the art" that names no publication is WEAK.

## The 13 required items (talk and report)

| Item | OK means | Typical findings |
|---|---|---|
| Motivation | a user, a use, how it is designed today, one number for the stakes | generic claims; no number |
| Problem statement | one sentence and a formula: given, find, minimize, subject to, budget; units | a topic, no constraints, no budget |
| Input and output | inputs with types, units, ranges; the output is a design in its representation | inputs confused with design variables |
| State of the art | actual publications (authors, year, venue) or code, each downloaded; their numbers with page or table; how the project differs from each | method names only; no difference stated; numbers with no source; a citation that is not in related-work/ |
| Design and representation | what varies and what is fixed; the encoding; what it cannot express; validity; a design shown with its representation | names the representation, shows no design |
| Design space | variables, types, units, ranges, constraints, dimension, feasible fraction; a gallery | ranges with no reason; no picture |
| Design to performance | the simulator or surrogate, its discretization and boundary conditions, how it was checked, cost, noise | a model never checked; surrogate error not given in the metric's units |
| Performance objectives | metrics with units; objectives against constraints; how several are combined | "better performance"; hidden weights |
| Optimization / inverse design | the method, why it fits, settings, budget; pseudocode (high level in the talk, an algorithm environment in the report) | prose only; no budget |
| Results | designs shown; numbers; convergence; repeats and spread; the final design verified with the forward model | one run; best run shown as typical; surrogate prediction reported as the result |
| Comparison to the state of the art | same metric and conditions; baselines with the same budget; the differences explained; where it loses | no comparison; not like for like and not said |
| Conclusions | what was achieved in numbers, answering the problem; limitations | claims beyond the results |
| Future work | specific next steps tied to the limitations | "explore more" |

## Rules of the talk
- 10 minutes or less (slides and speaker notes; ask for the rehearsal time).
- White slides, Arial, a title slide with the project name and the members, a large title on every slide.
- Few, large bullets; little text; concepts shown as pictures, plots and diagrams.
- Blue, grey and black in illustrations.
- High-level pseudocode if the project has an algorithm.
- Previous work listed as actual publications.
- The required items in order, each named in a slide title.

## Rules of the report
- LaTeX, one file per section, in the order: abstract (under 150 words), introduction (ending with a list of
  contributions), related work (state of the art and related methods, all in BibTeX), method overview, technical
  details (design, design space, mapping to performance, metrics, optimization or inverse design, sim-to-real gap;
  each formalized), results, comparison to the state of the art, ablations, conclusions, future work; BibTeX.
- Algorithms as pseudocode (algorithm environments).
- It compiles; no undefined citations or references; no `\missing{}` or TODO left.
- Every cited work downloaded into `related-work/` (papers/<key>.pdf or code/<key>/).

## Correctness (what "incorrect" covers)
1. **Numbers against the team's files.** Every result number in the talk and the report traces to a results
   file; recompute the cheap ones (a median, a percentage, a count). `compare_numbers.py --data` lists the numbers
   that match no data value.
2. **Talk against report.** The same quantity has the same value, units and name in both (`compare_numbers.py`
   lists differences and near-misses), and the same color in the figures.
3. **Arithmetic and units.** Percentages follow from their numbers ("from 2.9 to 2.1" is 28% lower, not 38%);
   units are given and consistent; axes are labeled.
4. **Claims against evidence.** "Best", "optimal", "outperforms" hold on the data shown, over all seeds, under
   the same budget. A tie within the noise is called a tie.
5. **The final design is verified.** Its reported performance comes from the forward model (or a finer one), not
   only from a surrogate or a noisy measurement that the method optimized.
6. **Citations.** Each cited work exists in the BibTeX file, is downloaded, and its PDF is that paper
   (`sources.py check`). Open the PDF for every number or claim attributed to it; flag what the paper does not say.
7. **Pseudocode and equations against the code.** The algorithm on the slide and in the report is what the code
   does (initialization, acquisition or update rule, stopping rule, what is returned); symbols mean the same
   thing everywhere.
8. **Figures.** What the title or caption says is what is plotted; bands are defined; baselines are on the same
   axes; nothing is cropped to hide a bad region.
