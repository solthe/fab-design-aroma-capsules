# Report structure

The instructor's order, one file per section (the template in `assets/template/` has exactly these files). The
right column says which required item of project-requirements.md the section carries; check_report.py checks
the sections, their order and the rules marked "checked".

| File | Section | Carries |
|---|---|---|
| `00-abstract.tex` | Abstract, under 150 words (checked) | the whole project in numbers |
| `01-introduction.tex` | Introduction: motivation, problem, input and output, list of contributions (checked) | motivation, problem, input-output |
| `02-related-work.tex` | Related work: state of the art for the problem, and related methods; every work in BibTeX and downloaded (checked) | sota |
| `03-overview.tex` | Method overview: the pipeline in one figure | (the map of section 4) |
| `04-technical.tex` | Technical details: design and representation, design space, mapping to performance (simulation), performance metrics, optimization or inverse design (with pseudocode), sim-to-real gap (subsections checked) | representation, design-space, mapping, objectives, inverse-design |
| `05-results.tex` | Results | results |
| `06-comparison.tex` | Comparison to the state of the art, with the differences explained | comparison |
| `07-ablations.tex` | Ablations | (report only) |
| `08-conclusions.tex` | Conclusions | conclusions |
| `09-future-work.tex` | Future work | future-work |
| `main.tex` | title, members, `\bibliography{references}` (plainnat, numbered) | |

No page limit was announced. Aim for 6 to 10 pages plus references; a precise, short report is better than a
long one. If the instructor announces a limit, it wins.

## Abstract (under 150 words)
Four to six sentences: the problem and why it matters; the representation, the forward model and the
optimization in one sentence; the main result in numbers; the comparison with the state of the art in numbers;
what it means. No citations, no undefined symbols, no "we present a novel framework".

## Introduction
1. Motivation: who needs the design, what it is used for, how it is designed today and what that costs or misses,
   why computation helps. A concrete use case and one number for the stakes.
2. **Problem.** One precise sentence: given <inputs>, find <the design> in <the design space> that minimizes
   <objective> subject to <constraints>, within <budget>. Values and units. (The formal version goes in 4.5.)
3. **Input and output.** What the method takes and returns, with types, units, ranges.
4. **Contributions.** A list (itemize), each item a claim the report supports, with the section that shows it:
   "a five-parameter truss representation in which every design is a connected truss (Section 4.1)", "a
   comparison of BO with random and Sobol sampling over 5 seeds at 40 tests (Section 5)". Not "a novel
   framework", not a list of tasks done.

## Related work
Two subsections. Every work cited is in `related-work/references.bib` and downloaded into `related-work/`, and
the team has read it.
- **State of the art for the problem**: the best existing designs and methods, what each reaches on your metric
  (with the page or table of the source), and how your project differs from each: the setting (inputs,
  objectives, constraints, budget), the representation, the forward model, the method, the assumptions or data.
  Say what they can do that yours cannot.
- **Related methods**: the representations, simulators, surrogates and optimizers you use, build on or could have
  used, and why you chose yours.
Organize by idea, not by paper: one paragraph per family of approaches, several citations per paragraph.
At least 5 works, usually 8 to 20.

## Method overview
One paragraph and one figure (`figures/pipeline.pdf`): input -> representation -> design space -> simulation ->
metrics -> optimization -> output, each box naming the subsection that details it. The reader should be able to
stop here and know what you did.

## Technical details
Six subsections, each formal (see formalization.md): symbols defined once, units given, equations numbered.
1. Design and representation: what is designed, what is fixed, how a design is encoded, what the encoding can
   and cannot express, validity, differentiability. A figure of one design with its parameters labeled.
2. Design space: the variables, types, ranges and units; the constraints; the dimension; sampling; the feasible
   fraction. A table of variables; a gallery of sampled designs.
3. Mapping to performance (simulation): physics and governing equations, discretization, boundary conditions,
   loads, solver; or the surrogate, its data and held-out error; the verification (convergence, analytic case,
   reference solver, measurements); cost per evaluation; noise.
4. Performance metrics: each metric as a formula with units; objectives and constraints; how several objectives
   are combined.
5. Optimization or inverse design: the optimization problem as an equation; the method and why it fits (number
   of variables, gradients, cost, noise, discrete variables); settings; budget. Every algorithm as pseudocode in an
   `algorithm` environment (checked), referred to in the text.
6. Sim-to-real gap: which effects the model leaves out, how large they could be, how you checked or bounded them
   (a sensitivity study, tolerances, the literature, a measurement). If nothing was built, say so and estimate the
   gap; if there is no gap to discuss, say why in one sentence.

## Results
The designs found (pictures) and their performance in numbers; convergence (best so far against evaluations) with
the spread over repeated runs; the final design verified with the forward model or a finer one; trade-offs. Every
figure and table referred to in the text, with a caption that says what is plotted, the units, and what the band
is (25th to 75th percentile over 5 seeds, say).

## Comparison to the state of the art
One table or plot with your result, the state of the art of the related work, and baselines with the same budget
(random or Sobol sampling, a hand design, the best design in the training data), on the same metric and under the
same conditions. Then explain the differences: which difference (representation, forward model, method, budget)
causes the gain or the loss, with evidence. Say where the comparison is not like for like and where your method
loses. Cite the works compared.

## Ablations
Remove or replace one component at a time with everything else fixed and the same budget and seeds: the
representation (a coarser or richer one), the surrogate (against the simulator itself), the acquisition function
or optimizer, the initialization, the budget, the constraint handling. One table: variant, metric (median and
spread over seeds), change against the full method; then a sentence per row on what it shows. Ablations are new
runs: plan them with the team, and run only what they approve.

## Conclusions
What was achieved, in numbers, as an answer to the problem statement; what the evidence supports and what it does
not (limitations). No new results.

## Future work
Specific next steps tied to the limitations: which designs to fabricate and measure, which effect to add to the
model, which experiment would settle an open question.
