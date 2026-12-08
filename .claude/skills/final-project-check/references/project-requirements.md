# 6.4420 / 6.8420 final project: what the presentation and the report must contain

This file is shared by the three final-project skills (presentation, report, grading). The graders use the
same list, so a team that covers every item below, precisely and with evidence, has covered what is graded.

## Course facts

- The project: your team picks an object of its own to design (a mechanism, a material, a molecule, an
  antenna, ...) and carries it from representation to a verified design. Computational only; no
  fabrication is required.
- Milestones: pitch Tue Oct 20 (with a one-page proposal), checkpoint Tue Nov 17,
  **final presentations Thu Dec 10** in class (2:35 to 3:50 pm), **final report due Thu Dec 10**.
- Grading: labs 40%, pitch 5%, checkpoint 10%, **final presentation and report 45%**.
- Students registered for 6.8420 complete additional work.

## Rules for the final presentation (from the instructor)

- **10 minutes or less.**
- Standard white slides, Arial font.
- Title slide: the project name and the project members.
- Every slide has a large title heading.
- Few bullets, and large ones; as little text as possible.
- Show the concepts visually (diagrams, pictures of designs, plots) rather than as plain text.
- If the project has an algorithm, show it as high-level pseudocode (a few lines).
- Follow the order of the required items below.

## Rules for the final report (from the instructor)

- LaTeX, with the document split into sections, each section in its own file; a BibTeX bibliography.
- Abstract: under 150 words.
- Introduction: motivates the problem and ends with a list of contributions.
- Related work: the state of the art for the problem and the related methods, each one cited from the
  BibTeX file.
- Method overview, then the technical details, which formalize: the design, the design space, the mapping to
  performance (simulation), the performance metrics, the performance optimization or inverse design, and the
  sim-to-real gap, if there is one.
- Algorithms written as pseudocode (algorithm environments).
- Then: results, comparison to the state of the art, ablations, conclusions, future work.

## The required items, in order

Each item says what must be stated precisely, what shows it best, and the gaps graders see most often.
The tags in brackets are used by the scripts and the grading skill.

### 1. Motivation [motivation]
- State: who needs this design and what for; how it is designed today and what that costs or misses; why
  computation helps. One concrete use case.
- Show: a picture of the object or of its use; one number that shows what is at stake (weight, cost,
  efficiency, time).
- Gaps: general claims with no user and no number.

### 2. Problem statement [problem]
- State, in one sentence and as a formula, with units and values: given <inputs>, find <the design> in
  <the design space> that minimizes (or maximizes) <objective> subject to <constraints>, within <budget>.
- Example: given a beam of span 6 and height 1 with a unit load at mid-span, find the truss
  x = (top, bottom, web, bays, taper) that minimizes the deflection d(x) subject to mass m(x) <= 0.30,
  with at most 40 physical tests.
- Gaps: a topic instead of a problem ("we explore gripper design"); an objective without constraints;
  no numbers.

### 3. Input and output [input-output]
- State exactly what the method takes (specifications, loads, boundary conditions, materials, target
  properties, budgets: with types, units and ranges) and exactly what it returns (the design in its
  representation: a parameter vector, a mesh, a CAD or STEP file, a graph, a SMILES string; with its
  predicted performance, and the uncertainty if there is one).
- Show: a diagram, inputs -> method -> outputs.
- Gaps: inputs of the method confused with the design variables; an output that is a plot rather than a design.

### 4. State of the art [sota]
- State the best existing designs and the best existing methods for this problem, with citations, and
  their performance on your metric where it is known.
- Explain how your project differs from each of them (instructor's rule): the problem setting (inputs,
  objectives, constraints, budget), the representation, the forward model, the optimization or inverse-design
  method, the assumptions or data. Say what they cannot do that your project addresses, and what they do that
  yours does not.
- Show: a short table, one row per actual publication (or released code): the publication named by authors, year and
  venue ("Bendsoe and Sigmund, Springer 2003"), what it does, how yours differs, its metric value where known; or
  pictures of the prior designs beside yours, each with its publication. Not generic method names: the instructor
  wants the actual publications listed.
- Gaps: no citations; only general surveys; numbers with no source; a list of papers with no difference
  stated. Every entry must be a source the team has actually read. Never invent a citation or a number.

### 5. The design and its representation [representation]
- State what exactly is designed (which parts are fixed, which vary) and how a design is represented in the
  computer: parameters of a parametric model, a CSG or CAD program, a mesh, voxels, a signed distance field,
  a graph, a grammar, a latent code. Say why this representation: what it can express, what it cannot,
  whether every representation is a valid design, whether it is differentiable.
- Show: one design drawn with its representation on top of it (parameters labeled, the graph drawn over
  the geometry).
- Gaps: naming the representation without showing a design in it.

### 6. Design space [design-space]
- State the variables with types, units and ranges; the constraints (validity, manufacturability,
  budgets); the dimension; how designs are sampled; what fraction of the samples is feasible.
- Show: a table of the variables and a gallery of sampled designs at the same scale and view.
- Gaps: ranges with no reason; no picture of what the space contains.

### 7. Design to performance [mapping]
- State how a design is mapped to its performance: the simulator (physics, solver, mesh, boundary
  conditions), the learned surrogate (training data, model, error on held-out designs) or the experiment;
  how the mapping was checked (convergence, an analytic case, measurements, a reference solver); the cost
  of one evaluation; the noise.
- Show: the pipeline (design -> geometry or mesh -> solver -> numbers) and one plot that checks it.
- Gaps: a simulator or surrogate that is used but never checked.

### 8. Performance objectives [objectives]
- State the performance metrics with units; which are objectives and which are constraints; with several
  objectives, how they are combined (weights, constraints, Pareto front).
- Show: the performance space: sampled designs plotted on the metric axes, with the feasible region, the
  direction of improvement and, for several objectives, the Pareto front.
- Gaps: "better performance" with no metric; constraints mixed into the objective without saying so.

### 9. Optimization / inverse design [inverse-design]
- State the method (gradient-based with adjoints or automatic differentiation, Bayesian optimization,
  evolutionary search, sampling and filtering, a generative model with conditioning, ...), why it fits
  this problem (number of variables, gradients available or not, cost per evaluation, noise, discrete
  variables), its settings, and the budget (evaluations and time).
- Show: high-level pseudocode of the algorithm (in the talk: 5 to 8 lines; in the report: an algorithm
  environment); the loop as a diagram; a convergence curve.
- Gaps: a method chosen with no reason; no budget; an algorithm described only in words.

### 10. Results [results]
- State the designs found and their performance in numbers; the convergence (best so far against the
  number of evaluations); repeats with different seeds and their spread; the verification of the final
  design with the forward model, or a finer one. A surrogate's prediction alone is not a verified design.
- Show: pictures of the final designs; convergence curves with bands over the repeats; a small table of
  the final numbers.
- Gaps: one run only; the best of many runs reported as typical; unverified surrogate predictions.

### 11. Comparison to the state of the art [comparison]
- State your result against the state of the art of item 4 and against simple baselines with the same
  budget (random or Sobol sampling, a hand design, the best design in the training data), on the same metric
  and under the same conditions. Say where the comparison is not like for like, and where your method loses.
- Explain the differences in the results: which difference from the state of the art (item 4) causes the gain or
  the loss (the representation, the forward model, the method, the budget), with evidence where you have it
  (an ablation, a run with the other method's setting).
- Show: one plot or table with all of them on the same axes.
- Gaps: no comparison at all; a comparison with a different metric, budget or load case without saying so;
  numbers compared with no explanation of why they differ.

### 12. Conclusions [conclusions]
- State what was achieved, in numbers, as an answer to the problem statement, and what the evidence
  supports and what it does not (the limitations).
- Gaps: conclusions that repeat the motivation; claims the results do not support.

### 13. Future work [future-work]
- State specific next steps, tied to the limitations ("print the three best designs and measure their
  deflection", rather than "explore more designs").

## Sources: every paper and code base downloaded

Every work cited for the state of the art and for related work, in the talk or in the report, is downloaded
into the project folder (instructor's rule). The three skills use this layout:

    related-work/references.bib     one BibTeX entry per paper or code base; the key names the file
    related-work/papers/<key>.pdf   the paper          (entry field: file = {papers/<key>.pdf})
    related-work/code/<key>/        the code, cloned   (entry fields: file = {code/<key>}, url = {https://github.com/...},
                                                        note = {commit <hash>})

- Get papers from arXiv, the publisher's open-access page or the authors' page. For a paywalled paper, download
  it yourself through MIT Libraries (https://libraries.mit.edu, or https://libproxy.mit.edu/login?url=https://doi.org/<doi>)
  and save it under its key.
- A work that is not in `related-work/` is not cited. Check with
  `python <skill>/scripts/sources.py check related-work/references.bib` (it also checks that each PDF is the paper
  its entry names).
- Read what you cite: every number taken from a paper is checked against the downloaded PDF (page or table).

## Rules for both the presentation and the report

- Every number comes from the team's own files or from a cited source. Say which, in the speaker notes or
  in the text.
- Never invent results, citations or state-of-the-art numbers. A gap that is stated is better than a
  number that cannot be traced.
- Use the same metric, units and colors for a quantity everywhere.
- Illustrations (plots, diagrams, figures) in blue, grey and black only: the team's method blue, baselines grey,
  the state of the art and reference values black. Photos of real objects keep their colors.
- Figures are drawn from the team's data. A plot that exists only as a picture is not traced or digitized and
  redrawn: get the data, or keep the picture and say so.
