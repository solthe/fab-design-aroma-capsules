# Questions to expect

Graders and classmates ask these, item by item. For the rehearsal sheet, pick the 8 to 12 that are most
likely for this project (the weakest items first), write a two-sentence answer from facts.md for each, and
point to the backup slide that supports it. A question the team cannot answer from its own evidence is a gap:
report it in step 3 rather than inventing an answer.

## Motivation
- Who would use this design? How is it designed today, and what does that cost?
- Why does it need computation; would an expert's rule of thumb do as well?

## Problem statement, input and output
- What exactly is given, and what exactly does your method return?
- Why this objective and not another (cost, mass, robustness)? Which constraints are hard, which soft?
- What is the budget (evaluations, time), and why that number?

## State of the art
- What is the best existing design or method, and what does it reach on your metric?
- Why not just use it? What does your project add, and what exactly is different: setting, representation, model, method?
- Which of those differences explains your better (or worse) number?
- Is your source peer-reviewed, a product sheet, or your own estimate?

## Design representation
- Which designs can your representation not express? Could the best design be among them?
- Can it produce invalid designs (self-intersections, disconnected parts)? How are they handled?
- Why this representation rather than a mesh, voxels, a graph or a program?

## Design space
- How were the ranges chosen? What happens at their edges?
- How many variables, how many feasible designs, what fraction of the samples is feasible?

## Design to performance
- How do you know the simulator or surrogate is right: convergence, an analytic case, measurements?
- What does one evaluation cost? Is there noise, and how large is it?
- For a surrogate: error on held-out designs, and on designs far from the training data?
- Could the optimizer exploit an error of the model (a design that is good only in simulation)?

## Performance objectives
- How are several objectives combined? Would other weights change the winner?
- Is the constraint active at the optimum? What does relaxing it buy?

## Inverse design
- Why this optimizer? What about gradients, discrete variables, local optima?
- How sensitive is the result to the settings and to the random seed?
- How many evaluations to reach the result, and how many would random sampling need?

## Results
- Was the final design verified with the original simulator, or a finer one, not only the surrogate?
- How many repeats, and how large is the spread? Is the best run typical?
- Is the design robust to manufacturing tolerances or changes in the load?
- What do the best designs have in common? Is there a design rule a person could reuse?

## Comparison to the state of the art
- Same metric, same load case, same budget? Where is the comparison not like for like?
- Where does your method lose, and why?

## Conclusions and future work
- What is the single strongest piece of evidence for your main claim?
- What would change if you fabricated the design? What is the first experiment you would run?
- What would you do with another month?

## Process
- What did the AI tools do in this project, and how did you check their output?
- Which result surprised you most, and how did you make sure it was not a bug?
