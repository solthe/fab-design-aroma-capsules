# Outline format (read by build_deck.py)

`presentation/outline.md` is the plan of the talk and the source of the deck. Paths are relative to the folder of
the outline. Build with:

    python <skill>/scripts/build_deck.py presentation/outline.md presentation/deck.pptx

## Structure

- A front block between two `---` lines: `title` (the project name), `members` (comma-separated), optional
  `course`, `date`, `figure` (a picture of the final design for the title slide), `minutes`.
- `## Title` starts a slide. Everything up to the next `##` belongs to it.
- `# Backup` starts the backup slides: the builder adds a divider slide "Backup", and the checker does not count
  the slides after it in the time.

## Keys of a slide

One per line, `key: value`. Blocks (`text:`, `table:`, `flow:`, `loop:`, `notes:`) continue on the following lines.

| Key | Meaning |
|---|---|
| `items: problem, input-output` | the required items the slide covers (tags of project-requirements.md); not shown |
| `seconds: 60` | the time planned for the slide |
| `figure: figures/a.png` | a picture; repeat for 2 to 4 pictures side by side (4 make a 2 x 2 grid). `figure: path \| label` puts an 18 pt label above it |
| `video: media/run.mp4 \| media/run_poster.png` | a video that plays when the slide appears and loops; the poster image sets its size |
| `math: \min_{x \in X} d(x) \;\; \mathrm{s.t.} \;\; m(x) \le 0.30` | a formula (matplotlib mathtext), 28 pt; repeat for more lines |
| `text:` then lines `- bullet` | bullets, 28 pt (`  - sub-bullet`, 24 pt). `**bold**` works |
| `table:` then lines `\| a \| b \|` | a table, first row is the header, 20 pt |
| `flow:` then lines `- in: ...`, `- box: ...`, `- out: ...` | a diagram: inputs -> boxes in sequence -> outputs, with arrows |
| `loop:` then lines `- step` (3 to 5) | a cycle of boxes with arrows, for an optimization or design loop |
| `pseudocode:` then indented lines | high-level pseudocode, 24 pt, keywords (for, while, repeat, until, if, return, Input, Output) in bold; indent with 2 spaces per level; 5 to 8 lines. With a visual it takes the left part of the slide; no bullets on the same slide |
| `notes:` then any lines | speaker notes: what to say, and where every number comes from |

Layout is automatic. With bullets and a visual, the bullets go in a column on the left and the visual on the right.
Flow, loop, formulas and tables stack from the top of the visual area; pictures and videos fill what is left.

## Example

```markdown
---
title: Stiffest truss beam in 40 tests
members: Ana Chen, Ben Okafor, Carla Silva
course: 6.4420 Computational Design and Fabrication
date: December 10, 2026
figure: figures/final_design.png
---

## Motivation
items: motivation
seconds: 45
figure: figures/bracket_photo.jpg
text:
- Printed beams: **1 hour** per test
- 10,000 candidate designs
notes:
Each design has to be printed and tested; one test takes an hour (proposal.md). Testing every candidate is
impossible, so the question is how few tests find a near-best beam.

## Problem statement: input and output
items: problem, input-output
seconds: 60
math: \min_{x \in X}\; d(x) \quad \mathrm{s.t.} \quad m(x) \leq 0.30
flow:
- in: Span 6, unit load
- in: Mass limit 0.30
- box: Bayesian optimization, 40 tests
- out: Beam x: 5 numbers
- out: Its measured deflection
notes:
Given the span, the load and the mass limit, we look for the five numbers of the truss that give the smallest
deflection, with at most 40 tests. Output: the design and its measured deflection.

## Inverse design
items: inverse-design
seconds: 55
pseudocode:
  Input: candidate pool P, budget 40 tests
  test 10 Sobol designs from P
  repeat
    fit a Gaussian process to all tests
    x <- untested design with the largest expected improvement
    build and test x
  until 40 tests
  Output: tested design with the best predicted deflection
loop:
- Fit a Gaussian process
- Choose the largest expected improvement
- Build and test the beam
- Add the result
notes:
...

# Backup

## Noise of the test rig
figure: figures/repeat_tests.png
notes:
Ten tests of the same design scatter by 1.0% (results/repeat_tests.csv).
```
