# Slide style

The instructor's template: standard white slides, Arial, a title slide with the project name and the project
members, a large title heading on every slide, few bullets and large ones, as little text as possible, and the
concepts shown visually rather than as plain text. `build_deck.py` produces exactly this; the rules below are
for the content you put in it, and for teams that build their deck by hand.

## The frame

- 16:9, white background, dark grey text (#222222), Arial everywhere, including inside figures where possible.
- Title slide: the project name (40 pt bold), the project members (28 pt), the course and the date (20 pt);
  a picture of the final design on the right if there is one. Nothing else.
- Every other slide: the title at the top left, 36 pt bold, on one line; the slide number at the bottom right.
- No footers, logos, decorative bars, background pictures or animations (videos excepted).

## Text

- Bullets: at most three on a slide (four in an exception), 28 pt, each at most about eight words. No sub-bullets
  unless needed; they are 24 pt.
- About 20 words on a slide in all, apart from the title and labels inside figures. Full sentences belong in the
  speaker notes and in what you say.
- Nothing on a slide below 18 pt, figure labels included. 15 pt is the absolute floor (the checker fails it).
- Numbers carry units. Bold a key number if it helps (`**295**` in the outline).
- Titles are plain and name what the slide shows: "Motivation", "Problem statement: input and output",
  "Design space: 5 parameters", "Deflection against number of tests". The title of each required item
  contains the item's name.
- Avoid slogans and sales words: no "Revolutionizing ...", "Unlocking ...", "The power of ...", "A game changer",
  "seamless", "cutting-edge", "leverage", "Key takeaways", "Our journey". No questions or exclamation marks as
  titles. No three-word dramatic headings ("No winner", "The catch"). Write the way you would explain it to a
  colleague at the whiteboard.

## Make the concepts visual

Every slide has one visual that carries its item. What works for each item:

| Item | Visual |
|---|---|
| Motivation | the object in use; the current solution and its problem, pictured |
| Problem statement, input and output | the formula of the problem, and a `flow:` diagram inputs -> method -> outputs |
| State of the art | pictures of the prior designs with their metric values, or a short table |
| Design representation | one design with its parameters labeled on the drawing (arrows, dimensions), or its graph over it |
| Design space | a gallery of 8 to 16 sampled designs, same scale and view; a 3-column table of variables and ranges |
| Design to performance | a `flow:` pipeline design -> mesh or model -> solver -> metrics; one check plot (convergence, model against reference) |
| Performance objectives | the performance space: designs as points on the metric axes, the feasible region shaded, an arrow to "better" |
| Inverse design | high-level pseudocode (`pseudocode:`) beside a `loop:` diagram of the optimization loop |
| Results | the final designs pictured large; convergence with bands; at most a 3 to 4 row table |
| Comparison | one plot or bar chart: your method, baselines and the state of the art on the same axes |
| Conclusions and future work | the final design again, with 2 to 3 short bullets for each |

A video (10 to 20 s, mp4, looping, no sound) is the best visual for motion, deformation, a simulation or the
optimization running. Give it a poster frame, and keep each video under about 20 MB.

## Figures

- Draw every plot at the size of its slot with `slidefig.py`, so that the font sizes you set are the sizes shown:
  axis labels 20 pt, tick labels 18 pt, legend 18 pt, lines 3 pt. The builder warns when it has to shrink a figure.
- Axis labels with units. Start bars at zero. Log axes when values span decades.
- Colors: blue, grey and black only (instructor's rule), the same meaning on every slide: the team's method blue
  (`#0072B2`; a second variant of it light blue `#6BAED6`), baselines grey (`#7F7F7F`, `#4D4D4D`, `#B3B3B3`, told
  apart by dashed and dotted lines and by labels), the state of the art and reference values black (`#000000`,
  dashed for a reference line). Fields and images: the `Blues` or `Greys` colormap. Diagrams: blue boxes for the
  method, light grey for inputs and outputs. Photos of real objects keep their colors.
- Repeated runs: median line and a band (25th to 75th percentile, or min to max; say which in the notes).
- Legends inside the plot or labels at the ends of the lines; no legend boxes far from the data.
- Pictures of designs: crop the white space, same scale when designs are compared, a scale bar or a dimension
  if size matters.
- No screenshots of code, terminal output, notebooks or spreadsheets. No stock photos, clip art, emoji or
  AI-generated decoration.
- Tables: at most 4 rows and 4 columns on a slide, 18 pt or more; anything larger becomes a plot or goes to backup.
- Formulas: the problem statement and key definitions only, rendered (`math:` in the outline), 32 pt.
- Pseudocode (required when the project has an algorithm): high level, 5 to 8 lines, one idea per line, named
  steps rather than code ("fit a Gaussian process to all tests", not `gp.fit(X, y)`), keywords in bold, indentation
  for loops; `pseudocode:` in the outline sets it at 24 pt. Inputs and outputs on the first lines.
- Citations: previous work is listed as actual publications, in short form on the slide ("Jones, Schonlau and
  Welch, J. Global Optim. 1998"; "Bendsoe and Sigmund, Springer 2003"), never only a method name; the full
  reference in the speaker notes and the report.
