# Writing style

Write the way a careful engineer explains the work to a colleague: plain, exact, short.

## Text
- Every claim is backed by a number, a figure, a table, an equation or a citation, in this report or the source.
- Numbers carry units and, when they come from repeated runs, the spread ("295.0, range 295.0 to 296.0 over 5
  seeds"). Use `\SI{0.30}{\kilo\gram}` or plain text consistently.
- Same symbol, same name, same unit for a quantity everywhere, and the same as in the talk.
- No sales words: no "novel framework", "revolutionize", "unlock", "leverage", "seamless", "game-changing",
  "cutting-edge", "the power of". No rhetorical questions. Say what was done and what it gave.
- "We" for the team. Past tense for what was done, present tense for what the results show.
- Paragraphs start with their point. Sections end when the point is made; no summaries of the section just read.
- Name limitations where they matter, not only in the conclusions.

## Figures
- Colors: blue, grey and black only (instructor's rule). The team's method blue (`#0072B2`), baselines grey,
  the state of the art and reference values black (dashed for a reference line); fields in the Blues or Greys
  colormap. Photos of real objects keep their colors. The same color for the same method in every figure, and the
  same as in the talk.
- Draw at the printed size with `reportfig.py` (text width 6.5 in), so the text in the figure is 8 to 9 pt, close
  to the caption. Vector PDF for plots, PNG at 300 dpi for images. Never scale a figure drawn for the slides down
  to the column: redraw it.
- Axis labels with units; repeated runs as a median line with a band, and the caption says which band.
- Every figure has a caption that says what is shown and is referred to in the text (`\cref{fig:...}`).
- Show the designs: the representation, a gallery of the design space, the final designs.

## Tables
- `booktabs` (`\toprule`, `\midrule`, `\bottomrule`), no vertical rules, units in the header, numbers right-aligned
  with the same number of decimals.
- Every table has a caption above it and is referred to in the text.

## Citations
- `\citep{key}` gives [3]; `\citet{key}` gives "Jones et al. [3]". Keys are those of `related-work/references.bib`.
- Every cited work is downloaded into `related-work/` and has been read; a number taken from a paper is checked
  against the PDF (page or table). Never cite from memory, and never cite a work for something it does not say.
- Cite the original source of a method, plus the paper or code you actually used.

## Equations
- Numbered with `\label` when referred to; symbols defined right after first use ("where $\mathbf{K}$ is the
  stiffness matrix").
- Display the problem statement, the representation, the design space, the mapping and the metrics; inline math
  for small things.

## Pseudocode
- `algorithm` + `algpseudocode`, high level, named steps, inputs and outputs first (`\Require`, `\Ensure`).
- One algorithm per procedure the report relies on; refer to each in the text.
