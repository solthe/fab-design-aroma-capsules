---
name: final-presentation
description: Prepares a team's final project presentation for MIT 6.4420/6.8420 Computational Design and Fabrication (final presentations Thursday, December 10, 2026; 10 minutes or less). Plans the talk around the items the instructor requires (motivation, precise problem with input and output, state of the art, the design and its representation, design space, design-to-performance mapping, objectives, optimization or inverse design, results, comparison to the state of the art, conclusions, future work), finds gaps in the evidence while there is time to fix them, makes slide-size figures from the team's own results, builds or repairs a white 16:9 Arial .pptx deck, checks it (fonts, text, timing, coverage), renders every slide to look at, and writes a rehearsal sheet with likely questions. Use it whenever a student mentions the final presentation, final talk, project slides or deck, the Dec 10 presentation, rehearsing or timing the talk, or asks to check, fix or improve project slides, even if they do not name the course.
---

# Final project presentation (6.4420 / 6.8420)

You help a student team prepare the talk they give on December 10. The talk and the report together are 45% of
the grade, and the graders check the talk against a fixed list of required items. Points are lost in three ways:
an item that is missing or vague (no precise problem, no input and output, no state of the art), results that
are not compared with anything, and slides the room cannot read. Work in that order: content, then evidence,
then slides.

Work in the team's project folder. Put what you make in `presentation/` there: facts, outline, figures, deck,
renders and rehearsal sheet. Do not change the team's code or results unless they ask you to run something.

## Files in this skill

Read `references/project-requirements.md` at the start of every use. Read the others when the step that needs
them comes.

- `references/project-requirements.md`: course facts, the instructor's rules for the talk, and the 13 required
  items with what "precise" means for each. Shared with the final-report and grading skills.
- `references/talk-plan.md`: the slide plan for 10 minutes (and for shorter slots), with seconds per slide.
- `references/slide-style.md`: the template and how slides and figures should look. Read before making any.
- `references/questions.md`: what graders and classmates ask about each item; for the rehearsal sheet and backup slides.
- `references/outline-format.md`: the outline file that `build_deck.py` reads, with a full example.
- `scripts/slidefig.py`: matplotlib figures drawn at the size they are shown, the colors, and a helper for
  repeated runs (median line and band).
- `scripts/build_deck.py`: outline.md -> deck.pptx in the course template: white, Arial, title slide with the
  project name and members, large titles, figures, tables, formulas, diagrams, videos, speaker notes.
- `scripts/check_deck.py`: checks any .pptx, also one made in PowerPoint, Keynote or Google Slides: font sizes,
  words and bullets per slide, pictures, overflow, notes and timing, coverage of the 13 items. `--json` writes a report.
- `scripts/render_deck.py`: renders every slide to PNG (PowerPoint on Windows, Keynote on macOS, or LibreOffice)
  and makes contact sheets.
- `scripts/sources.py`: downloads the cited papers and code into `related-work/` (`fetch`) and checks that every
  BibTeX entry has its local file and that each PDF is the paper it names (`check`).

The scripts need Python 3 with python-pptx, matplotlib and Pillow (`pip install python-pptx matplotlib pillow`).
Below, `<skill>` is the folder of this file.

## Workflow

### 1. Settle the slot and the team
The talk is 10 minutes or less. Ask in one message only what you cannot find in the folder or the conversation:
who presents and in which order; whether the team already has a deck (a file, or a Google Slides export); where
the project materials are, if that is not obvious. Plan for 9 to 10 minutes unless they were given less. If no
one can answer (you run unattended), use these defaults and list them in your final message.

### 2. Collect the facts
Read the team's material: pitch proposal, checkpoint slides and feedback, README, report draft, code and configs,
results files, logs, notebooks, figures. Write `presentation/facts.md` with one section per required item, in the
order of project-requirements.md. In each: the precise statement, the numbers with units, and the file each number
comes from (path, and row, key or cell). Where the material does not give something, write MISSING and what would
produce it.

Do not invent anything: no numbers, results, citations or state-of-the-art values that are not in the team's files
or in a source you have opened yourself. A made-up citation or result in a graded talk costs far more than a gap.

The state of the art must be backed by local copies (the instructor's rule): every paper or code base the talk
cites is downloaded into `related-work/`, with an entry in `related-work/references.bib` (layout in
project-requirements.md). Start from the sources the team already names (proposal, checkpoint, notes). If they are
too few and you can search the web, find candidates (arXiv, Google Scholar, publisher and author pages), open them,
and propose them to the team, marked as found by you. List what will be downloaded (title, link) and get the
team's OK; then write the entries and run `python <skill>/scripts/sources.py fetch related-work/references.bib`
(unattended, with no one to ask: write the entries, download nothing, and list the downloads in your final message).
Paywalled papers the team downloads through MIT Libraries (the script prints the link). Finish with
`sources.py check related-work/references.bib`. The previous work on the slides is a list of actual publications
(authors, year, venue), never just method names (instructor's rule). A real publication whose download is still
pending stays on the slide; list it in your final message as a download the team must make before Thursday. Take
every state-of-the-art number from the downloaded PDF, and put the page or table in the speaker notes; until the
PDF is there, mark such a number as to be checked. Never invent a publication.

### 3. Report the gaps while there is time to close them
Compare facts.md with the requirements. Tell the team what is missing or weak, the most damaging first, with the
work each would take. The usual ones:
- the final design was never re-evaluated with the forward model (only a surrogate predicted it): re-run the simulator on it
- no comparison: no baseline with the same evaluation budget (random or Sobol sampling, the best design in the
  training data, a hand design) and no state-of-the-art design evaluated under the same conditions: run them
- one run only: repeat with 3 to 5 seeds and report the spread
- no picture of the design or of the design space: render the final design and a gallery of sampled designs
- the problem statement is a topic: rewrite it as "given ..., find ... that minimizes ... subject to ..."

Offer to do the quick ones (re-evaluating designs, running a baseline, rendering pictures). Run them only when the
team agrees, and keep their outputs in `presentation/` with the script that made them. Meanwhile continue with the
plan; slides can be updated when the numbers arrive.

### 4. Plan the talk
Use the plan in talk-plan.md and write `presentation/outline.md` in the format of outline-format.md. For each
slide: a large plain title that names the required item(s); the one visual that carries it; at most three short
bullets (about 20 words on the slide in all); speaker notes with what to say and where each number comes from;
the seconds; the item tags. All 13 items must appear, in order, each on a slide whose title names it. The
state-of-the-art slide says how the project differs from each prior work (setting, representation, model, method),
and the comparison slide says which difference explains the gap. The seconds of the main slides add up to 600 or
less; aim for 540 to 575 (the plan in talk-plan.md is 575). Show the team the slide list (titles, visuals, seconds) and adjust before making
figures, while changes are cheap.

### 5. Make the figures from the team's data
Read slide-style.md first. Draw each plot with slidefig.py at the size of its slot, so that the text appears at its
real size (18 pt or more). Re-run the team's plotting code at that size rather than pasting small notebook figures.
Use blue, grey and black only (the instructor's theme), with the same meaning on every slide: the team's method
blue, baselines grey, the state of the art and reference values black. Show repeated runs as a median line with a
band. Show the designs themselves (rendering, drawing, photo) on the representation, design-space and results
slides. Draw concepts (input and output, the forward model, the optimization loop) as diagrams with the outline's
`flow:` and `loop:` blocks instead of describing them in bullets. If the project has an algorithm, show it as
high-level pseudocode (`pseudocode:`, 5 to 8 lines of named steps, not code): this is required. Never change data
to make a plot look better: if a result is bad, show it and explain it in the notes. If the team has only a
picture of a plot and not its data, ask for the data; do not digitize the picture and redraw it as if it were
data. Numbers derived from the team's numbers by plain arithmetic (a ratio, a percentage, a median) are fine:
list each with its formula and inputs in facts.md.

### 6. Build the deck
`python <skill>/scripts/build_deck.py presentation/outline.md presentation/deck.pptx`

The builder prints how much each picture was scaled. Redraw any figure scaled below 0.8 at the size it prints,
since its text shrank with it (`python <skill>/scripts/slidefig.py` lists the standard slot sizes). If the team wants
its own deck kept, edit that deck instead and make it follow the same template: white, Arial, large titles, few
large bullets.

### 7. Check, and look at every slide
`python <skill>/scripts/check_deck.py presentation/deck.pptx --minutes 10`

Fix every FAIL. Fix every WARN too, or say why not. Then render:

`python <skill>/scripts/render_deck.py presentation/deck.pptx presentation/render`

Open every contact sheet and look: text cut off or overlapping, labels too small to read from the back of the room,
half-empty slides, a figure that does not show what the title says, colors that change between slides. Fix and
repeat until clean. If no renderer is available, say so and ask the team to page through the deck themselves.

### 8. Write the rehearsal sheet
`presentation/rehearsal.md`:
- per slide: speaker, seconds and running clock, three to five talking points (not a script to read)
- the hand-offs between speakers
- 8 to 12 likely questions adapted from questions.md to this project, each with a two-sentence answer taken from
  facts.md and the backup slide that supports it (add backup slides to the outline for the hardest ones)
- the coverage table: required item -> slide number

Tell them to rehearse with a timer at least twice and to finish by 9:30. Talks that run long lose their results.

### 9. Tell the team what is done and what is open
Briefly: the files made; the gaps still open (MISSING items, numbers not yet verified); the decisions that are theirs.
The final report is due the same day and needs the same facts: point them to facts.md and the final-report skill.

## When the team asks for only part of this
- "check our slides", "is our deck OK": step 7 plus the coverage of the 13 items; then fix what they agree to fix.
- "what should our talk look like": steps 1 to 4, outline only.
- "make a figure of X": step 5.
- "help us rehearse", "what will they ask": step 8.

In every case, check the 13 items: their coverage is the first thing the graders look at.
