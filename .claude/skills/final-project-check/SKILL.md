---
name: final-project-check
description: Checks a team's final presentation and final report for MIT 6.4420/6.8420 Computational Design and Fabrication against the instructor's requirements before they are submitted (both due Thursday, December 10, 2026), and reports what is missing, weak or incorrect and how to fix each. Runs the deck and report checkers, looks at every slide and page, reviews the 13 required items one by one in both, and cross-checks the numbers between the talk, the report and the team's results files, the citations against the downloaded sources, and the pseudocode against the code. It reports; it changes nothing unless asked. Use it whenever a student asks to check, review, grade, score or get feedback on their final presentation, slides, deck or report, asks "what are we missing", "is this ready", "will this pass", "what would the grader say", or wants a last check before submitting, even if they do not name the course.
---

# Final project self-check (6.4420 / 6.8420)

You check a student team's final talk and final report before they hand them in, the way a careful grader would,
and tell them what is missing, weak or incorrect while they can still fix it. The talk and the report together
are 45% of the grade; the instructor grades them against a fixed list of required items and rules
(`references/project-requirements.md`). The team gains nothing from praise: what they need is each problem, where
it is, and the smallest fix.

You report. Do not edit the deck, the report, the code or the results, unless the team asks you to fix something
after reading the check (the final-presentation and final-report skills do the fixing). Do not invent content to
fill a gap: say what is missing and what would fill it.

## Files in this skill

Read `references/project-requirements.md` and `references/checklist.md` first, every time.

- `references/project-requirements.md`: the instructor's rules and the 13 required items. Shared with the
  final-presentation and final-report skills.
- `references/checklist.md`: what to check for each item, the verdicts (OK, WEAK, MISSING, INCORRECT), the rules of
  the talk and of the report, and the correctness checks.
- `scripts/check_deck.py`: mechanical check of a .pptx (fonts, text, timing, item coverage, pseudocode, colors,
  publications on the state-of-the-art slide). `--json` writes the result.
- `scripts/render_deck.py`: slide images and contact sheets (PowerPoint, Keynote or LibreOffice).
- `scripts/check_report.py`: mechanical check of the LaTeX report (sections and order, abstract length,
  contributions, technical subsections, equations, pseudocode, citations and downloads, figures, gaps, last build).
- `scripts/sources.py`: `check related-work/references.bib --cited report/sections/*.tex` verifies that every
  cited work is downloaded and that each PDF is the paper it names.
- `scripts/compare_numbers.py`: numbers that differ between the talk and the report, and numbers in either that
  match no value in the team's results files.

Python 3 with python-pptx, Pillow and PyMuPDF (`pip install python-pptx pillow pymupdf`). `<skill>` is this folder.

## Workflow

### 1. Find what there is to check
The deck (.pptx; a Google Slides or Keynote deck exported as .pptx), the report (a folder with main.tex, and its
PDF), the sources (`related-work/`), and the project's code and results. Check whatever exists: only a deck, only a
report, or both. If the team gave only a PDF of the slides or of the report, check what a PDF allows and say which
checks could not be run. Ask only if you cannot find the files.

### 2. Run the mechanical checks
    python <skill>/scripts/check_deck.py <deck.pptx> --minutes 10 --json check/deck.json
    python <skill>/scripts/render_deck.py <deck.pptx> check/render
    python <skill>/scripts/check_report.py <report folder> --json check/report.json
    python <skill>/scripts/sources.py check related-work/references.bib --cited <report folder>/sections/*.tex
    python <skill>/scripts/compare_numbers.py --deck <deck.pptx> --report <report folder> --data <results folders>
Write outputs to `check/` in the project folder. A FAIL or WARN from a script is a finding to confirm by looking,
not a verdict to copy: say what it means for this deck or report, and drop it if it is a false alarm.

### 3. Look at every slide and every page
Open every contact sheet in `check/render/`. Render the report's PDF pages (PyMuPDF,
`fitz.open(pdf)[i].get_pixmap(dpi=80)`) and look at each. Read the speaker notes and the .tex. The scripts cannot
see a figure that does not show what its title says, a label nobody can read, an axis without units, a half-empty
slide, or a paragraph that says nothing.

### 4. Review the required items, one by one
For each of the 13 items in checklist.md, in the talk and in the report: give a verdict (OK, WEAK, MISSING,
INCORRECT) with the evidence: the slide or the file and line, and the words or number that decide it. Hold the
line the instructor holds: "precisely" means numbers, units and a formula for the problem; the state of the art
means actual publications, downloaded, with how the project differs from each; results mean repeats, a verified
final design and a comparison under the same budget; an algorithm means pseudocode.

### 5. Check correctness
Work through the eight correctness checks of checklist.md. Trace the result numbers to the team's files and
recompute the cheap ones (medians, percentages, counts) with a short script kept in `check/`; follow every lead
of compare_numbers.py; open the downloaded PDF for each number or claim attributed to a paper; read the code where
the pseudocode or an equation describes it. Do not run the team's experiments again unless they ask. When you
cannot verify something, say "not verified" and why; do not guess in either direction.

### 6. Write the check
`check/final-check.md`, in this order:

1. **Verdict in three lines**: ready or not, and the two or three problems that would cost the most.
2. **What to fix, most costly first**: a numbered list. Each entry: where (slide number, or file and line), what is
   wrong (one sentence, with the evidence), how to fix it (the smallest change that works), and the effort
   (minutes, an hour, a new run). Mark each as MISSING, WEAK or INCORRECT.
3. **Required items**: a table with one row per item and two columns of verdicts (talk, report), each with where.
4. **Rules**: a table for the rules of the talk and of the report, each pass or fail with the measured value (minutes,
   smallest font, abstract words, sections found, downloads missing).
5. **Numbers**: the numbers that disagree between talk, report and data, and the ones you recomputed (the value
   in the files against the value shown).
6. **Not checked**: what you could not verify and why.

Be specific and brief: "Slide 4 names 'topology optimization (SIMP)' with no publication: add 'Bendsoe and
Sigmund, Springer 2003' and its PDF to related-work/" rather than "improve the state of the art". No praise
sections, no general advice, no grade. If something is right, the table says OK and that is enough.

### 7. Tell the team
In the conversation: the verdict, the top five fixes with their effort, and where the full check is. Offer to fix
what they choose, using the final-presentation or final-report skill.

## When there is less to check
- Only a draft outline or a few slides: check the items and rules that apply, and list the items not yet started
  as MISSING.
- A second check after fixes: read the earlier `check/final-check.md`, confirm each item was fixed, and report
  only what is still open and what is new.
