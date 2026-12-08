---
name: final-report
description: Writes a team's final project report for MIT 6.4420/6.8420 Computational Design and Fabrication (due Thursday, December 10, 2026) in LaTeX, one file per section, in the order the instructor requires (abstract under 150 words; introduction with motivation, problem, input and output and a list of contributions; related work on the state of the art and related methods, all in BibTeX and downloaded locally; method overview; technical details that formalize the design, design space, mapping to performance, metrics, optimization or inverse design and sim-to-real gap, with algorithms as pseudocode; results; comparison to the state of the art; ablations; conclusions; future work). Builds the PDF, checks it against the rules and reads every page. Use it whenever a student mentions the final report, project report or write-up, the LaTeX report, the abstract, related work, BibTeX, ablations or the report due Dec 10, even if they do not name the course.
---

# Final project report (6.4420 / 6.8420)

You help a student team write the report due on December 10. The talk and the report together are 45% of the
grade. The instructor fixed the report's form (LaTeX, one file per section, a set order, an abstract under 150
words, formalized technical details, pseudocode, BibTeX with every source downloaded) and its content (the 13
required items of the project, plus contributions, a method overview, the sim-to-real gap and ablations). A report
that follows the form exactly and states every item precisely, with evidence, has covered what is graded.

Work in the team's project folder: the report goes in `report/`, the sources in `related-work/`. Do not change the
team's code or results unless they ask you to run something.

## Files in this skill

Read `references/project-requirements.md` and `references/report-structure.md` at the start of every use; the
others when the step that needs them comes.

- `references/project-requirements.md`: course facts, the instructor's rules for the report and the talk, the 13
  required items with what "precise" means, the sources layout. Shared with the presentation and self-check skills.
- `references/report-structure.md`: section by section, what each must contain, and which rules are checked.
- `references/formalization.md`: how to formalize the design, design space, mapping, metrics, optimization and
  sim-to-real gap, with LaTeX patterns, and the pseudocode pattern.
- `references/writing-style.md`: wording, numbers, figures (blue, grey and black), tables, citations, equations.
- `assets/template/`: `main.tex` and `sections/00-abstract.tex` ... `09-future-work.tex`, with guidance comments.
- `scripts/new_report.py`: copies the template into `report/` and fills in the title and the authors.
- `scripts/build_report.py`: copies `related-work/references.bib` in, runs pdflatex and bibtex, lists LaTeX
  errors, undefined citations and references and the page count; `--zip` makes `report.zip` for Overleaf.
- `scripts/check_report.py`: checks the sections and their order, the abstract length, the contributions list,
  the technical subsections, equations, pseudocode, citations against the BibTeX file and the downloaded sources,
  figures and tables, colors, gaps left, and the last build. `--json` writes a report.
- `scripts/reportfig.py`: matplotlib figures at their printed size (text width 6.5 in, 9 pt text), blue, grey, black.
- `scripts/sources.py`: downloads the cited papers and code into `related-work/` (`fetch`) and checks the
  local copies and the cited keys (`check related-work/references.bib --cited report/sections/*.tex`).

Python 3 with matplotlib and Pillow (and PyMuPDF to look at the PDF: `pip install pymupdf`); a LaTeX distribution
(MiKTeX, MacTeX or TeX Live) or an Overleaf account. Below, `<skill>` is the folder of this file.

## Workflow

### 1. Settle the basics
Ask in one message only what you cannot find: the members' names as they should appear; whether LaTeX works on
their machine (else Overleaf: build with `--zip` and upload); whether the instructor announced a page limit (none
was: aim for 6 to 10 pages plus references). If no one can answer (you run unattended), use these defaults and list
them in your final message.

### 2. Collect the facts
If `presentation/facts.md` exists (the final-presentation skill writes it), start from it and check it against the
files; the talk and the report must agree. Otherwise read the team's material (proposal, checkpoint feedback,
README, code, configs, results, logs, notebooks, figures) and write `report/facts.md`: one section per required
item and per report-only part (contributions, overview, sim-to-real gap, ablations), each with the precise
statement, the numbers with units, and the file each comes from. Write MISSING where the material says nothing.

Do not invent: no numbers, results, citations, related work or state-of-the-art values that are not in the team's
files or in a source you have opened. A plain gap marked `\missing{...}` is far better than a made-up number, and
check_report.py lists every one left. Numbers derived by plain arithmetic from the team's numbers are fine: give
the formula in facts.md.

### 3. Collect and download the related work
The related work covers the state of the art for the problem and the related methods, and every work in it is
downloaded (instructor's rule) into `related-work/` with an entry in `related-work/references.bib` (layout in
project-requirements.md). Start from the sources the team names (proposal, talk, notes). If they are too few for
both parts (usually 8 to 20 works) and you can search the web, find candidates, open them, and propose them to
the team, marked as found by you. List what will be downloaded (title, link) and get the team's OK; then run
`python <skill>/scripts/sources.py fetch related-work/references.bib` (unattended: download nothing and list the
downloads). Paywalled papers the team downloads through MIT Libraries. Read what you cite: take every number and
claim about a paper from the downloaded PDF and note the page or table in facts.md.

### 4. Report the gaps while there is time
Compare facts.md with report-structure.md and tell the team what is missing, most damaging first, with the work
each needs. Besides the gaps of the talk (no verification of the final design, no comparison with the same budget,
one run only), the report needs: ablations (new runs with one component changed at a time), a sim-to-real
analysis (a sensitivity study at the fabrication tolerance, say), the verification of the forward model, and the
formal definitions. Offer to run the quick ones; run them only when the team agrees, keep each script and output in
`report/experiments/`, and add the numbers to facts.md.

### 5. Start the report
`python <skill>/scripts/new_report.py report --title "<project name>" --authors "<A>, <B>, <C>"`
It never overwrites existing files. If the team already has a LaTeX report, keep their text and move it into the
template's files and order rather than starting over.

### 6. Write the sections, in order
Follow report-structure.md section by section, formalization.md for section 4, writing-style.md throughout:
- Abstract last, under 150 words, with the main numbers.
- Introduction ending with the list of contributions, each pointing to the section that shows it.
- Related work organized by idea, each work cited with `\citep{key}`, and for the state of the art how the
  project differs from each.
- Every part of section 4 formal: symbols, equations, units; every algorithm as pseudocode in an `algorithm`
  environment, referred to in the text.
- Results, comparison (with the differences explained) and ablations with figures and tables from the team's data.
Draw figures with reportfig.py at the printed size, from the data (re-run the team's plotting code at that size;
never shrink slide figures). Blue for the team's method, grey for baselines, black for the state of the art. If a
plot exists only as a picture, ask for its data; do not trace or digitize the picture and redraw it as if it were
data (keep the picture, or leave `\missing{...}`). Formalize what the team's code does: read the code for the
equations and the pseudocode; where there is no code, write the standard form of the method the team names and
mark it `\missing{confirm against your code}`. Leave `\missing{...}` wherever the material is missing, with what
is needed.

### 7. Build
`python <skill>/scripts/build_report.py report` (from the project folder). Fix every error, undefined citation or
reference, and overfull line it lists. Without a working LaTeX: `--zip`, then compile `report.zip` on Overleaf.

### 8. Check, and read every page
`python <skill>/scripts/check_report.py report` and
`python <skill>/scripts/sources.py check related-work/references.bib --cited report/sections/*.tex`.
Fix every FAIL; fix every WARN or say why not. Then render the PDF to images (PyMuPDF:
`fitz.open("report/main.pdf")[i].get_pixmap(dpi=80)`) and look at every page: figures readable at print size,
tables inside the margins, equations right, nothing left from the template, the same numbers as facts.md and as
the talk. Rebuild and recheck until clean.

### 9. Tell the team what is done and what is open
Briefly: the files (report/main.pdf, the sources, figures, scripts); the `\missing` marks left and what each needs;
downloads still to make; the decisions that are theirs. Before submitting they run check_report.py one last time
(0 FAIL), and they can run the final-project self-check skill on the report and the talk together.

## When the team asks for only part of this
- "write the related work" / "make the bib": steps 3 and 6 for that section; every work downloaded and read.
- "formalize our method": section 4 with formalization.md.
- "check our report": steps 7 and 8 on their report; then fix what they agree to fix.
- "shorten the abstract": under 150 words, keeping the numbers.
