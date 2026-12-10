# Downloads still to do (by Thursday Dec 10)

Status Dec 10: eleven papers downloaded, checked against their entries and cited (Saltelli is downloaded but not used in
the report). Still missing: Moore 1996, left uncited (the FDA guidance defines f2).

These entries are in `references.bib` with `note = {download pending}`. Save each PDF as `related-work/papers/<key>.pdf`,
remove the `note = {download pending}` line, then run from `fab/`:

    /data/rbg/users/pblascof/envs/aroma/bin/python .claude/skills/final-report/scripts/sources.py check related-work/references.bib

and add its notes to `notes.md` (each is marked "not read" there). A work that is not downloaded must not be cited.

| key | work | DOI | MIT Libraries link | why pending / how |
|---|---|---|---|---|
| `moore1996f2` | Mathematical comparison of dissolution profiles | - | https://libraries.mit.edu (no DOI: request the article) | Pharmaceutical Technology 20(6):64-74, 1996; no DOI, not online open. Request through MIT Libraries (interlibrary loan / Barton) or drop it and cite only fda1997dissolution, which defines f2. |

Easiest first: `peltier2026digimouth`, `miyatake2026chewtect`, `gupta2015printed` are free in a normal browser
(the sites only block scripts). The proposal's core state-of-the-art papers still pending are Meng, Sadovoy,
Harrison, Peltier, Miyatake, Li and Mercade-Prieto: get these first; Novak, Lee, Saltelli, Moore are optional.
