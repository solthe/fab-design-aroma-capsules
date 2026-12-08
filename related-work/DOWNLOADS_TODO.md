# Downloads still to do (by Thursday Dec 10)

These entries are in `references.bib` with `note = {download pending}`. Save each PDF as `related-work/papers/<key>.pdf`,
remove the `note = {download pending}` line, then run from `fab/`:

    /data/rbg/users/pblascof/envs/aroma/bin/python .claude/skills/final-report/scripts/sources.py check related-work/references.bib

and add its notes to `notes.md` (each is marked "not read" there). A work that is not downloaded must not be cited.

| key | work | DOI | MIT Libraries link | why pending / how |
|---|---|---|---|---|
| `meng2026emulsions` | Controlled oral destabilization of food emulsions for sequential aroma release and profiled flavour perception | https://doi.org/10.1016/j.foodhyd.2025.111929 | https://libproxy.mit.edu/login?url=https://doi.org/10.1016/j.foodhyd.2025.111929 | Paywalled (Elsevier); no open copy found. |
| `sadovoy2013lbl` | Layer-by-Layer Assembled Multilayer Shells for Encapsulation and Release of Fragrance | https://doi.org/10.1021/am401871u | https://libproxy.mit.edu/login?url=https://doi.org/10.1021/am401871u | Paywalled (ACS); not in PMC. |
| `harrison1998simulation` | Computer Simulation of Flavor Release from Solid Foods in the Mouth | https://doi.org/10.1021/jf980090f | https://libproxy.mit.edu/login?url=https://doi.org/10.1021/jf980090f | Paywalled (ACS). |
| `peltier2026digimouth` | Modeling aroma release during in vivo food oral processing using digimouth | https://doi.org/10.64898/2026.10.01.755679 | https://libproxy.mit.edu/login?url=https://doi.org/10.64898/2026.10.01.755679 | Free preprint, but bioRxiv blocks scripted downloads (HTTP 403). Open https://www.biorxiv.org/content/10.64898/2026.10.01.755679v1.full.pdf in a browser and save it. |
| `miyatake2026chewtect` | ChewTect: Designing Temporal Food Texture via Computational Molding | https://doi.org/10.1145/3800645.3812893 | https://libproxy.mit.edu/login?url=https://doi.org/10.1145/3800645.3812893 | Open access (CC BY) on the ACM DL, but the ACM DL blocks scripted downloads. Open https://dl.acm.org/doi/pdf/10.1145/3800645.3812893 in a browser and save it. |
| `li2025aromabite` | AromaBite: Augmenting Flavor Experiences Through Edible Retronasal Scent Release | https://doi.org/10.1145/3706599.3720200 | https://libproxy.mit.edu/login?url=https://doi.org/10.1145/3706599.3720200 | ACM DL blocks scripted downloads; possibly free in a browser (https://dl.acm.org/doi/pdf/10.1145/3706599.3720200), else through MIT Libraries. |
| `mercadeprieto2011failure` | Failure of elastic-plastic core-shell microcapsules under compression | https://doi.org/10.1002/aic.12804 | https://libproxy.mit.edu/login?url=https://doi.org/10.1002/aic.12804 | Paywalled (Wiley); the Birmingham repository has only the record, no full text. Note: published in AIChE J. 58 (2012), online Dec 2011. |
| `novak2018virtual` | Virtual Prototyping and Parametric Design of 3D-Printed Tablets Based on the Solution of Inverse Problem | https://doi.org/10.1208/s12249-018-1176-z | https://libproxy.mit.edu/login?url=https://doi.org/10.1208/s12249-018-1176-z | Paywalled (Springer); no open copy found. |
| `gupta2015printed` | 3D Printed Programmable Release Capsules | https://doi.org/10.1021/acs.nanolett.5b01688 | https://libproxy.mit.edu/login?url=https://doi.org/10.1021/acs.nanolett.5b01688 | Free author manuscript on PMC (PMC4536147), but PMC blocks scripted downloads. Open https://pmc.ncbi.nlm.nih.gov/articles/PMC4536147/ in a browser and save the PDF. |
| `lee2018capsules` | Microfluidic Production of Capsules-in-Capsules for Programed Release of Multiple Ingredients | https://doi.org/10.1002/admt.201800006 | https://libproxy.mit.edu/login?url=https://doi.org/10.1002/admt.201800006 | EPFL Infoscience record (http://infoscience.epfl.ch/record/256164) is behind a human-verification page; try it in a browser, else MIT Libraries. |
| `saltelli2010variance` | Variance based sensitivity analysis of model output. Design and estimator for the total sensitivity index | https://doi.org/10.1016/j.cpc.2009.09.018 | https://libproxy.mit.edu/login?url=https://doi.org/10.1016/j.cpc.2009.09.018 | Paywalled (Elsevier). |
| `moore1996f2` | Mathematical comparison of dissolution profiles | - | https://libraries.mit.edu (no DOI: request the article) | Pharmaceutical Technology 20(6):64-74, 1996; no DOI, not online open. Request through MIT Libraries (interlibrary loan / Barton) or drop it and cite only fda1997dissolution, which defines f2. |

Easiest first: `peltier2026digimouth`, `miyatake2026chewtect`, `gupta2015printed` are free in a normal browser
(the sites only block scripts). The proposal's core state-of-the-art papers still pending are Meng, Sadovoy,
Harrison, Peltier, Miyatake, Li and Mercade-Prieto: get these first; Novak, Lee, Saltelli, Moore are optional.
