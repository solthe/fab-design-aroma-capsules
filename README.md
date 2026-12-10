# Timed aroma capsules: computational design of edible capsules that release aroma on a schedule

MIT 6.4420 (Computational Design and Fabrication) project. Branch `sim-v2` holds the current work.

**Course submission:** the [final report (PDF)](report/main.pdf) with its LaTeX source in [`report/`](report/), the [talk](presentation/deck.pptx) and how to [reproduce](#4-reproduce) every result.

**Start here:** the interactive website, https://solthe.github.io/fab-design-aroma-capsules/ (GitHub Pages, built from `walkthrough/` by `.github/workflows/pages.yml`) · the [full report](REPORT.md) · the interactive walkthrough in [`walkthrough/`](walkthrough/)
(live simulator, 3D model, build guide; open `walkthrough/index.html` through a local web server) · the
[print kit](sim/runs/v2/printkit/) · the [experiment log](sim/EXPERIMENTS.md) (E1–E33, including failures
and corrections).

> **Correction completed (2026-12-08).** A 3D simulator (E24) exposed numerical diffusion in our first
> simulator (`aroma_sim`): at 0.15 mm it smeared the erosion front, so buried aromas released 3–4 s early.
> We wrote an exact closed-form solver for concentric coats (`sim/shell_exact.py`, E29), validated against
> the 3D solver within 1–2%, and **recomputed the project with it** (E30 core re-optimization, E30b eaters,
> E31 3D, E33 print kit). All numbers below are on the exact solver unless marked "old solver". The full
> old-against-exact table of every headline claim is in [REPORT.md](REPORT.md) (section 4.4).

**Goal (from the proposal).** Choose *when* each of two aromas should be smelled while eating, for example
lime first and then lavender. Then **compute** a layered edible capsule that releases them on that schedule,
instead of tuning layers by trial and error.

**Where it stands.**
- **Designed:** a 5-coat dip-coated capsule (coats ≥ 0.3 mm) meets every timing criterion of the proposal.
  Lime starts at 1.0 s, lavender at 12.7 s (target 11.4 s), with peaks at 4 and 20 s and f2 57/75 (pass is
  50). It holds under ±10% changes of every rate.
- **Printable:** a print kit makes it, with two-part molds per coat (silicone masters for food safety),
  build sheets and pre-registered lab predictions.
- **Open problem: the eater.** People dissolve gelatin and clear their mouths at very different speeds. The
  best single capsule passes for 30% of 256 fresh simulated eaters; a 3×2 **size chart** of variants reaches
  42%.
- **Build rule:** load the aroma by weighed mass per coat, never by bath concentration (E32b): that one
  process choice matters more than any design change tested.
- **Next:** calibrate the material rates in the lab (`docs/LAB_PROTOCOL.md`, isomalt first for this recipe).

![the sequential capsule eroding in the mouth, exact solver](sim/runs/v2/anim/recipe_sequential_exact.gif)

*The deliverable under exact physics. **Left:** a slice through the capsule; colors mark materials, green
and purple tints the lime and lavender coats; saliva eats it from the outside in. **Middle:** aroma in the
mouth air (solid) against the target (dashed); the dotted line is the first bite at 3 s. **Right:**
cumulative exposure as a share of the target, which f2 scores.*

| | | |
|---|---|---|
| ![lavender first](sim/runs/v2/anim/recipe_lavender_first_exact.gif) | ![alternating](sim/runs/v2/anim/recipe_alternating_exact.gif) | ![burst](sim/runs/v2/anim/recipe_burst_then_sustain_exact.gif) |
| *Lavender first: 0.0094, f2 82/60* | *Alternating: 0.0201, f2 61/67* | *Burst then sustain: 0.0216, lime f2 46 fails (physics bound, E17)* |

![one capsule, three gelatin eaters](sim/runs/v2/anim/eaters_sequential_exact.gif)

*The new sequential recipe for a slow (×0.7), typical and fast (×1.4) gelatin eater, exact solver. Unlike the
old recipe (lavender f2 69 → 33 and 44), all three pass (lavender f2 58 / 74 / 74). The lavender now sits in
slow isomalt, so gelatin speed hardly matters, and this recipe's sensitivity has moved to the isomalt chew
factor (E30b, Sobol). The animation's title, "why a size chart is needed", was written for the old recipe;
across all 10 rates the size chart still adds +14 points (E30b).*

## 1. From input to output

```mermaid
flowchart LR
  A["Target<br/>(sketched lime and lavender<br/>curves over 0-60 s)"] --> D
  B["Design variables<br/>coats from the surface in:<br/>thickness, material, aroma dose"] --> S
  C["Eater rates<br/>sucking speed and chew factor per material,<br/>fat retention, mouth clearance, bite time"] --> S
  S["Exact solver (shell_exact)<br/>closed-form front arrival per coat<br/>-> aroma released by eroded volume<br/>-> mouth air: dC/dt = release - lambda C"] --> M
  M["Mouth-air curves C(t)"] --> L["Loss and FDA f2"]
  L --> D["Optimizer cmaes_bl<br/>CMA-ES over coats +<br/>exact convex QP for doses"]
  D --> B
  L --> P["Products and fabrication<br/>recipes, size charts, 3D checks (aroma3d),<br/>print kit (molds, build sheets)"]
```

| stage | input | what happens | output |
|---|---|---|---|
| target | sketch of two curves (e.g. `sim/targets/sequential.json`) | normalized so the area equals the aroma dose / (mouth volume × clearance) | target curves C*(t) |
| design | K coats (2–8), each ≥ t_min (0.3 mm for dip coating), a material and lime/lavender doses | coat depths by a softmax map, materials by argmax | coat description |
| eater | 10 rates from the literature (`sim/PARAMS.md`), sampled log-uniformly | each sample is one "eater" | rates |
| simulate | design + eater | exact arrival time of the front in each coat (speed × chew factor after the bite); release ∝ eroded volume; fat retention; mouth clearance | C(t) for lime and lavender |
| score | C(t), C*(t) | loss = cumulative + 0.5 × pointwise mismatch; f2 on cumulative %, every 5 s | loss, f2, onsets, peaks |
| search | target, eater(s) | `cmaes_bl` (`sim/exact_bl.py`): CMA-ES over thicknesses and materials, doses by an exact convex QP; 3,500 designs per run, best of 10 seeds | recipe |
| 3D | recipe or voxel design, crack scenarios | eikonal arrival times on a voxel grid (`sim/aroma3d.py`, `sim/e31_core.py`) | fracture robustness, non-concentric designs |
| fabricate | recipe | per-coat two-part molds, silicone masters, build sheet (`sim/e33_printkit.py`) | STL/3MF, BUILD.md |

![targets](sim/targets.png)

## 2. Hypotheses, design choices and results

Each row is pre-registered in [`sim/EXPERIMENTS.md`](sim/EXPERIMENTS.md), with its full write-up including
negatives. The "verdict" column is on the exact solver; where the old solver said otherwise, it is noted.

| # | hypothesis | design choice and rationale | verdict (exact solver) |
|---|---|---|---|
| E3 | Exact QP for doses + CMA-ES for coats is the best search | matched budget against random, CMA-ES, surrogate, LLM, BO, voxel gradients (old solver) | **Supported (old solver);** on exact physics cmaes_bl seeds agree within 0.002 from K 5 |
| E4 | Fabrication resolution sets how sharp a note can be | min. coat thickness 0.1–1.2 mm, K 8 (6 / 4 where 8 do not fit), 10 seeds | **Only above 0.3 mm.** Flat to 0.3 mm (dip = panning); molding at 1.2 mm costs 3.5–6×. The old rise below 0.3 mm was front smear |
| E6 | A few coats are enough | K 2–8 at 0.3 mm, 10 seeds; then exhaustive enumeration with exact gradients (E32a) | **Supported.** 5-coat recipes 1.5–2× better than the old numbers. Enumeration shows the knee is at **4 coats** (5 for alternating): the optimizer's logit box hid thin coats at small K |
| E9, E20 | A robust objective makes one capsule work for most eaters | mean, CVaR, chance, f2-pass objectives; 256 fresh eaters | **Refuted.** Best single capsule 30% [25–34]; robust objectives cut the tail but lower the pass share (−4 to −13 points) |
| E10 | A few rates explain the error | bias-corrected Sobol, 8,192 draws | **Design-dependent.** Gelatin speed for lavender first and alternating; the isomalt chew factor for the new sequential recipe (its spacer coats) |
| E11 | Measuring the right rates beats random | virtual lab, Holm correction | Lavender first yes (p 0.008); sequential borderline (0.053) |
| E13, E22 | A size chart closes much of the gap | variants by measured gelatin speed (× clearance) | **Supported.** 3 variants +9–14 points; 3×2 best (42 / 41 / 30%). Learned bands no longer beat equal bands |
| E17 | Burst can pass | exact upper bound over all release schedules | **Refuted by physics:** lime f2 ≤ 47.4 with these materials; every design, 3D included, stays under it |
| E25 | The proposal's criteria are met | proposal baselines, ±10%, timing map | **Met.** Order, onsets and peaks within 3 s; min f2 53 under ±10%; baselines fail |
| E26 | A shop can certify a pass rate | Learn-then-Test | **Refuted.** Certifying ≥ 50% serves ≤ 1% of eaters |
| E24, E29 | Our simulator is numerically right | 3D eikonal solver, 2D eikonal, closed form | **It was not** (front smear); exact solver agrees with 3D within 1–2% |
| E31 | Cracks and 3D geometry matter | fracture scenarios, robust coats, pockets/channels, print-aware optimization | Cracks triple the loss of burst/alternating optima; robust coats recover 30–65%. 3D features match but do not beat more coats |
| E33 | The recipes can be built | molds per coat, silicone masters, build sheets | 154/154 meshes watertight; most coats < 0.5 mm must be dip-coated; hot isomalt melts gelatin parts (workaround in kit) |
| E32 | Improvements the exact solver makes cheap: global optimality, tolerance, new materials, many training eaters | pre-registered in `sim/runs/v2/e32/PREREG.md`; enumeration + L-BFGS with exact gradients; 4,096 thickness draws; 2,048 extra fresh eaters | **Meter the aroma by weight:** bath dosing with 15% coat variation drops pass at the typical eater to 8–25% (metered: 82–95%). 4 coats suffice. Whipped gelatin (×3 speed) gives the first passing burst design. 512 training eaters remove overfitting but do not beat the size chart |

### Figures

**Coats and resolution on the exact solver (E30).** Left: best (solid) and median (dotted) loss of 10 seeds
against the number of coats. Right: against the thinnest coat a process can make.

![E30 core](sim/runs/v2/figs/e30_core.png)

**Size charts on fresh eaters (E30b).** Pass share and 90th-percentile loss on 256 eaters never used in
design, with 95% bootstrap intervals.

![E30 size chart](sim/runs/v2/figs/e30_sizechart.png)

**Old against exact (E30b).** Each product scored three ways: the old number, the old design under exact
physics, and the re-optimized design.

![old vs exact](sim/runs/v2/figs/e30_old_vs_exact.png)

**Proposal checkup (E30).** Reachable onset and peak pairs for random designs (gray: proposal's 4-layer
space; orange: 5 coats at 0.3 mm). Box: target ±3 s; circle: the recipe.

![timing map](sim/runs/v2/figs/e30_timing_map.png)

**Cracks (E31).** Expected loss of the exact optimum and the fracture-robust design over held-out crack
scenarios.

![E31 robust](sim/runs/v2/figs/e31_robust.png)

![cracked capsule in 3D](sim/runs/v2/anim/e31_robust_alternating.gif)

*The exact and the robust alternating design hit by the same 2-crack bite, side by side (3D voxel solver).*

**Print kit (E33).** Mold halves, silicone master, a centered section, and 4× cut-away teaching models.

![print kit](sim/runs/v2/figs/e33_printkit.png)
![build](sim/runs/v2/anim/e33_build.gif)

**Manufacturing tolerance (E32b).** Mean loss (top) and pass probability at the typical eater (bottom)
against coat-thickness variation. Dotted: metered aroma doses stay near 90–100%; the bath-concentration lines
collapse.

![tolerance](sim/runs/v2/figs/e32_tolerance.png)

**Is the optimizer finished? (E32a).** Enumerated optimum (blue) against the best of 10 CMA-ES seeds
(orange); at K 4 sequential and burst reach the 5-coat level.

![gap](sim/runs/v2/figs/e32_gap.png)

**Why burst cannot pass (E17).**

![burst bound](sim/runs/v2/figs/readme_burst_bound.png)

## 3. Progress

| status | item |
|---|---|
| done | Simulator with literature rates, bite, fat retention, clearance; optimizer `cmaes_bl`; benchmark (E1–E8, old solver) |
| done | Robustness, sensitivity, virtual lab, size charts, design space, model-form checks, statistics clean-up (E9–E23) |
| done | 3D voxel solver (E24); found the front smear; exact concentric solver (E29) |
| done | **E30:** 480 re-optimizations on the exact solver (80 coarse-resolution runs redone after a feasibility bug); new recipes in `sim/runs/v2/recipes_exact/`; proposal checkup and lab predictions |
| done | **E30b:** eater pipeline (robust design, size charts, Sobol, virtual lab, certificate) on the exact solver |
| done | **E31:** fracture-robust coats, non-axisymmetric designs, print-aware 3D optimization and G-code |
| done | **E33:** print kit (molds, silicone masters, display models, build sheets) |
| done | Walkthrough page (`walkthrough/`) and full report (`REPORT.md`) |
| done | **E32** improvements: enumeration, tolerance, new materials, many training eaters; lab protocol and build sheets updated (metered dosing, 4-coat option) |
| done | **E34:** same-budget baselines and a PILL-CoDe-style gradient method. **E35:** certified lower bound by branch and bound |
| next | Lab: coupon tests of the three dissolution speeds and of fracture, then build the sequential capsule and compare with the predictions (lavender onset 12.7 s; 8.2–26.8 s across eaters) |

## 4. Reproduce

Everything below runs on CPU. Python 3.12, from the `sim/` folder, with `export JAX_PLATFORMS=cpu`. The run
files of every result are in the repository, so the analysis and figure steps work without rerunning the
optimizations. The optimizations are deterministic: rerunning `sequential`, K = 5, seed 0 gives the stored loss
0.013834 and f2 57.3 / 74.0 exactly (24 s on one core).

```bash
cd sim
pip install -r requirements.txt          # core: simulator, optimizer, bounds, print kit
pip install -r requirements-extra.txt    # optional: BO baseline, talk and report figures
export JAX_PLATFORMS=cpu
python demo.py                           # one capsule: curves and snapshots
```

| result in the report and talk | command (from `sim/`) | output |
|---|---|---|
| Recipes, Table 3, coats and thickness ablations, Table 5 (E30, 480 runs of 3,500 designs) | `xargs -P 10 -L 1 python e30_run.py < runs/v2/e30/core/jobs.txt` (each line: target K seed t_min nsub budget), then `python e30_core_analyse.py` | `runs/v2/e30/core/*.json`, `runs/v2/recipes_exact/*_K5.json` |
| Comparison at equal budget, Table 4 and Figure 10 (E34) | `xargs -P 12 -L 1 python e34_baselines.py < runs/v2/e34/jobs.txt`, `xargs -P 8 -L 1 python e34_pillcode.py < runs/v2/e34/jobs_pill.txt`, then `python e34_analyse.py` | `runs/v2/e34/table.md`, `summary.json` |
| Certified lower bound, Figure 8 (E35) | `python novelty/bnb_run.py <target> 4000 4` for each target, `python novelty/r2_validity.py <i> 4` for i = 0..3 | `runs/v2/novelty/r2_bnb_*.json`, `r2_valid_*.json` |
| Timing map, Figure 9 | `python novelty/r2_map.py <i> 4` for i = 0..3 | `runs/v2/novelty/r2_map_*.json` |
| 3D solver check, Figure 4 | `python ../presentation/scripts/check_3d.py` | `presentation/data/check_3d.json` |
| Simulated eaters and size charts (sim-to-real, Table 2) | `python e30_fresh.py`, then `python e30_analyse.py` | `runs/v2/e30/eaters/` |
| Print kit (molds, build sheets) | `python e33_printkit.py` | `runs/v2/printkit/` |
| Every other experiment (E0 to E35) | the script and command named in its entry | see `sim/EXPERIMENTS.md` |

Figures, report and talk (from the project folder):

```bash
(cd sim && python ../presentation/scripts/make_figs.py report)   # report/figures/*.pdf (run from sim/: it reads targets/)
(cd sim && python ../presentation/scripts/make_figs.py slide)    # presentation/figures/*.png and the results video
python presentation/scripts/make_sota_fig.py                              # slide 5: prior designs, cropped from related-work/papers
python .claude/skills/final-report/scripts/build_report.py report        # report/main.pdf (tectonic or latexmk)
python .claude/skills/final-presentation/scripts/build_deck.py presentation/outline.md presentation/deck.pptx
python presentation/scripts/add_qr.py presentation/deck.pptx             # title-slide QR code (needs node)
python presentation/scripts/add_citations.py presentation/deck.pptx      # short-form sources at the foot of slides
```

The interactive results page is built by `sim/export_page_data.py` into `page/`, and the website by
`sim/export_walkthrough_data.py` into `walkthrough/`.

| folder | contents |
|---|---|
| `sim/` | Simulator, optimizers and all experiments. Start at [`sim/README.md`](sim/README.md) and [`sim/EXPERIMENTS.md`](sim/EXPERIMENTS.md) |
| `docs/` | [`CONCEPTS_GUIDE.md`](docs/CONCEPTS_GUIDE.md) (plain-language guide), [`LAB_PROTOCOL.md`](docs/LAB_PROTOCOL.md), [`RELATED_PHARMA.md`](docs/RELATED_PHARMA.md) |
| `page/` | Interactive results page |
| `checkpoint/`, `proposal/` | Course deliverables |
| this folder | Prior-art database (below) |

## Prior-art database

Step 1 of the 6.4420 project. A searchable database of prior work, plus a coverage matrix
that shows which parts of the project each paper already covers. The matrix is slide 2
(state of the art).

## Files

| File | What |
|---|---|
| `harvest.py` | Pulls candidates from the OpenAlex API (30 title+abstract queries in 6 fields) and seed papers verified in the 2026-10-16 sweep. Writes `raw/openalex/*.json`; queries already on disk are skipped. |
| `curation.csv` | **Edit this.** The hand-judged core papers: one row each, with a 0 / 0.5 / 1 value for each project ingredient, a key claim and a limitation. Rows without a DOI (e.g. the gum patent) are added as manual entries. |
| `build_db.py` | Builds `papers.db` (SQLite): `papers`, `hits` (which query found what), `coverage`, `ingredients`, and an FTS5 index `papers_fts`. |
| `search.py` | Command-line search (BM25), with filters, and `--matrix` to print the matrix. |
| `export_viewer.py` + `viewer_template.html` | Write `viewer.html`: one self-contained page with the matrix and live search. |

## Ingredients (matrix columns)

edible / food system · aroma or flavor payload · multiple payloads, timed · in-mouth triggers
(saliva, chewing) · physics model / simulation · inverse design / optimization · fabricated design.

The **core** rows are judged by hand from abstracts. **Auto** tags on the other ~400 papers come from
keyword matching on title and abstract and will be wrong sometimes. Use them for search filtering,
not as evidence.

## Run

```bash
python3 harvest.py
```

```bash
python3 build_db.py && python3 export_viewer.py
```

```bash
python3 search.py "sequential aroma release" --core
```

```bash
python3 search.py "rupture OR fracture" --covers simulation
```

```bash
python3 search.py --matrix
```

FTS5 query syntax: words are ANDed; also "exact phrase", OR, NEAR(a b, 5), prefix*.

## Known gaps

- Only one source (OpenAlex). Without an API key, requests share a small free daily budget.
- AromaBite (CHI EA 2025) and ChewTect (DIS 2026): only the abstracts or summaries were read.
- Patents beyond US 4485118 have not been searched systematically.
- Next, after the pitch: `compounds` (PubChem), `materials` and `release_timing` (the lecture 7 dataset).
