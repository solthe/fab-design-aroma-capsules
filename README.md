# Timed aroma capsules: computational design of edible capsules that release aroma on a schedule

MIT 6.4420 (Computational Design and Fabrication) project. Branch `sim-v2` holds the current work.

> **Correction in progress (2026-12-08).** Building a 3D simulator (E24) revealed numerical diffusion in
> our main 2D simulator, `aroma_sim`. At the grid we optimised on (0.15 mm), it smears the erosion front, so
> an aroma buried in the capsule starts releasing about 3-4 s early. Its mean timing is right; its release
> is spread over +-5 s instead of +-0.5 s. Three independent solvers agree on the correct curves: the
> validated 3D voxel solver, an independent 2D eikonal solver, and a new exact closed-form solver for
> concentric coats (`sim/shell_exact.py`, E29).
>
> | 5-coat recipe | old 2D (`aroma_sim`, dx 0.15) | exact | 3D (finest) |
> |---|---|---|---|
> | sequential: loss, lavender onset | 0.027, 9.4 s | 0.022, 14.3 s | 0.022, 14.3 s |
> | lavender first: loss, lime onset | 0.016, 13.1 s | 0.033, 19.3 s | 0.033, 19.3 s |
> | burst: loss, lavender onset | 0.037, 11.5 s | 0.039, 17.1 s | 0.039, 17.1 s |
> | alternating: loss, lavender onset | 0.038, 10.7 s | 0.023, 15.7 s | 0.023, 15.6 s |
>
> **All numbers below (E1-E28) were computed with the old solver and are being recomputed with the exact
> one** (plan: E30 in `sim/EXPERIMENTS.md`). Until then, read the conclusions as provisional. The
> qualitative ones (eater-to-eater spread dominates, size charts help, the burst target is bounded by
> physics) need re-establishing, and some design rankings change (lavender first reverses). The lab
> protocol's pre-registered onset predictions will be regenerated before any lab work.

**Goal (from the proposal).** Choose *when* each of two aromas should be smelled while eating, for example lime
first and then lavender. Then **compute** a layered edible capsule that releases them on that schedule,
instead of tuning layers by trial and error.

**Where it stands.** The design problem is solved for one eater. A 5-coat dip-coated capsule hits the proposal's
timing targets (lime peak at 5 s, lavender at 20 s, both within 3 s). The open problem is the **eater**:
people dissolve gelatin and clear their mouths at very different speeds, so no single capsule passes for more
than about a quarter of them. The best product we found is a **size chart**: two quick calibrations (gelatin
speed and mouth clearance) choose one of **6 variants**. A pre-registered lab protocol is ready
(`docs/LAB_PROTOCOL.md`).

![a 5-coat capsule eroding in the mouth](sim/runs/v2/anim/recipe_sequential.gif)

*The candidate deliverable, in the simulator (old 2D solver; to be re-rendered with the exact solver). **Left:** a slice through the capsule. Gelatin is orange,
isomalt pale blue and cocoa butter brown; green and purple tints mark the coats that carry lime and
lavender. Saliva eats the capsule from the outside in. **Middle:** aroma concentration in the mouth air
(solid) against the target (dashed). The dotted line is the first bite at 3 s, after which each material
speeds up by its own chew factor. **Right:** cumulative exposure as a share of the target. This is what
the f2 similarity test scores; f2 >= 50 counts as a pass.*

---

![one capsule, three eaters](sim/runs/v2/anim/eaters_sequential.gif)

*The same capsule for a slow (x0.7), typical and fast (x1.4) gelatin eater. Lavender arrives about 6 s
late or early, and f2 for lavender drops from 69 to 33 and 44. This is the problem the size chart solves.*

## 1. From input to output

```mermaid
flowchart LR
  A["Target<br/>(sketched lime and lavender<br/>curves over 0-60 s)"] --> D
  B["Design variables<br/>coats from the surface in:<br/>thickness, material, aroma dose"] --> S
  C["Eater rates<br/>sucking speed and chew factor per material,<br/>fat retention, mouth clearance, bite time"] --> S
  S["Simulator (JAX)<br/>level-set erosion of an axisymmetric slice<br/>-> aroma released per material<br/>-> mouth air: dC/dt = release - lambda C"] --> M
  M["Mouth-air curves C(t)"] --> L["Loss and FDA f2<br/>(cumulative + pointwise mismatch)"]
  L --> D["Optimiser cmaes_bl<br/>CMA-ES over coats +<br/>exact convex QP for doses"]
  D --> B
  L --> P["Product decisions<br/>robust design, size chart,<br/>which rates to measure"]
```

| stage | input | what happens | output |
|---|---|---|---|
| target | sketch of two curves (e.g. `sim/targets/sequential.json`: lime peaks at 5 s, lavender at 20 s) | normalised so the area equals the aroma dose / (mouth volume x clearance) | target curves C*(t) |
| design | K coats (K = 2-8), each with thickness >= t_min (0.3 mm for dip coating), a material and lime/lavender doses | turned into material and aroma fields on a 0.1-0.15 mm grid | simulator parameters |
| eater | 10 rates from the literature (`sim/PARAMS.md`), sampled log-uniformly over their ranges | each sample is one "eater" | simulator configuration |
| simulate | design + eater | the front moves in at each material's speed (x chew factor after the bite); dissolving cells release aroma; fat retains part of it; the mouth air washes out at rate lambda | C(t) for lime and lavender |
| score | C(t), C*(t) | loss = cumulative mismatch + 0.5 x pointwise mismatch; f2 = FDA dissolution similarity on cumulative %, every 5 s | loss, f2, onset/peak times |
| design search | target, eater(s) | `cmaes_bl`: CMA-ES over thicknesses and materials; the doses are found exactly by a convex QP | best coats + doses |
| product | many eaters, measured rates | robust objectives, size charts (variants chosen by measured rates), value-of-information analysis | recipe(s), assignment rule |

The four targets are in `sim/targets/`: **sequential** (lime then lavender), **lavender first**, **burst then
sustain** (a sharp lime burst over steady lavender) and **alternating**.

![targets](sim/targets.png)

## 2. Hypotheses, design choices and results

Each experiment states its hypothesis and how it was tested. Full write-ups, including negative results and
corrections, are in [`sim/EXPERIMENTS.md`](sim/EXPERIMENTS.md); a plain-language guide is in
[`docs/CONCEPTS_GUIDE.md`](docs/CONCEPTS_GUIDE.md).

| # | hypothesis | design choice and rationale | result |
|---|---|---|---|
| E1 | The checkpoint's free-form voxel optimiser stays best under literature material rates | Same simulator and loss for every method; literature rates replace the placeholders | **Refuted.** It lost to a hand-designed coated particle on all 4 targets (sequential 0.254 vs 0.120). A searchable, buildable representation beats raw freedom |
| E3 | Separating continuous doses (exact convex QP) from discrete coat choices (CMA-ES) finds better designs at equal cost | Matched budget of 3500 simulations, 5 seeds, against random search, CMA-ES, a surrogate, an LLM, BO and the checkpoint method | **Supported.** `cmaes_bl` is best on all 4 targets (0.033 / 0.020 / 0.047 / 0.037) |
| E4 | Fabrication resolution sets how sharp an aroma "note" can be | Same optimiser, minimum coat thickness from 0.1 mm (panning) to 1.2 mm (moulding) | **Supported.** The loss roughly doubles per process step; both aromas pass at <= 0.3 mm (dip coating) on 3 of 4 targets |
| E6 | A few coats are enough | K = 2-8 coats at 0.3 mm | Knee at 4-5 coats, so a **5-coat recipe** is the operating point. Seeds can land in worse basins at K <= 5: report the best of several (E6b, 10 seeds, running) |
| E8, E14, E21, E23 | The conclusions do not depend on numerical or model-form choices | Two independent solvers; gel diffusion; a finer dosing integration; swelling and saliva-flow variants | Rankings hold. Saliva flow is absorbed by calibration; **swelling only partly**, so the lab protocol tests it first |
| E9, E20 | A robust objective can make one capsule work for most eaters | Mean, CVaR, chance and an exact-f2 reformulation; tested on **256 fresh eaters** never used for selection | **Refuted.** At most 2-23% pass. Robust objectives cut the tail loss but not the pass share |
| E10 | A few rates explain most of the error | Sobol indices with bias correction and a permutation test | **Gelatin speed** explains 27-35%; clearance is next |
| E11 | Measuring the rates that matter beats measuring random ones | A virtual lab: measure k of the 10 rates with 10% error, redesign, test at the hidden truth | **Supported** for 4 measurements (Holm-adjusted p = 0.03 and 0.008) |
| E13, E20, E22 | A "size chart" (variants assigned by a quick calibration) closes much of the gap | Variants by measured gelatin speed (3-4 bands), or gelatin speed x clearance (3 x 2); assessed on fresh eaters with paired bootstrap | **Supported.** 3 variants: pass share +8-13 points. 3 x 2: a further +4-9 points and p90 -12-18%. Learned bands help only when a standard variant is added |
| E15 | Each capsule has a design space (QbD) | Pass maps over gelatin speed x clearance | A diagonal band; size charts more than double it; slow clearance is almost out of reach |
| E17 | Printed beads can make the hardest target (burst) pass | Beads with dilution inks, plus an **exact upper bound** over all release schedules | **Refuted by physics.** The bound needs lime layers <= 0.22 mm; the mouth's clearance blurs the burst |
| E25 | The proposal's own success criteria are met | Proposal's baselines (mixed matrix, coated particle, best of 20 random designs) vs ours; +/-10% changes; time-step convergence; a timing map | **Met:** lime then lavender, **peaks at 5 s and 19 s** (targets 5 / 20), f2 50 / 64; all +/-10% changes keep timing within 3 s; dt-converged. Baselines fail. **Not met:** the literal overlap clause; a published curve not yet reproduced. None of 2000 random designs in the proposal's 4-layer space hits the target window |
| E26 | A shop can certify "at least X% of the eaters we serve pass" | Learn-then-Test (conformal risk control) on the fresh-eater results | **Refuted.** Two calibrations predict pass/fail too weakly (the top quarter passes only about 50%) |

### Figures

**Fresh-eater test of every product (E20).** One capsule (grey) against size charts (orange). Bars are pass
shares and 90th-percentile losses on 256 eaters never used in design, with 95% bootstrap intervals. Look at
the step from grey to orange: information (a calibration) beats robustness. Burst has no size chart
because no variant can pass it (E17).

![size chart](sim/runs/v2/figs/readme_sizechart.png)

**What drives the error (E10).** Share of the loss variance explained by each uncertain rate. Gelatin
sucking speed dominates every target except burst, where clearance and isomalt matter. This is why the
size chart measures gelatin speed first and clearance second.

![sensitivity](sim/runs/v2/figs/readme_sensitivity.png)

**The price of fabricability (E4) and the number of coats (E6).** Loss against the minimum coat
thickness, i.e. the process. Loss against the number of coats, i.e. manufacturing steps.

![resolution](sim/runs/v2/figs/resolution.png)
![pareto](sim/runs/v2/figs/pareto.png)

**Matched-budget benchmark (E3).**

![bench](sim/runs/v2/figs/bench.png)

**Why the burst target cannot pass (E17).** The best lime f2 any release schedule can reach, against the
thinnest lime layer. At typical clearance (solid line), passing needs <= 0.22 mm, below dip-coating
resolution. Fast clearers (dashed, top) could pass.

![burst bound](sim/runs/v2/figs/readme_burst_bound.png)

**Design space (E15).** Which eaters (gelatin speed x clearance) each product serves.

![design space](sim/runs/v2/figs/design_space.png)

**Proposal checkup (E25): which timing pairs can be reached at all?** Each dot is a random design: grey from
the proposal's 4-layer space, orange from 5 coats at 0.3 mm. The box is the target +/-3 s, the circle the
optimised recipe. Almost no random design lands in the box; the optimiser does every time.

![timing map](sim/runs/v2/figs/e25_timing_map.png)

**Certificate (E26).** Share of eaters a shop could serve while certifying a pass rate. It collapses
above 40%.

![certify](sim/runs/v2/figs/e26_certify.png)

## 3. Progress

| status | item |
|---|---|
| done | Simulator v2 with literature rates, bite model, fat retention and mouth clearance; tests; two independent solvers |
| done | Optimiser `cmaes_bl`, benchmark, resolution and coat-count studies (E1-E8) |
| done | Robustness, sensitivity, virtual lab, perception, size charts, design space, model-form checks (E9-E15, E20-E23) |
| done | Statistical clean-up after review: fresh eaters, bootstrap CIs, Holm correction, bias-corrected Sobol; earlier claims corrected in place |
| done | Printed beads and the burst bound (E17); certificate (E26); pre-registered lab protocol |
| running | BO baselines at 500 designs (E3 table); optimality gap by enumeration (E16); value of information (E18); designing a better calibration sweet (E19) |
| done | Proposal checkup (E25) |
| running | E6b seed spread; **from 2D to 3D** (E24: a 3D voxel simulator validated against the 2D one, then a fracture-plane bite or off-axis beads) |
| done | **3D simulator (E24)** validated against exact solutions; it found numerical diffusion in the 2D solver. **Exact concentric-coat solver (E29)** agrees with 3D within 0.0004 loss |
| next | **E30: recompute everything with the exact solver** (re-optimise and re-test on fresh eaters) |
| running | Ideas from other fields (`sim/runs/v2/IDEAS_cross_field.md`): the bite time as a personalised control input (E27); a shared core with personalised outer coats (E28) |
| next | Lab study (`docs/LAB_PROTOCOL.md`): gelatin discs and swelling test, clearance test, then build the sequential 5-coat capsule and compare with the pre-registered predictions (lavender onset 9.4 s; 5.6-11.9 s across eaters) |

## 4. Reproduce

```bash
cd sim && pip install -r requirements.txt
python demo.py                                # one capsule, curves and snapshots
python bench.py --methods cmaes_bl --targets sequential --seeds 0 --budget 3500 --K 6 --out runs/v2/try.jsonl
python anim_capsule.py recipe sequential      # the animation above
python anim_capsule.py eaters sequential      # one capsule, slow / typical / fast eater
```

Run with `JAX_PLATFORMS=cpu` on CPU. The interactive results page is built by `sim/export_page_data.py` into `page/`.

| folder | contents |
|---|---|
| `sim/` | Simulator, optimisers and all experiments. Start at [`sim/README.md`](sim/README.md) and [`sim/EXPERIMENTS.md`](sim/EXPERIMENTS.md) |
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
