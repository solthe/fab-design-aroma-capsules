# Novel contributions for the final talk and report: proposals and feasibility checks

Written 2026-12-08 (Tue) for the Thu 2026-12-10 deadline. Code: `sim/novelty/`. Outputs: `sim/runs/v2/novelty/`.
Pre-registration (written before any bound or rounding run): `sim/runs/v2/novelty/PREREG.md`.
Every number below comes from those files. Citations are marked **[verified]** (checked this session),
**[db]** (in `papers.db`, summary only, full text not read) or **[unverified]** (from memory, check before citing).

## 0. Round 2 results (2026-12-08, E35 in `sim/EXPERIMENTS.md`; pre-registered in `runs/v2/novelty/PREREG.md`)

All results are model-only. Verdicts against the round-2 pre-registration:

| item | target | result | verdict |
|---|---|---|---|
| R2-1 branch-and-bound bound | best / LB <= 1.10 on all 4 | 1.030 / 1.035 / 1.028 / 1.098 (seq / lav / burst / alt) | pass |
| R2-2 close from above | > 1% better than E32a at the same K on >= 1 target | seq K5 -1.7%, lav K5 -1.3%, alt K4 -1.1% | pass |
| R2-3a fast relax-and-round | < 2 s per (target, K) | 0.2 s (K3), 0.6-0.7 s (K4), 1.9-2.2 s (K5), 7 s (K6) | fail (K >= 5) |
| R2-3b rounded quality | within 10% at K4-6, 20% at K3 | burst K4/5 1.16/1.12, alt K5 1.21 over; with polish all <= 1.032 | fail (rounded only) |
| R2-4 validity | 0 violations on >= 2,000 designs | 2,400 designs, 257 eaters, 196 3D/cracked curves: 0 | pass after a bug fix |
| R2-5 timing map | proposal target reachable | yes (f2 59.6 / 75.0); 60 targets certified impossible, 164 passed, 1 open | pass |
| R2-6 tolerance | all-gelatin: metered >= 93.7%, bath >= 2 x 8.5% | 95.4%, 19.2% | pass |

**Certificate, with the K each number refers to.**
- Best known: sequential and alternating at K 8 (E30); lavender first and burst at K 6 (new in round 2).
- 5-coat columns: the E30 recipes, and the best 5-coat designs now on file.

| target | B&B lower bound (any K) | best known / LB | E30 5-coat recipe / LB | best 5-coat / LB |
|---|---|---|---|---|
| sequential | 0.01301 | 1.030 (K 8) | 1.054 | 1.036 |
| lavender first | 0.00879 | 1.035 (K 6) | 1.065 | 1.039 |
| burst then sustain | 0.01976 | 1.028 (K 6) | 1.093 | 1.037 |
| alternating | 0.01314 | 1.098 (K 8) | 1.526 | 1.535 |

**What changed since round 1.**
- The round-1 relaxation let the first release take any shape under the rate cap. The branch and bound
  forces each outer coat's release to be one concentration times its eroded volume. Most of the round-1 gap
  was the early aroma, so this closes it.
- Node bounds are solved by fully corrective Frank-Wolfe with a Lagrange dual certificate, about 1 s each.
- The stress test found a real bug in the first version (an invalid cap on coat concentration). It was fixed
  and every B&B run redone; the old runs are archived in `runs/v2/novelty/r2_bnb_buggy/`. The global
  bounds did not change at 4 digits.

**New designs.**
- Polished relax-and-round gives new bests at fixed K. For sequential, the 5-coat design is gelatin 0.34,
  isomalt 0.33, gelatin 0.36, isomalt 0.30 mm, then a gelatin core (loss 0.01348).
- On the 256 test eaters it passes 27.7% against the recipe's 22.7% (+5.1 points [+0.8, +9.4]). It is also
  better under 15% thickness error with bath (20.6% vs 8.5%) or metered doses (96.1% vs 93.7%).
- It was one of 3 candidates scored, so this is a lead.

**Timing map.** The reachable set of sequential-type targets has a single boundary, set by lime: a lime peak
before about 4 s is certified impossible, whatever the lavender delay. Every target with a lime peak of 4.3 s
or later is met by a 5-coat capsule, except one open cell. The predicted short-delay impossible band does not
exist.

**Files.**
- Code: `sim/novelty/bnb.py`, `bnb_run.py`, `r2_round.py`, `r2_verify.py`, `r2_validity.py`, `r2_map.py`,
  `r2_tol.py`, `r2_figs.py`.
- Data in `runs/v2/novelty/`: `r2_bnb_{seq,lav,bur,alt}.json`, `r2_round_*.json`, `r2_verify.json`,
  `r2_nodecheck.json`, `r2_valid_*.json`, `r2_map_*.json`, `r2_tol.json`.
- Draft figures: `fig_r2_certificate.png`, `fig_r2_timing_map.png`.

**Caveats.**
- These are bounds of the model.
- They assume dose regions of at least 0.3 mm. Graded doses (thinner dose regions, E30 n4, E34) score below
  them, which is consistent.
- The bound tier "any release mechanism" is the round-1 clearance-only bound. The branch and bound applies
  to concentric capsules only.

**Recommendation for the talk and report.** Use one slide each for:
1. the certificate figure: "no concentric capsule can beat ours by more than 3-10%";
2. the timing map: the proposal's promised map, with a certified impossible region and the proposal target
   inside the reachable region;
3. optionally, the eater-share upper bound ("at least 21% of mouths cannot be served by any capsule").

In the report, put the method (relaxation, branch and bound, dual certificate) in methods, and the stress
test, including the bug it caught, in validation. Keep relax-and-round as a fast initialiser (0.2-2 s for
K <= 5, then a 1-6 s polish), not as "search-free".

## 1. What is already novel, and what a grader will attack

**Already genuinely new (relative to `papers.db` and the proposal's 12 references):**
- Inverse design of *aroma timing in the mouth*, with chewing (bite clock), clearance and fat retention. The
  closest work, PILL-CoDe [db], designs pills for drug release over hours, with no chewing, aroma or mouth-air
  model. AromaBite [db] and ChewTect [db] design edible structure for other goals.
- An exact, closed-form solver for concentric coats under a time-warped bite clock (E29). Its forward pass
  takes about 1.5 ms, and its JVP is exact (E32 lib).
- A bilevel split (global search over geometry and materials, exact convex QP over doses), plus honest
  statistics over eaters: fresh test sets, paired bootstrap, Holm correction, Sobol indices and
  Learn-then-Test certification (a negative result).
- Fabrication findings: meter the aroma by mass rather than by bath concentration (E32b); use 4 coats at
  0.3 mm (E32a); a print kit (E33).

**Weakest points (what Matusik or a grader would attack), most damaging first:**
1. *No physical validation.* Every number is model against model. Rates come from the literature, and no
   capsule was built or measured. We cannot fix this by Thursday, so we have to say so plainly.
2. *"Is the optimiser any good, and is the problem even hard?"* E32a showed that CMA-ES missed the optimum by
   13–63% in four small-K cells, and that the enumeration is not a certificate. After a simulator correction,
   readers will also ask how much to trust any "optimal" claim. We have no statement of how far from the
   best possible capsule we are.
3. *The proposal promised "a map of which start-time pairs are possible" and "if 5 s / 20 s is impossible,
   say so".* Only E17 approached this, with a heuristic lime-only bound for burst.
4. *30% pass share* across eaters, and no certifiable pass rate. A grader will ask whether that is physics or
   our method.
5. *The story is diffuse:* 33 experiments, many of them negative. The talk needs one sharp computational idea.
6. *The model is simple* (1D erosion, one compartment, no diffusion). Inverse design that leans on a 1D
   closed form may look like overkill (a black-box ES on a nearly convex 1D problem).

Proposals P1–P3 below answer weaknesses 2–6 directly. They turn the model's simplicity into a strength: it
is what makes *certificates* possible.

## 2. Ranked proposals (novelty x feasibility by Thursday x grade impact)

### P1. Certified physical bounds: how good can *any* capsule be? (RECOMMENDED; prototyped, see section 3)
**Claim.** A convex relaxation of the design space gives a certified lower bound on the loss, and a certified
upper bound on f2, for *every* concentric capsule (any number of coats, any materials, any doses, coats
≥ h). A second, looser tier covers *any* release mechanism (3D, cracks, beads). With these bounds we can
certify that the recipes are within 13–26% of the global optimum, and prove that no concentric capsule
made from these materials can pass the burst target.

**Why it is new.**
- The closest methodology is computational bounds in photonic inverse design: Angeris, Vučković & Boyd,
  "Computational Bounds for Photonic Design", ACS Photonics 6(5):1232–1239, 2019 **[verified]**. They use
  Lagrange duality on a nonconvex physics constraint.
- Our relaxation is different, and simple. It exploits a structural fact of erosion: *at any instant only one
  coat is eroding*. So each aroma's release rate is capped by (fastest front advance) / (minimum coat
  volume) times the aroma's total mass. Mouth-air clearance is linear, so the problem becomes a box- and
  budget-constrained QP, and a Frank–Wolfe gap certifies it.
- We found no bounds of this kind in `papers.db` (searches for "bound*", "fundamental limit*",
  "reachab*/achievab*" return nothing relevant). PILL-CoDe [db] reports optimised designs without
  optimality bounds (from its summary; full text not checked).
- Our own E17 is the precursor. It was a heuristic, lime-only, f2-only bound for one target, and it was not
  certified (it says "slightly optimistic").

**Hypotheses (pre-registered).**
- H-N1a: the relaxation is valid.
- H-N1b: best known loss / LB ≤ 1.25 on ≥ 2 targets.
- H-N1c: the burst lime f2 bound is < 50.
- H-N1d: ≥ 60% of fresh eaters are individually servable (sequential).

**Experiment.**
- Scripts: `novelty/bound.py`, `n1_check.py`, `n1_pop.py`, `n1_burst_speed.py`.
- Remaining for Thursday:
  - a "reachability map": sweep the target's lavender onset (and lime peak width) over a grid, then plot the
    max-f2 bound and the achieved f2 of the relax-and-round design (P2);
  - bounds for the 3×2 chart's eaters.
- Compute: about 3 CPU-s per QP, so the map (20×20 targets × 2 tiers) takes about 1 CPU-hour (parallel on 40
  cores: minutes).

**Figures and tables.**
- (i) A "certificate" table per target: best known, LB (speed-limited), LB (any mechanism), ratio.
- (ii) A bar chart of burst lime f2: the bound against gelatin speed multiplier, with the 50 line and E32c's
  achieved points.
- (iii) A reachability map, with "impossible" shaded.
- (iv) A bar on the E30 size-chart figure: the share of eaters no concentric capsule can serve.

**Risks.**
- The bounds are bounds *of the model*, not of reality.
- The relaxation decouples the two aromas, so the alternating LB may be loose.
- Discretisation: the bound uses the solver's own sub-step grid (validated, section 3).

### P2. Relax-and-round: inverse design without search (RECOMMENDED; prototyped)
**Claim.** The time-to-depth map is closed form (the warped bite clock). So the relaxed optimal release
schedule from P1 can be turned into a buildable K-coat capsule with *no sampling*:
1. map release to concentration in depth;
2. fit it optimally with K piecewise-constant coats of at least 0.3 mm, by dynamic programming;
3. dose the coats with the exact QP.

The rounded designs land within 1–20% of the exhaustively enumerated optimum. The bound from P1 brackets them
from below.

**Why it is new.** This is the standard "relax, then round, with a certificate" pattern from combinatorial
optimisation, applied to fabrication-constrained release design. Pharma inverse design (PILL-CoDe [db];
"Computational design of personalized drugs via robust optimization under uncertainty", arXiv 2507.16470
[db]) uses gradient or sampling search. The caller's idea of "onset times as explicit functions of thickness"
is used here: thickness = v·(W(t_out) − W(t_in)). But inverting the onsets alone would ignore curve shape, so
we invert the whole relaxed release schedule instead.

**Hypothesis (pre-registered).** H-N2: at K = 5 the result is within 20% of the E32a optimum on ≥ 2 targets,
in under 2 s.

**Experiment.** `novelty/n2_round.py` (done for the nominal eater). For Thursday:
- also round per material sequence (the front is no longer all-gelatin);
- time the DP and QP alone, without JIT;
- run the same pipeline per eater, which gives a "personalised capsule in one shot" (feeds P3).

Compute: minutes.

**Figure.** One panel per target: the LB line, the relaxed curve, the rounded K = 4/5/6 curves, the CMA-ES
optimum, and the cross-section from the DP. This makes a good talk slide on the "no search needed" story.

**Risks.**
- The burst result depends on the material swap.
- The DP uses an L2 proxy in release space, not the true loss.
- All-gelatin rounding is only natural because gelatin is the fastest material at the nominal eater.

### P3. Where the 70% failures come from: physics vs. one-size-fits-all (prototyped as N1d)
**Claim.** For each fresh eater, the per-eater bound says whether *any* capsule could pass for that mouth.
The share of servable eaters is a ceiling for every product (single capsule, size chart, personalised
capsule). Comparing single (30%), 3×2 chart (42%) and the ceiling splits the failures into three parts:
"physics" (unservable eaters), "information" (servable but not served by the chart) and "one size"
(the rest).

**Why it is new.** Size charts and Learn-then-Test (E22, E26, E30b) only measure what our products achieve.
None of them says what is achievable. We found no counterpart in `papers.db`.

**Hypothesis.** H-N1d, pre-registered: ceiling ≥ 60% for sequential.

**Experiment.** `novelty/n1_pop.py`, 256 eaters × 4 targets, about 35 min on 8 cores. For Thursday, add
P2-per-eater ("personalised oracle capsule"): the achieved pass share, which lies between the chart and the
ceiling.

**Figure.** A stacked bar per target: served by single / added by chart / servable but unserved / impossible.

**Risks.**
- The ceiling uses the true rates (an oracle), so it is an upper bound.
- The f2 bound is computed per aroma separately (still a valid upper bound on "both pass").

### P4. Closed-loop dip coating: weigh and re-plan (not prototyped)
**Claim.** If the capsule is weighed after each dip and the remaining coats' targets and bath concentrations
are re-solved, then bath-concentration dosing (the natural dip route) becomes as good as metered dosing.

**Why it is new.**
- It turns E32b's negative result into a process-control result.
- In-process feedback fabrication exists in computational fabrication, e.g. MultiFab (Sitthi-Amorn et al.,
  SIGGRAPH 2015) **[unverified]**, but not for release timing.
- E32's next step 3 proposed this, and it was never run, so it is not a repeat of E32.

**Hypothesis.** At s = 0.15, closed-loop bath dosing raises P(pass) at the typical eater from 8% to ≥ 70%
(sequential). It fails if < 40%.

**Experiment.** Reuse `e32_tol.py` and `e32_lib.dose_qp`. The build goes inside out. After coat k:
1. measure the coat's mass (2% noise), which gives its thickness;
2. re-solve CMA-ES-free with P2's DP, or a 1D L-BFGS over the remaining thicknesses, and the dose QP with
   the built coats' doses fixed.

Compute: about 2 CPU-hours for 4096 draws × 4 targets.

**Risk.**
- The outermost coat is dipped last, so its error cannot be corrected. In bath mode the lime dose error is
  therefore irreducible, and the gain may be small for lime.
- Metered dosing already works (82–95%), so the impact is "nice to have".

### P5. Personalisation from one calibration bite as optimal experimental design (not prototyped)
**Claim.** We choose the calibration sweet's geometry to maximise Fisher information on the rates that P3
shows decide servability. Then we personalise by P2 (one-shot design).

**Novelty.** Moderate. It overlaps E11, E19 and E26 (targeted measurement, calibration sweet), so it is not
new in spirit.

**Feasibility.** Medium: a jacfwd Fisher matrix through `e32_lib`, about 1 day of work.

**Recommendation.** Only as a P3 follow-up sentence.

### P6. Optimal size chart as maximum coverage (not prototyped)
**Claim.** Greedy or ILP maximum coverage over a library of per-eater designs gives the best N-variant
chart under oracle assignment, with a (1 − 1/e) guarantee for greedy. A curve of pass share against N then
shows how many variants serve 80% of mouths.

**Novelty.** Low to moderate. This is assortment or product-line design in operations research
[unverified as a citation]. E22 and E30 already optimise charts (Lloyd).

**Feasibility.** Good: library from P2-per-eater, then a pass matrix at 1.5 ms per design × eater.

**Risk.** Oracle assignment overstates coverage, and assignment from measurements is the hard part
(E26 AUC 0.57–0.80).

### P7. Certified-robust design with a Learn-then-Test objective (not recommended)
E26 and E32d show that certification serves ≤ 1% of eaters at ≥ 50%, and that more training eaters do not
raise the pass share. Expected outcome: negative. Low value for Thursday.

### P8. Density-based topology optimisation on the exact or 3D solver (not recommended)
The checkpoint already did density TO (old solver). E31b shows that 3D features add only dose regions and do
not beat 8 concentric coats. P1's clearance-only bound *proves* the headroom left for any 3D design. For
sequential, that headroom is about 18% of loss at the nominal eater (LB 0.0110 against 0.0135; see below).
Re-running TO adds little.

## 3. Feasibility checks (done, about 1 CPU-hour total on rosetta13; no GPU used)

### N1. Bounds at the nominal eater (`novelty/n1_check.py` → `runs/v2/novelty/n1_nominal.json`, `.log`)
**Validity (H-N1a: PASS).** On 204 designs (the 4 recipes plus 200 random designs, K 2–7, random materials
and doses, 20 random eaters):
- the solver's per-sub-step release never exceeds the relaxation's cap (max ratio 0.97, on the burst
  recipe's first sub-step; most designs ≤ 0.7);
- the bound's own clearance operator reproduces `shell_exact.curves` to 5e-4 relative (float32 vs float64).

The certified LB is always below the best known loss, as it must be. Frank–Wolfe gaps are < 0.1% of the
value.

| target | best known loss (E32a/E30, K ≤ 8) | 5-coat recipe | **LB, concentric, h 0.3** | LB, h 0.1 | LB, any mechanism | best / LB(h 0.3) |
|---|---|---|---|---|---|---|
| sequential | 0.01347 | 0.01372 | **0.01191** | 0.01104 | 0.01104 | **1.13** |
| lavender first | 0.00912 | 0.00936 | **0.00727** | 0.00722 | 0.00722 | 1.25 |
| burst then sustain | 0.02042 | 0.02159 | **0.01796** | 0.01397 | 0.01396 | **1.14** |
| alternating | 0.01446 | 0.02006 | **0.01150** | 0.01150 | 0.01150 | 1.26 |

**H-N1b: PASS.** Ratio ≤ 1.25 on 2 targets (sequential 1.13, burst 1.14). Lavender first (1.254) and
alternating (1.258) are just above. So the known optima are certified within 13–26% of the global optimum
over *all* concentric capsules.
- The rate cap matters only for sequential and burst. For lavender first and alternating, the any-mechanism
  bound is just as tight, which means *nothing* (3D, cracks, beads) can do better than 0.0072 and 0.0115.
- Reading: the remaining 13–26% is the price of the coupling the relaxation ignores (both aromas share one
  front, and concentration is piecewise constant over ≥ 0.3 mm). Mouth clearance is the main limit.

**Max f2 (certified upper bounds, nominal eater):**

| target | lime f2 bound (h 0.3 / any) | lavender f2 bound | recipe f2 |
|---|---|---|---|
| sequential | 60.5 / 69.2 | 79.1 | 57.3 / 74.7 |
| lavender first | 89.1 | 64.4 / 64.4 | 82.2 / 60.0 |
| burst | **47.1** / 57.9 | 96.1 | 45.6 / 89.5 |
| alternating | 73.5 | 69.5 | 60.8 / 66.7 |

**H-N1c: PASS.** No concentric capsule with these three materials and coats ≥ 0.3 mm can pass f2 for burst
lime at the typical eater (bound 47.1 < 50). This supersedes E17's heuristic 47.4 with a certified, general
statement.

`n1_burst_speed.py` (`n1_burst_speed.json`) gives the lime f2 bound against a gelatin speed multiplier:

| multiplier | 1.0 | 1.25 | 1.5 | 2.0 | 3.0 |
|---|---|---|---|---|---|
| lime f2 bound | 47.1 | 49.3 | 50.9 | 52.9 | 55.3 |

- So a material at least about 1.3–1.5× faster than gelatin is *necessary*.
- E32c's achieved aerated-gelatin designs (48 / 48.5 / 51 at ×1.5 / 2 / 3) all sit below these bounds, a
  consistency check.
- This is a materials *requirement* derived from the bound, which is a nice fabrication message.

### N2. Relax-and-round (`novelty/n2_round.py` → `runs/v2/novelty/n2_round.json`, `.log`)
Steps:
1. relaxed release (N1, h 0.3);
2. all-gelatin front;
3. dynamic program on a 0.05 mm depth grid, coats ≥ 0.3 mm;
4. exact dose QP;
5. then optionally 3K single-coat material swaps (3K QP solves, still no sampling).

| target | K = 4 | **K = 5 (/ E32a optimum 0.0137, 0.0092, 0.0205, 0.0202)** | K = 6 | K = 5 / optimum |
|---|---|---|---|---|
| sequential | 0.0142 | **0.0139** (f2 56 / 76) | 0.0138 | **1.01** |
| lavender first | 0.0098 | **0.0094** (81 / 60) | 0.0094 | **1.02** |
| burst (after swaps) | 0.0268 | **0.0246** (45 / 81) | 0.0225 | 1.20 (1.46 all-gelatin) |
| alternating | 0.0302 | **0.0225** (57 / 66) | 0.0149 (opt 0.0145) | 1.11 |

**H-N2: PASS on quality, FAIL on the time clause as written.** 3 of 4 targets are within 20% at K = 5, two of
them within 2%. Wall time was 17–36 s per (target, K), *including* JAX compilation and the 3K swap QPs, plus
about 30 s for the relaxed QP. The DP itself was not timed separately.

Even so, the whole pipeline takes about 1 minute against E32a's 0.5–40 minutes per cell and CMA-ES's
10 × 3,500 evaluations.

The rounded sequential capsule is *all gelatin*: 0.35 / 0.75 / 0.30 / 0.55 / 4.05 mm. This is the same
structure that E32b found tolerance-robust (no slow isomalt timers), at the same nominal loss. That is a
useful design lead which no earlier experiment produced: a recipe that is both near-optimal and tolerant.
It has **not** been checked under the E32b tolerance model or on the fresh eaters (to do).

### N1d. Population ceiling (`novelty/n1_pop.py` → `runs/v2/novelty/n1_pop_{target}.json`)
256 fresh test eaters (`RB.sample_cfgs(256, 2027)`, the E20/E30/E32 test set). This is the share of eaters for
whom a capsule with f2 >= 50 on both aromas *can exist*, using that eater's true rates. Two bounds: certified
upper bounds on f2 per aroma, at concentric h 0.3 and for any mechanism. The largest Frank-Wolfe gap is 0.05
in mean-d^2 units, against the threshold of 99, so it is negligible. Run time is about 30 min per target on
2 threads.

Wording (corrected in round 2): the relaxation can only over-estimate what is possible, so the result is an
upper bound on the servable share. It is stated as the share of eaters that **no** concentric capsule can serve.

| target | best single capsule (E30) | 3x2 chart (E30) | **at least this share cannot be served by any concentric capsule** | ... by any release mechanism | median clearance of those eaters (all: 0.227 /s) |
|---|---|---|---|---|---|
| sequential | 30% | 42% | **21%** | 7% | 0.128 |
| lavender first | 27% | 41% | **12%** | 4% | 0.113 |
| burst then sustain | 16% (5-coat recipe, E32a table) | n/a | **45%** | 24% | 0.155 |
| alternating | 18% | 30% | **0%** (bound loose here) | 0% | n/a |

**H-N1d: PASS** as pre-registered (the upper bound on the servable share for sequential is 79%, at least 60%).
- What it shows: at least 21% of sequential eaters (12% lavender first, 45% burst) are out of reach for any
  concentric capsule, so part of the 70% failure is physics. What it does not show: that the other 79% can be
  served. The gap between the chart (42%) and 79% is an upper bound on what better personalisation could add.
- The unservable eaters are the slow-clearance ones (median 0.11-0.16 /s), consistent with E30's eater map.
- Alternating's 0% is loose. The relaxation decouples the two aromas, and alternating is the target where the
  two compete for one front.

## 4. Recommendation for Thursday

Execute **P1 + P2 together** as the project's headline computational contribution: "certified bounds and
search-free inverse design for timed release". Add P3 as one slide if it holds. Total estimated work: about
6–8 hours of coding and figures, and under 2 CPU-hours.
1. Certificate table plus the burst impossibility and material-requirement plot. Done numerically; needs a
   figure.
2. A reachability map over target families. This fulfils the proposal's promised "timing map" with
   certified infeasible regions.
3. Relax-and-round per material sequence and per eater. Time the DP alone. Score the all-gelatin
   sequential capsule under E32b tolerance and on the 256 eaters.
4. Population ceiling stacked bars (P3).

Defer P4 (closed-loop dipping) unless time remains. It is cheap, but its headline effect is capped by the
uncorrectable outermost coat, and metered dosing already solves the problem.

**Caveats to state in the talk.**
- All bounds are bounds of the *model* (uniform erosion, one well-mixed mouth compartment, literature rates).
- The relaxation decouples aromas and allows unbounded aroma concentration per coat. E31c showed that
  concentration is a real print limit, so adding a concentration cap is a natural next step that only
  tightens the bound.
- The certificates are at the nominal eater, plus per eater in N1d. They hold for this loss and f2 as
  defined.
