# E27 and E28: the bite as a control input; a shared core with personalized outer coats

Status (2026-12-07, 22:00): **E27a done. E27b and E28 are running** (queues described at the end). This note
has the final E27a results. The E27b/E28 sections give the design, the pre-registered criteria and the commands;
their results are filled in by re-running the analysis scripts when the queues finish.

Targets: **sequential, lavender_first, alternating** (the three targets of E13/E13b/E20; burst_then_sustain has
no size chart and is left out). All evaluation is on E20's **256 fresh eaters** (`RB.sample_cfgs(256, 2027)`)
with E20's calibration noise (10% log-normal on v_gel and lam, seeds 2055/2056) and E20's `assign` rule, so every
number is paired, eater by eater, with E20.

New code (all checked on tiny cases first):
- `e27_sim.py`: the simulator with the 10 eater rates as a traced vector, so one compile scores many eaters
  and bite times. It reproduces `Problem.sim_j` exactly (max |dC| = 0 on 4 eaters; losses and f2 equal to 6
  digits), and its region-response operator matches `bilevel.response` to 6e-7. E27a's own-bite losses
  reproduce E20's stored per-eater losses exactly.
- `e27a_bite.py`, `e27a_analyse.py` (E27a); `e27b_codesign.py`, `e27b_analyse.py` (E27b);
  `e28_platform.py`, `e28_analyse.py` (E28); `e27_map.py` (pass maps), `e27_anim.py`, `e27_make_anim.py`.

---------------------------------------------------------------------------------------------------------------

## E27. The bite as a control input

**Hypothesis (set in advance, from IDEAS_cross_field.md D1).** The bite time is a free control input. Telling
each eater when to bite, from their calibration, raises the pass share of the products we already have; a
capsule designed together with the bite cue raises it more.
**Pass/fail criteria (pre-registered):**
- (a) gain of at least 2 points in pass share somewhere (otherwise (b) is not run);
- (b) success if ONE co-designed capsule + bite policy reaches the pass share of the 6-variant E13b chart
  (38 / 39 / 26%), or if a chart + bite beats the chart by >= 5 points (paired bootstrap CI excluding 0);
- failure if (a) gains < 2 points and (b) does not beat E13b.

**End to end, for one eater.**
1. In: the eater's measured gelatin speed v_gel and clearance lam (calibration candy + breath puff, 10% error).
2. Variant: the size-chart rule (`assign`) picks the variant from the measured rates (single products: no choice).
3. Bite cue: the plug-in policy simulates the NOMINAL model (all 8 other rates at their literature values,
   v_gel and lam at the measured values) for that variant at each bite time of the grid
   {1.5, 3, 5, 7.5, 10, 15, 20, 25} s and picks the lowest loss.
4. Execution: the eater bites at cue x exp(0.15 N(0,1)) (one draw per eater, seed 2057, shared by all products).
5. Simulator at the eater's TRUE 9 rates with that bite time -> mouth-air curves of lime and lavender.
6. Out: the checkpoint loss against the target curves, and f2 (all points; FDA rule) for both aromas;
   "pass" = both aromas f2 >= 50.

**Design choices and why.**
- *Bite grid* 1.5-25 s: from the earliest realistic bite (the lower end of `robust.RANGES`) to well inside the
  60 s window; the ideas probe showed fast eaters gain up to 25 s. A grid (not a continuous optimum) keeps the
  cue speakable ("bite at the second beep") and the policy exact.
- *Execution error 15%* (log-normal): an eater told "bite at 10 s" bites between about 7.5 and 13 s (95%).
  It is a guess for a timed cue (no source); the oracle row shows what a perfect bite would add.
- *Plug-in policy with nominal rates*: it uses only what the shop measures; the unmeasured rates stay
  nominal. This is deliberately simple (no posterior averaging), so it is a lower bound on what a policy can do.
- *Products*: the nominal 5-coat recipe (one capsule, 1 seed), E13's one robust capsule (B1) and 3-variant
  chart (B3), and E13b's 3x2 chart (3 seeds each): the single designs and the best chart of E20.
- *Controls*: the eater's own bite (the E20 baseline), the best FIXED bite for everybody (chosen on these same
  eaters by pass share, so it is optimistic), and the oracle (best grid bite at the true rates, a ceiling).
- *Paired bootstrap* over eaters (1000 resamples; seeds averaged as in E20): every product sees the same eaters,
  calibration noise and execution errors, so differences are paired and far tighter than unpaired CIs.

### E27a. Rescore of frozen products (`e27a_bite.py`, `e27a_analyse.py`, `runs/v2/e27/a_summary.json`)
Median loss / pass share (all points) / pass share (FDA rule), means over seeds:

| product | bite | sequential | lavender first | alternating |
|---|---|---|---|---|
| 5-coat recipe | own (E20) | 0.072 / 18% / 3% | 0.092 / 20% / 4% | 0.105 / 18% / 5% |
| | **policy** | 0.047 / **34%** / 9% | 0.052 / **34%** / 2% | 0.068 / **27%** / 11% |
| | fixed 15 s for all (in-sample) | 0.054 / 27% / 7% | 0.067 / 29% / 3% | 0.078 / 20% / 8% |
| | oracle (ceiling) | 0.044 / 38% / 11% | 0.042 / 44% / 6% | 0.059 / 41% / 19% |
| E13 one robust capsule | own | 0.056 / 26% / 2% | 0.061 / 24% / 5% | 0.080 / 4% / 0% |
| | **policy** | 0.051 / **34%** / 7% | 0.055 / **32%** / 8% | 0.073 / **13%** / 2% |
| | fixed (7.5-10 s) | 0.051 / 32% / 6% | 0.058 / 29% / 7% | 0.073 / 17% / 1% |
| | oracle | 0.038 / 45% / 15% | 0.036 / 46% / 14% | 0.059 / 26% / 6% |
| E13 3 variants | own | 0.047 / 34% / 10% | 0.048 / 33% / 9% | 0.071 / 17% / 2% |
| | **policy** | 0.041 / **41%** / 13% | 0.046 / **36%** / 11% | 0.066 / **23%** / 4% |
| | fixed | 0.043 / 37% / 10% | 0.047 / 37% / 11% | 0.072 / 23% / 6% |
| | oracle | 0.031 / 49% / 22% | 0.032 / 49% / 20% | 0.052 / 38% / 14% |
| E13b 3x2 chart | own | 0.045 / 38% / 12% | 0.043 / 39% / 12% | 0.062 / 26% / 7% |
| | **policy** | 0.039 / **42%** / 14% | 0.039 / **43%** / 13% | 0.060 / **28%** / 8% |
| | fixed | 0.041 / 40% / 11% | 0.040 / 40% / 10% | 0.060 / 30% / 11% |
| | oracle | 0.027 / 53% / 21% | 0.026 / 57% / 21% | 0.046 / 48% / 24% |

Paired bootstrap, policy minus own bite (pass share in points; * = 95% CI excludes 0):

| product | sequential | lavender first | alternating |
|---|---|---|---|
| 5-coat recipe | +16.4* [+11.7, +21.5] | +14.1* [+9.0, +18.8] | +9.8* [+5.1, +14.8] |
| E13 one robust | +7.6* [+3.8, +11.2] | +8.9* [+5.7, +12.4] | +8.7* [+6.0, +11.8] |
| E13 3 variants | +7.2* [+4.2, +9.9] | +3.6* [+1.7, +5.9] | +6.1* [+3.9, +8.6] |
| E13b 3x2 | +4.3* [+1.3, +7.0] | +3.5* [+0.7, +6.5] | +2.7 [+0.0, +5.3] |

The median and mean loss fall significantly for every product and target (mean loss -0.004 to -0.050). The
FDA-rule pass share rises by 1-6 points (significant for 7 of 12 cells; the recipe on lavender first falls by 2,
n.s.).

Policy minus the best fixed bite for everybody (is it *personalization*, or just "bite later"?):

| product | sequential | lavender first | alternating |
|---|---|---|---|
| 5-coat recipe | +7.0* | +5.5 (CI [0, +10]; p50 -0.015*) | +7.0* |
| E13 one robust | +1.7 | +3.1* | **-4.4*** |
| E13 3 variants | +4.4* | -0.8 | +0.1 (p50 -0.006*) |
| E13b 3x2 | +2.0 | +2.7 | -1.6 |

Policy + chart vs. the chart alone (criterion (b) preview with frozen designs): E13 B3 + policy vs E13b 3x2
(own bite): +3.4 / -2.6 / -2.6 points, n.s.; one robust capsule + policy vs E13b: -4.2 (n.s.) / -6.6* / -12.8*.

**Reading.**
- **Criterion (a) is met on every product and target**: the bite cue adds 3-16 points of pass share; all
  12 product x target cells are positive and 11 are significant. E27b is therefore run.
- **The cue rescues the simplest product most.** The nominal 5-coat recipe with a bite cue (34 / 34 / 27%)
  matches the 3-variant size chart with the usual bite (34 / 33 / 17%), with ONE product and no chart. Here the
  gain is personalization, not just a later bite: the policy beats the best fixed bite by 5-7 points.
- **For the robust designs much of the gain is "bite later".** One fixed bite of 7.5-10 s for everybody gets most
  of it (the robust designs were trained with bites of 1.5-6 s, so they are not tuned to their own best bite). On
  alternating, the plug-in policy is significantly worse than a fixed bite for the one robust capsule (-4.4).
- **The plug-in policy is far from the ceiling.** The oracle bite (true rates) would reach 38-57%, 10-20 points
  above the policy. The policy picks the earliest bite (1.5 s) for 50-63% of eaters on the designed products,
  because the nominal model with the other rates at their literature values disagrees with the true eaters; the
  unmeasured rates (isomalt chew factor, other speeds) matter for the bite response. A policy that averages over
  the unmeasured rates (posterior expected loss) is the obvious next step and costs no new fabrication.
- **The size chart is still the better use of a calibration for one capsule**: one robust capsule + cue stays
  below E13b on lavender first and alternating. A chart plus cue is the best product found so far (42 / 43 / 28%),
  but the gain over the chart is 3-4 points, below the 5-point bar of criterion (b).

Figures:
- `runs/v2/figs/e27_rescore.png`: pass share per product and target for own bite (gray), policy (blue), best
  fixed bite (orange) and oracle (green). Look at the gray-to-blue step: largest for the recipe; and at the
  green bars: how much a better policy could still add.
- `runs/v2/figs/e27_map_{seq,lav,alt}_{recipe,e13B1s0}.png`: E15's QbD pass map (v_gel x lam, other rates
  nominal) with the usual 3 s bite and with the personal bite; third panel: which bite is chosen; fourth panel:
  mouth-air curves of a fast and a slow gelatin eater with both bites. Look at how the pass region (white
  contour) extends to faster dissolvers (to the right) when fast eaters bite late; slow eaters (left) gain
  little, because the bite can only speed release up.
  Map pass shares (other rates nominal, so the policy equals the oracle there), 3 s bite -> personal bite:
  recipe 19 -> 30% / 20 -> 34% / 15 -> 29%; E13 one robust capsule (seed 0) 54 -> 60% / 50 -> 58% / 10 -> 39%
  (sequential / lavender first / alternating).
- `runs/v2/anim/e27_recipe_bite_seq.gif` (60 frames): the recipe for a fast gelatin eater, biting at 3 s vs at the cue:
  cross-section dissolving and mouth-air curves filling in against the target. For this eater (v_gel 0.13,
  other rates nominal) the cue is 20 s; loss 0.087 -> 0.052, min f2 38 -> 46. Look at the lavender pulse: with the
  usual bite it comes about 7 s too early; the late bite keeps the isomalt shell slow until 20 s and moves it
  onto the target.

### E27b. Co-design (`e27b_codesign.py`; running)
Lloyd-style alternation as E22, 3 rounds, warm start from E13's designs of the same seed:
- policy step: each training eater (E13's 8 draws per band, so the training set is the same as E13's) gets the
  bite the plug-in policy picks for the CURRENT design from its measured rates (10% error), times its own
  execution error;
- design step: CMA-ES over 6 coats at 0.3 mm with the exact mean-loss dosing QP on those bite times (budget 1500,
  as E13);
- keep the round with the lowest training loss (policy re-applied). One-capsule (B = 1) and 3-variant (B = 3),
  3 targets x 3 seeds. Evaluated exactly as E27a (same eaters, noise and execution errors).
Analysis: `python e27b_analyse.py` (paired against E13b own bite, E13 B1/B3 + policy from E27a).
Figure: `runs/v2/figs/e27_codesign.png`.

---------------------------------------------------------------------------------------------------------------

## E28. A shared core with personalized outer coats (`e28_platform.py`; running)

**Hypothesis (from IDEAS_cross_field.md D2).** Dip coating goes inside out, so the outer coats are the last
step and could be added at the counter after the calibration. If personalizing only the outer 1-2 coats
captures most of the size chart's gain, a shop needs ONE core production line.
**Pass/fail (pre-registered):** "late differentiation works" if personalizing the outer 1-2 coats captures
>= 70% of the E13b pass-share gain over a single design; below 40%, personalization must reach the inner
timer coats and a counter-side dip is not enough.
`captured(j) = (pass(j) - pass(single)) / (pass(E13b) - pass(single))`, with single = our j = 0 (same
optimizer) and, as a check, E13's one robust capsule.

**End to end.** Measured (v_gel, lam) -> one of 6 variants (3 gelatin-speed x 2 clearance bands, E13b's bands
and `assign` rule) -> that variant = shared core + its own j outer coats -> simulator at the true rates (own
bite) -> curves -> loss, f2 pass.

**Design choices and why.**
- K = 6 coats at t_min = 0.3 mm (E13/E13b). The capsule radius is fixed at 6 mm, so the depth of the core /
  outer-block boundary is SHARED and the j outer coats split the outer block differently per variant (each
  >= 0.3 mm) and may use different materials. j = 1 therefore personalizes only the outer coat's material and
  dose. This is what a fixed-size counter dip can do.
- Doses: one convex QP per aroma over [shared-coat doses, each variant's outer doses]; every variant carries
  the full aroma amount (sum of shared + its own outer doses = 1). Exact projection onto that set by a 1-D
  convex (ternary) search over the shared total with simplex projections inside; FISTA, 300 iterations.
  Checked: shared doses identical across variants, sums = 1.
- Objective: sum over the 6 variants of the mean loss over the SAME 8 training draws per band that E13b used for
  the same seed, so j = 6 is E13b's problem solved by one joint CMA-ES (a sanity check, not an exact repeat:
  E13b used 6 separate searches of 1500 evaluations each).
- Search: one CMA-ES over [shared coats] + 6 x [outer coats] (popsize 32, restarts), **budget 2000** evaluations
  (each = 48 simulations). The ideas report suggested 3000; 2000 was chosen to fit the queue in about a day
  (about 2.6 h per run on 2 threads under the current load). The search dimension grows with j (23 for j = 0,
  138 for j = 6), so large j are under-searched relative to E13b; the j = 6 row measures that handicap.
- Sweep j in {0, 1, 2, 3, 6}, 3 targets x 3 seeds = 45 runs.
Analysis: `python e28_analyse.py` -> `runs/v2/e28/summary.json`, `runs/v2/figs/e28_commonality.png` (pass share
and median loss vs j; dashed = E13b, dotted = E13 one robust capsule; look at how quickly the curve reaches the
dashed line).

---------------------------------------------------------------------------------------------------------------

## Jobs left running (rosetta13)
- Two slot-limited queues, `runs/v2/e28/queue2.sh runs/v2/e28/jobs.txt` (E28, 45 runs) and
  `runs/v2/e28/queue2.sh runs/v2/e27/jobs_b.txt` (E27b, 18 runs). They share the slot limit in
  `runs/v2/e28/MAXP` (number of our own e27*/e28* python processes; 6 at most). A job is skipped if its .json or
  .log exists, so a queue can be restarted safely (delete the .log of a crashed job first).
- Logs: `runs/v2/e28/*.log`, `runs/v2/e27/b_*.log`, queue logs `runs/v2/e28/queue2.log`, `runs/v2/e27/queue_b.log`.
- When done: `python e27b_analyse.py; python e28_analyse.py`, then fill the E27b / E28 results here.

---------------------------------------------------------------------------------------------------------------

## For the page (2-3 sentences each)
**E27 (bite cue), from E27a.** Telling each eater when to bite, from the same 1-minute calibration, raises the
f2 pass share of every product on all three targets (+3 to +16 points on 256 fresh eaters, 11 of 12 significant
in a paired test). The nominal 5-coat recipe with a bite cue (34 / 34 / 27%) does as well as a 3-variant size
chart, with one product; on the designed products much of the gain comes from simply biting later, and a
perfect cue would add another 10-20 points, so the simple plug-in cue is a lower bound.

**E28 (shared core).** Pending (runs in progress): pass share vs. the number of personalized outer coats.

The sections above ("E27. The bite as a control input", "E28. A shared core with personalized outer coats") are
written to be pasted into `sim/EXPERIMENTS.md`; the E27b and E28 result tables are to be added when the queues
finish.
