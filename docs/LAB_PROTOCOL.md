# Pre-registered lab protocol: first real data for the timed aroma capsule

Written before any lab work. It fixes in advance what we measure, what the simulator predicts, and what
counts as the simulator being wrong. It also makes it harder to read noisy results generously after the
fact. Simulation evidence for each choice is cited by experiment number (`sim/EXPERIMENTS.md`).

**Scope:** three stages, about 2-4 lab days. Stage A is pass/fail for the whole plan. If the measured
gelatin rate is outside the literature range, we redesign before building anything.

**Safety and approvals:** use food-grade gelatin, isomalt, cocoa butter and food-grade lime and lavender
flavour oils at flavouring levels. Any step where people taste or sniff (stage C, panel option) involves
human participants. Check with course staff whether it needs review by MIT's human-subjects committee
(COUHES) before running it. Stages A and B, and the headspace option of C, involve no participants.

## Stage A: gelatin erosion rate, and a swelling check

Why first: gelatin speed is the only rate that clearly matters on three of four targets, with a
bias-corrected first-order index of 0.27-0.35 (E10). It is also the one the size chart sorts on (E13). Swelling is the
mechanism that calibration absorbs least, with design-ranking agreement τ 0.60-0.90 (E23).

1. Cast gelatin discs at the capsule formulation, 12 mm diameter x 3 mm thick. Make 9 discs.
2. Immerse each disc in artificial saliva at 37 °C with mild agitation. Remove triplicates at 10, 30 and
   60 s. Blot and weigh them, or measure thickness with calipers.
3. Fit recession speed v (mm/s) from thickness loss per side. Fit it separately for 0-10 s and for
   10-60 s.

| quantity | prediction (literature) | the model is wrong if |
|---|---|---|
| v_gel, 0-60 s | 0.08 mm/s; range 0.05-0.15 | the mean is outside 0.05-0.15 mm/s |
| early/late ratio, v(0-10 s) / v(10-60 s) | 1 (no swelling in the model) | the ratio is < 0.8 or > 1.25, which means swelling matters and a time-varying rate is needed (E23) |
| replicate spread (CV) | — | if the CV is > 15%, more replicates are needed before redesign |

If v_gel is in range, refit the design: lossrobust over the narrowed range, as in the E11 virtual lab.
If the ratio test fails, add the swelling term (`e23_modelform.py`, `a` fitted) to the design model
before stage C.

## Stage B: mouth-air clearance, the second-ranked rate (E10)

1. In a chewing simulator, or a 37 mL closed headspace with a 250 mL/s air exchange as the model assumes:
   inject one puff of lime oil vapour and sample headspace (SPME or a PID) every 0.5 s for 30 s.
2. Fit an exponential decay rate λ.

| quantity | prediction | the model is wrong if |
|---|---|---|
| λ | 0.2 /s; range 0.1-0.5 | outside 0.1-0.5 /s, or the decay is clearly not exponential (the log plot is bent): the well-mixed mouth assumption fails |

Note (E15): no design passes at λ < 0.15 /s. If the measured λ is that slow, the sequential target is
not reachable, and the target needs to be slowed rather than the capsule changed.

## Stage C: build the sequential capsule and compare release

> **Updated 2026-12-08 for the exact solver (E29/E30) and E32.** The recipe and predictions below replace the
> old-solver ones (lavender onset 9.4 s, band 5.6-11.9 s), which were biased early by front smear in `aroma_sim`.

Build the 5-coat exact recipe at 0.3 mm minimum coat (`sim/runs/v2/recipes_exact/sequential_K5.json`;
build sheet and moulds in `sim/runs/v2/printkit/sequential/BUILD.md`), listed from the outside in:

1. gelatin + all the lime, 0.34 mm;
2. isomalt + 5% of the lavender, 0.44 mm;
3. isomalt + 95% of the lavender, 0.38 mm;
4. blank isomalt, 4.34 mm;
5. gelatin core, about 1 mm across.

A 4-coat variant has the same loss (0.0137) and an indistinguishable eater pass share (E32a): 0.34 mm gelatin
+ lime, 0.86 mm gelatin delay (4% of the lavender), 0.38 mm isomalt + 96% of the lavender, on a 4.4 mm gelatin
core (`sim/runs/v2/e32/recipes_K4/`). It saves one dip. Either may be built; record which.

**Load the aroma by metered mass, not by bath concentration (E32b).** Weigh the part before and after every
coat. Add each coat's aroma dose by pipette or spray as a mass, or set the next bath's concentration from the
weighed coat mass. In simulation, dipping in a bath of fixed aroma concentration with 15% thickness variation
drops the pass probability at the typical eater from 100% to 8%, because a thick coat also carries too much
aroma. Metered doses keep it at 94%. Record every coat's mass and aroma mass.

Coat thicknesses should be checked on a sacrificial capsule cut in half. Discard capsules with any coat
more than 20% off. Use 3 capsules for headspace and 3 for each panel taster.

Simulated predictions (exact solver, `sim/runs/v2/e30/lab_predictions_exact.json`):
- **At nominal rates:**
  - lime onset (10% of its peak) at 1.0 s, peak at 4 s;
  - lavender onset at 12.7 s, peak at 20 s;
  - the target lavender onset is 11.4 s.
- **Over plausible eaters (10th-90th percentile, 256 fresh draws):**
  - lavender onset 8.2-26.8 s (median 13.3 s);
  - lavender peak 12-41 s.
- **Lavender onset vs gelatin speed:** 14.0 s at 0.75x and 12.2 s at 1.25x. This recipe's lavender is
  timed by isomalt, so gelatin speed matters little; the isomalt chew factor and speed dominate its
  variance (E30b Sobol). A measured onset therefore mainly informs the isomalt rates; measure isomalt
  dissolution in stage A as well (same disc method, 0.3-0.5 mm isomalt films).

Measurement, one of:
- **Headspace:** a chewing simulator, sampled every 1 s for 60 s, with a GC or PID reading per aroma.
- **Sniff panel (needs the approval check above):** 3 or more tasters press a key at each new smell and
  rate intensity every 5 s.

| criterion, fixed now | pass if |
|---|---|
| order | lime is detected before lavender in at least 5 of 6 runs |
| lavender onset | within ±2 s of the prediction made with stage A/B rates; or, without them, inside the 8.2-26.8 s eater band |
| shape (headspace only) | f2-style similarity of cumulative release (as in E20, with both the all-points and the FDA-rule version) ≥ 50 for each aroma, measured against the simulation with the fitted rates |

If the order fails, the timing mechanism itself is in doubt, since erosion of an isomalt timer should
dominate. If the order holds but onset is off, refit the isomalt rates (and v_gel) from the onset and check whether it agrees with stage A. Disagreement points to a missing mechanism, for example
swelling or coat cracking. In that case, fit a model-discrepancy term (Kennedy & O'Hagan 2001) rather
than forcing the rates.

## What we report either way

Every run goes in the log, including failed builds, with all raw readings. A failed criterion is
reported as a failure, with the follow-up it implies. It is not replaced by a looser criterion.
