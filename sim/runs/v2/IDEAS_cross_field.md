# Cross-field ideas for the timed aroma capsules (ideation pass 2, 2026-12-07)

Read-only agent report. I read `sim/README.md`, `sim/EXPERIMENTS.md` (E0-E23), `docs/RELATED_PHARMA.md`,
`docs/CONCEPTS_GUIDE.md` (headings), `sim/MIGRATION_HANDOFF.md` and the E16/E17 and E18/E19 handoffs, plus the code
interfaces (`bilevel.py`, `robust.py`, `e13_sizes.py`, `e15_design_space.py`, `e20_fresh.py`, `e18_evppi.py`,
`e19_probe.py`). No jobs were launched. The only simulation was one 1-minute, single-thread probe of bite timing,
36 forward runs (script in the agent scratchpad), and it is reported in section 1.
References were checked by web search on 2026-12-07. A DOI marked [DOI unverified] was not confirmed.

## 0. What is already covered: do not propose these again

| Cross-field idea | Where it was done |
|---|---|
| Robust, distributionally robust and mean-risk objectives; chance constraints / pass share | E5, E9, E20: "robustness cannot replace information" |
| Sensitivity analysis, value of information (EVPPI/EVSI), measurement planning | E10, E11, E18 (running) |
| Bayesian optimal experimental design of the calibration sweet | E19 (running) |
| Product-line design / size charts, learned bands (Lloyd) | E13, E13b, E15b, E22 |
| Perception models (power law, adaptation) and pre-compensation | E12 (negative result) |
| LLM designers (zero-shot, OPRO-style), BO, surrogates | E3 |
| Functionally graded doses / dilution inks | E2b, E17 (dilution changes nothing) |
| Deconvolution through the clearance filter; physical bound | E17 (exact NNLS bound: burst needs lime layers of 0.22 mm or less) |
| Topology optimisation / level sets / free voxels | checkpoint, E1, E2 |
| QbD design space | E15 |
| ADSR-like temporal score language | `scores.py` (pulse / hold / ramp / decay DSL) |
| Model-form checks (diffusion, swelling, saliva) | E8, E14, E23 |

Ideas I considered and rank low:
- **Diffusion or other generative models for inverse design.** The design space is about 20-D, and the dosing
  inside it is solved exactly by the QP. E16 is already checking how far cmaes_bl is from the optimum by
  enumeration, so a generative model has little room to add value. Only worth it as amortisation (B3).
- **Wasserstein DRO.** A minor variation on E5/E9.
- **Neural fields.** E2b showed that free voxels add nothing over 0.8 mm printed beads.
- **Outer-shape optimisation** (torus or lozenge; Goyanes et al. 2015, Int. J. Pharm. 494:657,
  doi:10.1016/j.ijpharm.2015.04.069). The binding limits are clearance (E17) and inter-eater variability (E20),
  and the outer shape changes neither. Expected gain is low.

The common thread of the new ideas: **E20 shows the bottleneck is the eater, not the optimiser.** So the
ideas below change what can be controlled or guaranteed per eater, at little or no fabrication cost. They do
not try to make the search better.

---

## 1. DO NOW (each runs in 1 day or less of compute on rosetta13)

### D1. The eater as an actuator: a personalised bite cue, co-designed with the capsule  (rank 1)
- **Source fields:**
  - Model-informed precision dosing: the patient-specific *administration* is adjusted, not only the drug
    (Keizer et al. 2018, CPT:PSP 7:785, doi:10.1002/psp4.12353).
  - Control co-design: optimise the plant and the controller together, not one after the other
    (Garcia-Sanz 2019, "Control co-design: an engineering game changer", Adv. Control Appl. 1(1):e18 [DOI unverified]).
  - Oral processing: chewing rate shifts the timing of the aroma peak but not its height. See the
    gummy/jam nosespace studies, e.g. Frontiers in Nutrition 2021, doi:10.3389/fnut.2021.623507. An imposed
    chewing protocol was tested as a way to *reduce* variability, with limited benefit (Leclercq & Blancher 2012,
    cited via later reviews [primary text not seen]).
- **Transfer.** The bite time `t_bite` is a simulator input (`Config.t_bite`). Today it is treated as an
  uncertain nuisance (`robust.RANGES`, 1.5-6 s). The idea is to make it a **free, zero-fabrication-cost control
  input**: after the calibration sweet, an app (or a beep, see W2) tells each eater when to bite. This is a
  feedforward policy t_b*(measured v_gel, measured lam). The capsule is then designed *for controllability*, so
  that the bite can move release in both directions.
- **Evidence from a 1-minute probe** (frozen K5 recipes, nominal eater except gelatin speed; loss / min f2):

  | | bite 1.5 s | 3 s (nominal) | 10 s | 25 s |
  |---|---|---|---|---|
  | sequential, v_gel 0.13 (fast eater) | 0.093 / 37 | 0.087 / 38 | 0.063 / 44 | 0.052 / 46 |
  | sequential, v_gel 0.05 (slow eater) | 0.145 / 29 | 0.153 / 28 | 0.184 / 26 | 0.237 / 22 |
  | lavender first, v_gel 0.13 | 0.136 / 33 | 0.128 / 34 | 0.098 / 38 | 0.069 / 42 |
  | lavender first, v_gel 0.05 | 0.176 / 25 | 0.183 / 25 | 0.216 / 23 | 0.276 / 20 |

  - For fast eaters, a later bite cuts the loss by 40-50%.
  - For slow eaters, an earlier bite barely helps: the lever is one-sided, because the bite only accelerates
    release and the nominal bite is already early.
  - This is why **co-design** is needed: give the capsule a later nominal bite (e.g. 10 s) and an isomalt timer
    the bite controls strongly (isomalt x4-20 after the bite).
  - This also explains why E10 found t_bite unimportant: the existing designs were never made bite-sensitive.
- **Novelty.**
  - In our log: none (t_bite was always noise).
  - In the literature: I found no work that uses eating instructions as a *designed, personalised control input*
    co-optimised with a food structure. Chewing protocols have been used to *standardise* eaters, which is the
    opposite aim. Novel as far as these searches go.
- **Experiment.**
  - **(a) Zero-redesign rescore.** Use the E20 fresh eaters (`RB.sample_cfgs(256, 2027)`, with the measurement
    noise of `e20_fresh.py`) and the frozen recipe, E13 B3 and E13b 3x2 designs.
    - Policy: a plug-in rule. Simulate the nominal model at the eater's measured (v_gel, lam), other rates
      nominal, on a grid t_b in {1.5, 3, 5, 7.5, 10, 15, 20, 25} s, and pick the best t_b.
    - Then evaluate at the true parameters, with execution noise t_b x exp(0.15 N(0, 1)).
    - Cost: 256 x 8 x about 10 designs x 3 targets, about 60k forward runs. That is under 1 h on 8 CPU workers
      reusing `e20_fresh.py`'s loop.
  - **(b) Co-design.** Copy `e13_sizes.py`/`robust.robust_shells` into `e24_bitecode.py`.
    - Each training draw s gets the policy's t_b(s), so the robust dosing QP stays convex (a sum of quadratics,
      as in E5).
    - Alternate "policy given design" and "design given policy" for 3 rounds, Lloyd-style as in E22.
    - Variant: optimise the nominal bite time t_b0 together with the coats.
    - Settings: budget 1500, S = 8 draws x 8 bite options, 3 targets x 3 seeds.
    - Cost: about 4-8 h on 9 x 4 threads.
- **Falsifiable criterion.** Measured on the paired E20 eaters:
  - success if ONE co-designed capsule plus the bite policy reaches at least the pass share of the 6-SKU E13b
    chart (38 / 39 / 26%);
  - or if chart + bite beats the chart by at least 5 points (paired bootstrap, CI excludes 0).
  - **Failure** if (a) gains less than 2 points and (b) does not beat E13b.
- **Figure.** The QbD pass map of E15 (v_gel x lam) for the same capsule without and with the bite policy: the
  diagonal pass band "rotates/widens". Plus one panel of curves for a fast, a typical and a slow eater, each
  biting at their own cue.
- **Risks.**
  - Real eaters may not comply, or may not bite cleanly. Mitigated by the execution noise in the model and by a
    lab test of bite-time compliance.
  - The chew factors are the least certain parameters (`PARAMS.md`: isomalt x10 "least certain"), and the gain
    rests on them. Include c_iso in the sensitivity check.

### D2. Product platform with delayed differentiation: a shared core plus 1-2 coats added at the counter  (rank 2)
- **Source fields:**
  - Operations management: delayed product differentiation / postponement (Lee & Tang 1997, Management Science
    43(1):40, doi:10.1287/mnsc.43.1.40).
  - Engineering design: product platforms and families (Simpson, Maier & Mistree 2001, Res. Eng. Des. 13:2,
    doi:10.1007/s001630100002).
  - Point-of-care manufacturing of personalised dosage forms (pharmacy 3D printing; e.g. the 2025 RSC
    Pharmaceutics paper, doi:10.1039/D5PM00041F [DOI unverified]).
- **Transfer.**
  - E13/E13b/E22 design every size-chart variant from scratch, which needs 3-6 complete production lines.
  - Fabrication reality: dip/pan coating goes inside-out, so the *outer* coats are the last process step and can be
    added at the point of sale after the calibration sweet.
  - Design question: share the inner K - j coats (materials, thicknesses and their doses) across all B variants,
    and personalise only the outer j coats.
- **Novelty.**
  - Our log has independent variants only (E13, E22).
  - The platform/postponement literature does not treat release-timing products. Pharma point-of-care work
    personalises the dose or the whole print, not a shared-core-plus-last-coats split chosen by optimisation.
  - Moderate novelty, and a strong fabrication story.
- **Experiment.** New `e25_platform.py` on top of `e13_sizes.band_draws` and `robust.place_multi`.
  - One CMA-ES over [shared inner coats] + B x [outer j coats].
  - Doses: shared-coat doses are common, outer doses per variant. The QP stays convex: stack the B bands' draws,
    with shared variables in all bands' quadratics.
  - Sweep j in {0, 1, 2, 3, K} with K = 6, B = 3 and B = 3x2. j = K reproduces E13 and is a sanity check; j = 0 is
    one robust design.
  - Settings: budget 3000 (the search is higher-dimensional), 3 seeds, 3 targets.
  - Cost: about 45 runs, roughly the cost of E13 per run x 2, which is less than 1 day on 40 cores.
  - Evaluate on the E20 fresh eaters with the `assign()` rule.
- **Falsifiable criterion.** If personalising only the outer 1-2 coats captures at least 70% of the E13b
  pass-share gain over a single design, then "late differentiation works". If below 40%, the personalisation must
  reach the inner timer coats, and a counter-side dip is not enough.
- **Figure.** "Commonality curve": pass share and p90 against the number of personalised coats j (0 to 6), for each
  target, with cartoon cross-sections showing the shared core in grey and the counter coats in colour.
- **Risks.** The outer coats release first. v_gel stretches *all* gelatin timings, so the outer coats alone may not
  compensate: the result could be negative. That would still be informative, and D1 and D2 combine (bite = timing
  knob, outer coat = intensity knob).

### D3. Certified personalisation: conformal risk control on the size chart  (rank 3; cheapest, no new simulations)
- **Source field:** distribution-free uncertainty quantification.
  - Conformal risk control (Angelopoulos, Bates, Fisch, Lei, Schuster, ICLR 2024, arXiv:2208.02814).
  - Learn-then-Test (Angelopoulos, Bates, Candès, Jordan, Lei, arXiv:2110.01052).
- **Transfer.**
  - After the calibration sweet we know (measured v_gel, measured lam, assigned variant).
  - Train a predictor of the per-eater min f2 (or loss). Use kNN/GBM on draws *not* in the E20 test set, e.g. the
    E13 training draws or E18's 1024 draws once evaluated.
  - Use LTT/CRC to pick an abstention threshold. Then: "with probability >= 1 - delta, at least X% of the eaters we
    serve this capsule to will pass f2". The others get the "standard" variant, a bite instruction (D1), or an
    honest "this product is not for you".
- **Novelty.**
  - This turns the negative E20 result into a finite-sample guarantee, which is new for food/flavour design as far
    as I found.
  - The method itself is off-the-shelf: incremental methodologically, valuable as framing.
- **Experiment.**
  - Data are already on disk: `runs/v2/e20/{t3}_{0..7}.json` hold per-eater L, f2_all and f2_fda for every product.
    Measured values are reproducible from seeds 2055/2056 (`e20_fresh.py`).
  - Split the 256 eaters 50/50, repeated 200 times. Plot served fraction vs certified pass rate (delta = 0.1).
  - Compare scores: plug-in nominal model, kNN on (v_meas, lam_meas), and the E19 posterior SD when available.
  - Cost: minutes on 1 CPU.
- **Falsifiable criterion.** A useful operating point exists if a certified pass rate of 80% or more is achievable
  while serving at least 25% of eaters (E13b, sequential). If the certified curve never exceeds about 60%, the
  measured (v, lam) do not predict pass/fail well enough, which says E19-style probes are needed.
- **Figure.** A risk-coverage curve per target (single design, B3, 3x2, and 3x2 + bite from D1), with the
  finite-sample guarantee band.
- **Risks.** With 256 eaters the bound is loose at small served fractions. Exchangeability with real eaters is an
  assumption. The guarantee only holds for the simulated population until it is recalibrated on lab data.

### Cheap add-on (hours): a TDS-style dominance specification
- **Source field:** sensory science, Temporal Dominance of Sensations (Pineau et al. 2009, Food Qual. Pref.
  20(6):450).
- **Idea.** Score what panels actually report: *which aroma dominates* in each time window, with a timing
  tolerance. In TDS, dominance is not necessarily intensity (Galmarini et al. 2017); use the log-ratio
  log(C_lime / C_lav) with a margin as a first proxy. Both aromas pass through the same clearance filter, so
  clearance largely cancels in the ratio.
- **Experiment.** Rescore the E20 per-eater curves under a "dominance order + switch time within ±3 s" spec. This
  needs the curves, so it means re-simulating the frozen designs: about 20k runs, under 1 h.
- **Honest risk: moving the goalposts.** Frame it as a second, perception-grounded spec alongside f2, not as a
  replacement. Only report it if it is pre-registered before the rescore.

---

## 2. BIGGER BETS (1-3 weeks; possible paper contributions)

### B1. Closed-loop, multi-session personalisation (dual control / Thompson sampling)
- **Sources:**
  - Maier et al., "Reinforcement learning and Bayesian data assimilation for model-informed precision dosing in
    oncology", arXiv:2006.01061 (CPT 2021).
  - Keizer et al. 2018 (above).
  - Thompson sampling for adaptive allocation in mHealth (Sperger, Laber & Kosorok, introductory treatment
    [venue unverified]).
- **Transfer.**
  - E19 designs a one-shot calibration sweet. Here the *product is its own probe*: after each capsule, the eater
    taps when they smell the lime-to-lavender switch (a time-to-event observation, as in E19's model).
  - A particle posterior over the 10 rates is updated, and the next capsule is chosen from the catalogue by
    Thompson sampling, or by a dual-control rule that trades enjoyment now against information.
- **Cheap version.**
  - Once E18's `e18_eval_{t3}.npz` exists (loss matrix of 144 pool designs x 1024 draws), sequential policies can
    be simulated offline almost for free: observations come from `make_theta_sim`, and choices are rows of L.
  - Report regret and pass share against session number (1-5), compared with the E13b chart and an oracle.
- **Novelty.** None for food. The bandit side is standard, but the "capsule = probe" duality is a nice angle.
- **Figure.** Pass share against number of capsules eaten, converging towards the "measure everything" ceiling
  (E11: 31-44%).
- **Risks.** Repeated sessions break the "first impression" product story, and self-report noise is large. The
  ceiling is capped by the 0.3 mm resolution (E11).

### B2. A thermal clock: melting-front timing with low inter-eater variance
- **Sources:**
  - Cocoa-butter phase-change kinetics coupled with heat transfer: Le Révérend, Fryer & Bakalis 2009, Soft Matter
    (doi:10.1039/B809446B).
  - In-mouth conductive melting simulation of chocolate designs: Watzke, Lenfant & Martin, COMSOL conference paper
    [details from abstract only].
  - Metrology analogue: temperature-compensated oscillators, which combine two mechanisms with opposite
    sensitivities [analogy, no citation needed].
- **Transfer.**
  - Every timer in the model today is saliva-driven erosion, and its speed varies across eaters by 3x (v_gel
    0.05-0.15).
  - Mouth temperature is tightly regulated, so heat conduction (L^2/alpha, about 10 s for 1 mm) may be a far less
    eater-dependent clock.
  - Add an enthalpy-method heat equation plus cocoa-butter melting to the JAX axisymmetric solver. Ask: what
    fraction of the E20 failures come from the timing mechanism, and does a melt-triggered timer widen the E15 pass
    band?
- **Novelty.** High for flavour design. Designing for the *variance of the clock mechanism*, not the mean, is a
  physics-level answer to "robustness cannot replace information".
- **Figure.** Spread of the onset-time distribution across the population for an erosion timer and a thermal
  timer, and the E15 pass map with each.
- **Risks.**
  - The cocoa-butter melting range (about 30-36 °C) sits near oral temperature, so the timing could be
    *hypersensitive* to small temperature differences: make this the falsifiable question.
  - New physics: about 1-2 weeks to implement and verify against an analytic Stefan problem.

### B3. Amortised personalised inverse design for on-demand printing
- **Sources:**
  - Amos, "Tutorial on amortized optimization", Found. Trends ML (arXiv:2202.00665).
  - Personalised food printing reviews (npj Sci. Food 2024; Lin et al., "FoodFab", CHI 2020,
    doi:10.1145/3313831.3376421: MIT CSAIL personalised food printing for satiety).
- **Transfer.** Train a network (target curve, measured rates) -> coat design + doses, using cmaes_bl solutions as
  labels or the loss directly (objective-based amortisation). Fine-tune with a few CMA steps, a semi-amortised
  setup. This gives per-eater designs in milliseconds at the counter printer.
- **Honest ceiling.** E11 says full personalisation reaches only 31-44% pass, because the 0.3 mm resolution binds.
  The contribution is speed and generality (any target from `scores.py`), not pass share.
- **Cost.** About 20k cmaes_bl solves at about 3.5 s each, roughly 1 GPU-day.
- **Novelty.** Moderate: amortised optimisation is standard, its use for release design is new.

### B4. "Chord" dosing: a few small capsules combined, or staggered, per eater
- **Sources:** combinatorial product lines, analogous to dose banding and combination tablets
  [no single canonical reference verified].
- **Transfer.** Mouth air is well mixed and *linear*, so the curves of two capsules eaten together add. With B small
  SKUs, the eater gets one of B(B+1)/2 pairs, plus a stagger delay as a free personalised knob (like D1).
- **Experiment.**
  - Simulate R = 3-4 mm capsules with the existing solver (`Config.R_cap`).
  - Choose the catalogue and the pair assignment by the E22 Lloyd procedure.
- **Risks.** Two objects in the mouth interact through chewing, which the model ignores. The gain over a 6-SKU
  chart may be small.

---

## 3. WILD

- **W1. The mouth as a molecular-communication channel.**
  - Sources: Farsad, Guo & Eckford 2013, PLOS ONE 8:e82935, doi:10.1371/journal.pone.0082935; survey
    doi:10.1109/COMST.2016.2527741.
  - Treat the capsule as a transmitter, clearance plus erosion as a low-pass channel with eater noise, and the nose
    as the receiver. Compute the **capacity**, i.e. how many distinguishable "aroma melodies" one capsule can play,
    as a function of t_min and lambda (water-filling over the clearance filter).
  - This generalises E17's bound into one theory figure ("bits per capsule against process resolution").
  - Cheap (numpy). Novel framing. A risk of being seen as a gimmick unless tied to the E4 resolution law.
- **W2. Music-synchronised capsules.** A soundtrack delivers D1's bite cue and frames perception ("sonic
  seasoning"; Spence et al., interdisciplinary review 2019, and Spence 2020 in *Foods*). It turns the aroma score
  DSL into an audio-olfactory score. Good for a demo, weak scientifically.
- **W3. A self-clocking taste cue.** A non-volatile sour layer tells the eater to bite. My prediction on paper is
  that it **anti-compensates**: a gelatin cue arrives early for fast eaters, who need a *later* bite (section 1
  probe), and in our independent-rate prior no material's speed correlates negatively with v_gel. Test it in two
  lines inside D1(a), and report it as a falsified idea if confirmed.
- **W4. An adversarial or "jam-proof" capsule.** Design capsules whose aroma melody stays recognisable under the
  worst eater (minimax over the E15 band). The game-theory framing is new, but it overlaps with E5/E9 and is
  likely to repeat their negative result.

---

## 4. Ranking and audience

| rank | idea | novelty | feasibility (our sim) | Matusik-group fit | paper potential |
|---|---|---|---|---|---|
| 1 | D1 bite-cue co-design | high | high (1 day) | high: human-in-the-loop fabrication, clear figure | **yes**, combined with D2 as "personalise by instruction, not by SKU" |
| 2 | D2 platform / delayed differentiation | medium | high (1 day) | **highest**: fabrication-process-aware design | yes, as a section |
| 3 | D3 conformal certificate | medium-low (method off-the-shelf) | trivial | medium | a strong section that turns E20 into a guarantee |
| 4 | B2 thermal clock | high | medium (new physics) | high: physically grounded | yes, if the variance claim holds |
| 5 | B1 closed-loop sessions | medium | high once E18 is done | medium | section |
| 6 | B3 amortised design | low-medium | medium | high (Matusik ML-for-design taste) | weak alone |
| 7 | W1 channel capacity | high framing | high | medium | could be the "theory" figure |

- **Most impressive to a computational-fabrication audience:** D2, which ties design to the coating process order,
  together with D1, where the eater is part of the controller ("co-designing the capsule and the instructions").
  The two make one story: *personalisation without personalised manufacturing*.
- **Most likely paper contribution:** D1 + D2 + D3 as one section: "When the eater dominates: control, platform and
  certificate".
- **Strongest physics-level bet:** B2.
