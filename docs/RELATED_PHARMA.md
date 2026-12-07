# Computational design of release in pharma, and what we take from it

Answer to the proposal feedback: "further search into related work in adjacent domains ... ideas for
computational design from the pharmaceutical domain ... consider how this could be integrated."
Citations were checked against OpenAlex / Crossref / arXiv unless marked [unverified].

## The closest methods

| Work | What it does | How it differs from us | What we integrated |
|---|---|---|---|
| **PILL-CoDe** (Padhy, Chandrasekhar, Mirzendehdel, *Comput.-Aided Des.* 199, 2026, doi:10.1016/j.cad.2026.104136; arXiv 2512.09154) | Inverse design of a 2D polypill: supershape outline (7 params) + neural-field excipient map; phase-field dissolution + Fickian diffusion in JAX FEM; Adam on the MSE of the mass-loss **rate**; grayness and minimum-volume constraints by log barriers with a schedule. Notes many designs reach the same curve and that minimum feature size / print constraints are missing. | One drug, hours in the gut, no chewing, no air transport, no fabrication constraint. | Its admitted gap (no manufacturing constraint) is exactly our E2/E4/E7 contribution. We keep our cumulative + pointwise loss (the checkpoint's) and report the multiplicity of optima (seeds) as they do. |
| **Shape from Release** (Panetta, Mohammadian, Luci, Babaei, *ACM TOG* 41(6), SIGGRAPH Asia 2022, doi:10.1145/3550454.3555518) | Dissolution time of every point from a variable-speed **eikonal** equation (fast marching); release = integral over the domain; density topology optimisation with an adjoint of fast marching; fabrication by extrusion replication or layer-wise overhang constraints; validated on printed PVA. | Single payload, no in-mouth triggers. | Our independent check solver `indep/eikonal.py` is this formulation (arrival time, 16-neighbour label correction, plus the time-switched speed for the bite). Their "fabrication constraints act as regularisers" matches E2. |
| **Kan et al.** "Computational design of personalized drugs via robust optimization under uncertainty" (*Comput. Chem. Eng.* 2026, doi:10.1016/j.compchemeng.2026.109933; arXiv 2507.16470) | Topology optimisation of drug composition under Noyes-Whitney dissolution, robust to random material parameters with a stochastic reduced-order method (few weighted samples). | Hours scale, one drug. | E5: robust design over sampled dissolution speeds, bite factors, fat retention, clearance and bite time; mean over a few training samples, judged on held-out samples. Our aroma placement stays an exact convex QP under the sample average. |
| **Sun & Soh** "Printing tablets with fully customizable release profiles" (*Adv. Mater.* 2015, doi:10.1002/adma.201504122; mechanism partly [unverified]) | Insoluble shell forces one-directional erosion, so release rate = drug cross-section at the front; inverse by direct mapping. | Linear erosion path. | The same "release rate = what the front crosses" logic is why concentric shells are an efficient design space (E3), and why exact aroma placement is a linear problem (bilevel). |
| **Rupturable / pulsatile coatings** (Bussemer & Bodmeier, *Int. J. Pharm.* 2003, doi:10.1016/j.ijpharm.2003.07.008; Bussemer, Dashevsky, Bodmeier, *J. Control. Release* 2003, doi:10.1016/j.jconrel.2003.08.012) and 3D-printed multi-compartment capsules (Maroni 2017, doi:10.1016/j.jconrel.2017.10.008; Melocchi 2018, doi:10.1208/s12249-018-1029-9) | Lag time set by coat / wall thickness and material. | Hours; one pulse per compartment. | Our design rule lag = Σ thickness / speed (with the bite switch) is what the LLM designer reasoned with (E3) and what the shell optimiser exploits; "compartment wall thickness" is our coat thickness. |
| **Erosion models** (Siepmann & Göpferich 2001, doi:10.1016/S0169-409X(01)00116-8; von Burkersroda, Schedl & Göpferich 2002 erosion number, doi:10.1016/S0142-9612(02)00170-9; Barat et al. 2006 cellular automata, doi:10.1016/j.simpat.2006.01.004) | Surface vs bulk erosion; stochastic voxel (CA) erosion as a model check. | — | `indep/hifi_ca.py`: CA erosion + aroma diffusion in gelatin, used to show designs are not artefacts (E8). Gel diffusion is negligible at 0-60 s: switching it off changes the CA's losses by at most 0.004 (E14). The CA itself is 0.01-0.04 worse than the main solver because its erosion front runs 10-15% fast against the analytic sphere solution (E14). |
| **Similarity factor f2** (FDA dissolution guidance 1997 [unverified, no DOI]; Stevens et al. 2015, doi:10.1208/s12248-015-9723-y) | f2 = 50 log10(100 / sqrt(1 + mean squared % difference)); f2 >= 50 = similar. | — | Reported for every design and aroma; pass rate over sampled eaters in E5 ("QbD design space"). |
| **QbD / ICH Q8 design space** (review: Yang et al. 2025, doi:10.3390/pharmaceutics17050623) | The region of inputs over which quality holds. | — | E5 reports the fraction of sampled eaters for which both aromas pass f2. |
| **ML / BO for formulation** (Muñiz et al. 2021, doi:10.1016/j.jconrel.2021.07.046; Sano et al. 2019 BO, doi:10.1007/s12247-019-09382-8) and LLM warm starts (LLAMBO, Liu et al. ICLR 2024, arXiv 2402.03921) | Surrogates and BO on <20 formulation parameters; LLM priors help when data are scarce. | — | E3: BoTorch BO and an MLP-ensemble surrogate on the shell space at matched budget; LLM zero-shot designs and LLM-warm-started CMA-ES / BO. |
| **Manufacturing-constrained topology optimisation** (Wang, Lazarov & Sigmund 2011 robust projection, doi:10.1007/s00158-010-0602-y; Langelaar 2016 AM filter, doi:10.1007/s00158-016-1522-2; Vatanabe et al. 2016 projection constraints, doi:10.1016/j.advengsoft.2016.07.002) | Minimum length scale, extrusion / casting / overhang constraints by projection. | — | Our constraints are built into the representation instead (bead grid = nozzle x layer; concentric shells = coating process); E4 measures the cost of each. |

## In-vitro validation route (the food analogue of a USP dissolution test)
Chewing simulator or retronasal aroma simulator with PTR-MS / GC-MS (Hayashi et al. 2022,
doi:10.3390/molecules27103259; Sakaida et al. 2005 RAS, doi:10.3136/nskkk.52.19), then in-nose PTR-MS on
eaters as in digimouth (Peltier et al. 2026, doi:10.64898/2026.10.01.755679). The f2 metric and the
robustness band from E5 are the acceptance criteria we would carry to that test.

## What is new relative to all of the above
1. Two payloads in one body, scheduled within seconds, with a mid-process trigger (the bite) that
   changes each material's speed differently.
2. Exact convex placement of graded payload for a fixed material field (envelope-gradient or
   gradient-free outer loop); none of the pharma works separates the problem this way.
3. A measured price of fabricability across processes (panning, dipping, printing, moulding) and the
   temporal-resolution rule Δt ≈ layer / speed that explains it.
4. Compilation to manufacturing instructions (coating recipe, multi-tool ring G-code) and an
   aroma-score DSL whose validator rejects scores the process cannot play.
