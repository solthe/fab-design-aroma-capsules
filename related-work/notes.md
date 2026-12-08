# Related work: reading notes

Project: timed aroma capsules (MIT 6.4420). Folder layout and rules: `references.bib` (25 entries), `papers/<key>.pdf`
(13 downloaded and read), `DOWNLOADS_TODO.md` (12 pending, **not read**). Page numbers are PDF pages of the file in
`papers/` (for arXiv versions and the Sethian preprint they differ from the journal pages). Every number below was
read from the downloaded PDF; "read off figure" marks approximate values. Nothing here comes from abstracts except
the "not read" section at the end, which gives no numbers.

## State-of-the-art table

### Closest work (state of the art)
| Work (authors, year, venue) | What it does | How our project differs | Its number (page) |
|---|---|---|---|
| Shen et al., 2026, Advanced Science | Physics-guided deep net + multiphysics sim predicting retronasal aroma during chewing of lamb | Forward prediction for a fixed food; we design layered capsules to hit target aroma timelines, simulation-only | held-out R2 = 0.88, RMSE 0.080 (p. 19); aroma peak at 30 s (p. 6) |
| Wang et al., 2026, Curr. Res. Food Sci. | Chip corrugation slows breakdown, delays aroma Tmax and prolongs dominance (GC-IMS, TDS) | We prescribe a 60 s two-aroma timeline and optimise layered coats with a physical erosion model | Fried-aroma peak dominance 6 / 10 / 12 s, flat vs fine vs deep (p. 9) |
| Hayashi et al., 2022, Molecules | Chewing simulator + PTR-MS: fat, soy protein, saliva effects on beef-pate aroma release | They measure a homogeneous matrix; we design layered structure for timing, in simulation | Tmax in chews only (MeSH ~4–7 vs nonanal ~30 chews, Fig. 1 p. 3, read off figure) |
| Carroll et al., 1984, US Patent 4,485,118 | Gum with liquid flavor first, then water-insoluble-encapsulated second flavor released by chewing | Dispersed coated particles in gum over minutes; ours is modelled, optimised concentric erodible layers over 60 s | 2nd flavor after ~2–3 min chewing (p. 6); delay 1–5 min (p. 7) |
| Souto et al., 2022, Soft Matter | 3D-printed chocolate metamaterials; level-set topology optimisation of fracture anisotropy for bite feel | Ours targets time-resolved aroma release, not first-bite mechanics; erosion model, CMA-ES plus QP | TO optimum J2/J1 = 14.85 at ω = 0.5 (p. 8); none comparable for release |
| Padhy et al., 2026, Computer-Aided Design (arXiv 2512.09154) | Differentiable phase-field co-design of 2D pill shape and multi-excipient layout for target release-rate curves | Ours is 3D, physical units, two aromas plus mouth-air model; eikonal erosion with CMA-ES and QP, not autodiff | Multi-material normalized RMSE 0.98% vs 17.4% single-material; ~30 min per optimisation (p. 14, 16) |
| Yoo et al., 2026, Drug Deliv. Transl. Res. | 3D-printed PLA/PVA capsule; PVA wall thickness sets the lag before sequential tablet release | Ours is seconds-scale continuous release in the mouth, optimised with an erosion model; theirs is hours-scale pulses from an empirical fit | Tlag 2.51 h (1.2 mm) to 10.35 h (3.6 mm), R² = 0.943 (p. 6) |
| Madzarevic et al., 2019, Pharmaceutics | Neural-network surrogate plus desirability optimisation of DLP-printed ibuprofen tablet composition for 8 h extended release | Ours: physics-based erosion model, geometry and coat design, seconds-scale two-aroma release; no training data | Prediction vs experiment f2 = 52.15 (network 1) and 44.91 (network 2) (p. 13) |
| Meng et al., 2026, Food Hydrocolloids | Sequential in-mouth aroma release from saliva-sensitive emulsifiers (abstract) | not read: PDF pending | not read |
| Peltier et al., 2026, bioRxiv | digimouth: ODE reactor model of in vivo aroma release (abstract) | not read: PDF pending | not read |
| Harrison et al., 1998, J. Agric. Food Chem. | Mechanistic simulation of flavour release from solid food during chewing (abstract) | not read: PDF pending | not read |
| Sadovoy et al., 2013, ACS Appl. Mater. Interfaces | Layer-by-layer shells for fragrance release (abstract) | not read: PDF pending | not read |
| Miyatake et al., 2026, ACM DIS | ChewTect: computational moulding for time-varying texture (abstract) | not read: PDF pending | not read |
| Li et al., 2025, CHI EA | AromaBite: edible retronasal scent capsules (abstract) | not read: PDF pending | not read |
| Mercade-Prieto et al., 2012, AIChE J. | FEM failure of core-shell microcapsules under compression (abstract) | not read: PDF pending | not read |
| Novak et al., 2018, AAPS PharmSciTech | Inverse design of 3D-printed tablets for a target release profile (abstract) | not read: PDF pending | not read |
| Gupta et al., 2015, Nano Letters | 3D-printed capsules with laser-triggered rupture (abstract) | not read: PDF pending | not read |
| Lee et al., 2018, Adv. Mater. Technol. | Capsules-in-capsules for sequential release (abstract) | not read: PDF pending | not read |

### Related methods we use
| Method source | What it gives | How we use it / deviate | Reference fact (page) |
|---|---|---|---|
| FDA (CDER), 1997, FDA Guidance for Industry | Guidance on dissolution testing; defines f1/f2 profile-similarity factors | We apply f2 to simulated aroma release vs target (5 s grid, 60 s), not batch-vs-batch drug dissolution | f2 > 50 (50-100) = similar (p. 12); formula p. 11 |
| Hansen, 2016, arXiv:1604.00772 | Tutorial and default settings for the CMA-ES black-box optimiser | We use CMA-ES as outer loop over coat depths/materials with exact inner QP for doses | λ = 4 + ⌊3 ln n⌋ (Table 1, p. 31) |
| Angelopoulos et al., 2021, arXiv:2110.01052 | Distribution-free risk control by multiple testing over candidate parameters (Learn then Test) | We apply LTT to simulated eaters, so the guarantee holds for the model population, not real mouths | P(sup R(λ) ≤ α) ≥ 1−δ (Thm 1, p. 3) |
| Sethian, 1996, PNAS | Fast marching: one-pass heap-ordered upwind solver for eikonal arrival times | We use a Godunov eikonal voxel solver for capsule erosion with per-material speeds and a chew-factor step | O(log N) heap per update; 100³ in 9.4 s on Sparc10 (Fig. 7, p. 14, preprint) |
| Sigmund, 2001, Struct. Multidisc. Optim. | 99-line MATLAB SIMP topology optimisation with OC update and sensitivity filter | We optimise few layer parameters via bilevel CMA-ES+QP for a release-time target, not a density field | top(60,20,0.5,3.0,1.5), p = 3, move 0.2 (pp. 2–3, 7) |
| Saltelli et al., 2010, Comput. Phys. Commun. | Sobol index estimators | (not read: PDF pending) | not read |
| Moore and Flanner, 1996, Pharm. Technol. | Origin of f1/f2 | (not read: PDF pending; f2 is also defined in the FDA 1997 guidance, p. 11) | not read |

### Cautions found while reading
- **US 4,485,118** (Carroll et al., Warner-Lambert) is not a layered or coated-shell design: flavour particles with a
  single coating are dispersed in gum base; the second flavour comes after about 2-3 min of chewing (p. 6),
  preferred delay 1-5 min (p. 7). Minutes, panel-reported; no thicknesses.
- **Shen 2026** validates the perception network (held-out R2 0.88, RMSE 0.080, p. 19) but reports no numeric error
  between its simulated and measured aroma time courses.
- **Hayashi 2022** gives times in chews (no chew rate), so no seconds-based onset/peak is available.
- **PILL-CoDe**: the PDF is the arXiv v2 preprint ("submitted to Computer-Aided Design", p. 1); v1 was titled PILLTOP.
  It notes that eikonal front models suit well-stirred or reaction-limited dissolution (pp. 2-3), the regime our
  model assumes.
- **Madzarevic 2019**: the network with the higher R2 fails f2 (44.91), the other passes narrowly (52.15) (p. 13).
- **FDA 1997** f2 conditions (p. 12) include using only one measurement after 85% dissolution of both profiles; check
  whether our 5 s f2 grid follows this before quoting f2 as "the FDA metric".
- **Sethian**: the preprint states the heap gives O(log N) work per update (p. 12); "O(N log N) total" is the usual
  reading, not a quote.
- Version notes: Hansen PDF is arXiv v2 (2023) of the 2016 tutorial; LTT PDF is arXiv v5 (2022).

## Per-paper notes

### State of the art (aroma in the mouth)

#### shen2026multiscale — Shen et al. 2026, Advanced Science
- **What it does:** Uses grilled lamb skewers (8/10/12 min grilling) to link chewing, bolus evolution, nasal airflow, GC-IMS volatiles, TDS/TI sensory data and EEG during 60 s of mastication.
  Proposes a physics-guided deep net (PG-DTCFN) to predict retronasal aroma intensity, plus a multiphysics simulation (jaw dynamics + particle-spring bolus + nasal Navier-Stokes with particle tracking).
- **Setting:**
  - Inputs: fast stream at 20 Hz (airflow velocity, velocity gradient, vorticity, EEG band power, bite force); slow sparse stream (GC-IMS profile, MUC5B/MUC7 mucins, pH, bolus descriptors) (p. 33).
  - Objective: predict perceived retronasal intensity S(t) (TI score) — a regression/fitting problem, not design.
  - Time scale: 60 s of chewing; samples at 10, 30, 60 s for bolus/GC-IMS (p. 6–7, 28).
  - Representation: time series; bolus as discrete particles joined by springs (radius 0.5–1 mm); nasal cavity as 3D mesh from 130 CT scans (NasalSeg) (p. 30, 35).
  - Model: physical exposure dose D(t)=∫γ·C·|v| dτ plus MLP residual (Eq. 23–24, p. 35); LSTM + neural ODE slow path (p. 33); release flux Q_aroma = k_release · S_bolus(t) · C_VOC, i.e. proportional to exposed bolus surface area, k_release calibrated by inverting TI peak intensity (Eq. 31, p. 36).
  - Method: supervised training (PyTorch, RTX 4090), subject-level 8:2 train/held-out split, 20 participants (p. 26, 36); simulation at 200 Hz time step (p. 35).
- **Numbers usable as reference / "performance on our metric":**
  - PG-DTCFN accuracy: training R2 = 0.94, RMSE = 0.055, MAE = 0.043; held-out subjects R2 = 0.88, RMSE = 0.080, MAE = 0.067 (p. 19).
  - Stratified stability (airflow / MUC5B levels): "individual generalization ≤ 0.019, ΔRMSE ≤ 0.020, and ΔMAE ≤ 0.016" (Tables S9, S10; p. 18).
  - Perceived retronasal aroma intensity (TI) peaked at 30 s of chewing across all samples (p. 6); GC-IMS volatiles "began to be released at 10 s of chewing, reached their peak at 30 s, and significantly decayed by 60 s" (p. 10).
  - Example GC-IMS peak volumes (12-min sample, arbitrary units): ethyl formate-M 345.30 (10 s) → 654.93 (30 s) → 100.65 (60 s); 3-methylbutanal 305.31 → 686.47 → 119.16 (p. 10).
  - TDS onsets: Grilled-lamb aroma dominant "as early as 11 s" (8-min sample) (p. 3); Fatty and Grilled aromas first significant (Tfirst) "before 16 s", Dsig = 39.66 and 31.08 s (p. 3); Smoky aroma Tfirst = 3.52 s in 12-min sample (p. 5); Grilled-lamb Dsig = 38.07 s (p. 5).
  - Simulation calibration errors: bite force error "below 5%" after linear scaling (p. 35); nasal inlet flow velocity error "within 10%" (p. 20, 36). No quantitative error is given for the simulated aroma time course itself — agreement with experiment is described only qualitatively ("high consistency", p. 20).
  - Collision intensity 1.128 for 12-min sample (abstract p. 1; p. 10).
  - Simulation parameters: spring stiffness k = 5 × 10^4 N/m, fracture threshold 0.8 N, particle radius 0.5–1 mm (p. 35); resting nasal flow 180 mL/s, peak 560–1100 mL/s, 14 bpm, 1200 particles (p. 36).
  - Sample 25 g per TI evaluation (p. 28); 20 participants, 10 M / 10 F, aged 18–35 (p. 26).
  - TI parameters Tmax, Imax, AUC were extracted (p. 28) but numeric Tmax values are not in the main text (presumably in the Supplement; not checked).
- **How our project differs:** They model and predict perception for a given, un-designed food (lamb); we solve an inverse design problem (choose coat materials/depths/doses to hit a target timeline). Their release model is surface-area-proportional from a fragmenting bolus (DEM particles) plus learned residual on human data; ours is outside-in erosion of concentric coats with closed-form/eikonal fronts and a one-compartment mouth-air model with no learned component. They have real human/instrument data (GC-IMS, TI, EEG); ours is purely simulated. Their timescale (onset ~10 s, peak 30 s, 60 s window) is comparable to ours.
- **Table row:** `| Shen et al., 2026, Advanced Science | Physics-guided deep net + multiphysics sim predicting retronasal aroma during chewing of lamb | Forward prediction for a fixed food; we design layered capsules to hit target aroma timelines, simulation-only | held-out R2 = 0.88, RMSE 0.080 (p. 19); aroma peak at 30 s (p. 6) |`
- **Citation check:** Title "Multiscale Coupling From Mastication to Retronasal Aroma Perception: The PG-DTCFN Model and Multiphysics Simulation"; 13 authors, first Che Shen; Advanced Science 2026, e76523, doi 10.1002/advs.76523; accepted 26 June 2026 (p. 1). Consistent with the key. Note the subject food is grilled lamb skewers, not a model/encapsulated system.

#### hayashi2022beefpate — Hayashi et al. 2022, Molecules
- **What it does:** Measures in-vitro release of 5 aroma compounds from beef pate with a chewing simulator coupled on-line to PTR-ToF-MS.
  Varies fat (0/10/20%), soy-protein substitution, chewing force, and artificial saliva composition/flow (adult vs elderly).
- **Setting:**
  - Inputs: 5 g pate pieces spiked with MeSH, butanoic acid, furfural, DMTS, nonanal at 0.1% (1000 ppm) each (p. 7–8); chewing force/shear angle; saliva recipe and flow (Table 2, p. 5).
  - Objective: describe how composition and oral parameters shift release (Imax, Tmax); no model fitting or design.
  - Time scale: ~30 chews; Tmax is reported in number of chews, not seconds (p. 8, Fig. 1–2).
  - Representation: release curves (relative %) vs chew number.
  - Model: none quantitative; compounds classified as "top" (log Kaw < 0), "middle" (log Kaw > 0, 0 < log Kow < 2), "last" (log Kow > 3) types (p. 4).
  - Method: experiment, n = 5 replicates, ANOVA + Tukey–Kramer at α = 0.05 (p. 8).
- **Numbers usable as reference / "performance on our metric":**
  - Release-type taxonomy: top type (MeSH) "volatilized rapidly in the initial stage and gradually decayed"; last type (nonanal) "increased rapidly before and after swallowing" (p. 4). This is a qualitative analogue of a burst-then-sustain / sequential profile arising from partition coefficients rather than structure.
  - Partition coefficients (Table 1, p. 4): MeSH log Kow 0.78 / log Kaw −0.89; butanoic acid 0.79 / 4.66; furfural 0.41 / 3.81; DMTS 1.87 / 1.12; nonanal 4.79 / 1.52. (Note: a positive log Kaw of 4.66 for butanoic acid seems unusual; values quoted as printed.)
  - Tmax read from Fig. 1 bar chart (approximate, read off figure, p. 3): MeSH ~4–7 chews; butanoic acid/furfural/DMTS ~15–29 chews; nonanal ~30 chews (end of run). Fat 20% significantly lowered Tmax of butanoic acid, furfural, DMTS (p. 2, 6).
  - Saliva flow: standard 1 mL/min, elderly conditions 0.5 mL/min (Table 2, p. 5); elderly saliva increased Tmax and lowered Imax for furfural, DMTS, nonanal (p. 5).
  - Chewing simulator: 25 daN / 2° default; weak 5 daN / 2°; normal 30 daN / 3°; N2 flow 70 mL/min (p. 8). Measurement takes ~5 min including cleaning (p. 6).
  - No comparable time-in-seconds or onset numbers: Tmax in chew counts and chew rate not stated in the text, so cannot be converted to seconds.
- **How our project differs:** They measure release from a homogeneous food matrix whose timing is set by compound volatility/hydrophobicity and fat retention; we engineer timing structurally via concentric coats with different erosion speeds. Their fat-retention finding (hydrophobic compounds released later/less with more fat) qualitatively supports our cocoa-butter retention term. Experimental, in vitro, no forward model or optimisation; ours is a simulated forward model + design optimiser.
- **Table row:** `| Hayashi et al., 2022, Molecules | Chewing simulator + PTR-MS: fat, soy protein, saliva effects on beef-pate aroma release | They measure a homogeneous matrix; we design layered structure for timing, in simulation | Tmax in chews only (MeSH ~4–7 vs nonanal ~30 chews, Fig. 1 p. 3, read off figure) |`
- **Citation check:** "Retronasal Aroma of Beef Pate Analyzed by a Chewing Simulator", Hayashi K., Nakada Y., Sémon E., Salles C., Molecules 2022, 27, 3259, doi 10.3390/molecules27103259 (p. 1). Consistent. Internal inconsistency: Methods say weak mastication = 5 daN (p. 8) but Fig. 2 panel titles read "Weak mastication (25daN)" and "Normal mastication (30daN)" (p. 3).

#### us4485118gum — Carroll et al. 1984, US Patent 4,485,118 (Warner-Lambert)
- **What it does:** Chewing gum with two different flavors released in sequence: an unconfined liquid flavor (first) and a flavor encapsulated in a water-insoluble coating dispersed in the gum base (second).
  The claimed novelty is mainly the processing order: encapsulated flavor mixed into molten gum base first, liquid flavor added last (p. 1–3, 6).
- **Setting:**
  - Inputs: gum base, encapsulated flavor particles (spray-drying, coacervation, etc.), liquid flavor, sugar, softeners (p. 4–6).
  - Objective: discrete flavor transition and longer flavor duration (p. 2–3).
  - Time scale: minutes (delay of 1–5 min between flavors) (p. 7).
  - Representation/structure: NOT a layered/concentric structure. Single-layer coated flavor particles (water-insoluble coating: e.g. polyvinyl acetate, polyolefins, waxes, gums, proteins, modified starch, hydrolyzed gelatin) dispersed in gum base; the liquid flavor sits in the aqueous phase (p. 3–4, 5). Release of the second flavor is by "physical crushing of the encapsulation coating" after sugar dissolves (p. 6–7).
  - Model: none (qualitative mechanism only). Coating thickness stated only qualitatively: "thicker coatings delay flavor oil release with corresponding reduced flavor intensity, whereas thinner coatings expedite flavor oil release" (p. 4); no thickness values.
  - Method: formulation + 9-member organoleptic panel vs conventional-process comparatives (p. 6–7).
- **Numbers usable as reference / "performance on our metric":**
  - Example I (liquid cherry + encapsulated cola): cola "not perceived until the cherry flavor was at a low level following approximately 2 to 3 minutes of chewing" (p. 6).
  - Example II: "sequential delivery occurred over a period of approximately 1.5 to 2 minutes of chewing" (p. 7).
  - Preferred delay between first and second flavor "from about 1 to about 5 minutes" (p. 7).
  - Scenario: cherry ~2–4 min, cherry-cola mix 1–2 min, cola 2–4 min, then cherry again; "approximately 10 minutes of total flavor sensation" (p. 7) — a multi-phase target timeline, analogous to our "alternating" target.
  - Prior-art problem: flavor loss "within the first 4 to 5 minutes of chewing" (p. 2).
  - Composition: flavor = 5–25% (preferably 10–20%) by weight of the encapsulated particle (p. 4); encapsulated flavor 0.1–2.0% (preferred 0.4–1.0%) and liquid flavor 0.15–3.0% (preferred 0.6–1.5%) of gum; liquid ≤ 1.5× encapsulated by weight to avoid masking (p. 3, 5); gum base 5–45% (p. 4).
  - Example I formula: gum base 17.49, encapsulated cola 0.9, sugar 54.20, liquid cherry 0.72, cottonseed oil 0.23, glycerin sol. 0.62, corn syrup 25.84 wt% (p. 6).
  - Changing liquid/encapsulated ratio (Example III) "did not impact the release rate" of either flavor (p. 7).
  - No measured release curves, onset in seconds, or instrument data; timings are panel-reported approximate minutes.
- **How our project differs:** Theirs is a dispersed-particle system in a non-dissolving gum base with timing set by sugar dissolution then mechanical rupture of coated particles, over minutes; ours is a dissolving concentric multi-layer sphere eroded outside-in over 60 s. They give no forward model or design method (trial formulation + panel); we have a quantitative erosion/mouth-air model and an optimiser targeting arbitrary timelines. Same two-aroma sequential goal; our timescale is ~10× shorter.
- **Table row:** `| Carroll et al., 1984, US Patent 4,485,118 | Gum with liquid flavor first, then water-insoluble-encapsulated second flavor released by chewing | Dispersed coated particles in gum over minutes; ours is modelled, optimised concentric erodible layers over 60 s | 2nd flavor after ~2–3 min chewing (p. 6); delay 1–5 min (p. 7) |`
- **Citation check:** US 4,485,118, "Gum composition with plural time releasing flavors and method of preparation", Carroll T.J., Feinerman D., Huzinec R.J., Piccolo D.J.; assignee Warner-Lambert Company; filed Apr. 21, 1983; issued Nov. 27, 1984 (p. 1). Consistent with the key. Not a layered-coating patent: if cited as "layered coatings" that would be inaccurate. Possible print/OCR error: Example II lists gum base 7.49 wt% (p. 7), but the components then sum to 90%; with 17.49 (as in Examples I and III) they sum to 100%.

### State of the art (designed or timed release)


Page numbers are PDF page numbers from the "=== PAGE n ===" markers. Where a journal page differs, it is also given (e.g. "p. 9 / journal 3812").

#### wang2026potatochips — Wang et al. 2026, Current Research in Food Science
- **What it does:** Compares flat, fine-corrugated and deep-corrugated potato chips. It uses in-mouth and retronasal GC-IMS at 5/10/15 s, an E-nose, TDS sensory panels and puncture tests.
  It argues that corrugations act as "physical micro-reservoirs": they slow breakdown, delay Tmax and prolong aroma release.
- **Setting:**
  - Inputs: chip morphology. Thickness is confounded with shape: 1.50 mm flat, 2.48 mm fine-corrugated, 3.50 mm deep-corrugated (p. 3).
  - Objective: explain how structure drives release and perception. No design optimisation.
  - Time scale: 0-15 s of chewing; swallowing happens within 15 s (p. 4).
  - Representation: three discrete chip types (wavelength/amplitude/thickness).
  - Model: none mechanistic. Kinetics are only AUC/Cmax/Tmax (trapezoid rule) from 3 time points. There is a quadratic fit of hardness vs AUC on n = 3 points (p. 7, p. 11).
  - Method: experiments only. 10 trained panelists, chewing at 1.5 Hz with a metronome; human breath was collected into Teflon bags (p. 5).
- **Numbers usable as reference / "performance on our metric":**
  - Geometry (p. 3): fine corrugation has wavelength 3.0 ± 0.04 mm and amplitude 2.48 ± 0.01 mm; deep corrugation has wavelength 6.0 ± 0.05 mm and amplitude 4.0 ± 0.01 mm. The fine amplitude equals the fine thickness (2.48 mm), which may be a typo in the paper.
  - Oral parameters (p. 2; p. 11): saliva 1.5 mL/min; chewing 1.5 Hz (natural range "1.3-1.7 Hz" for crispy foods); 37 °C. Sample 2.0 ± 0.1 g (p. 4).
  - TDS (p. 9): time to peak dominance of "Fried Aroma" is 6 s (flat), 10 s (fine-corrugated) and 12 s (deep-corrugated). Dominance at 15 s is 23.3% (deep) vs 16.7% (flat). This is the closest analogue to our onset and peak times.
  - Tmax values (Table 9, p. 11) are only 5, 10 or 15 s, for example:
    - methyl propionate: Tmax 15 s (deep) vs 10 s (flat);
    - (E)-2-pentenal: Tmax 10 s (fine) vs 5 s (flat, deep);
    - hexanal AUC: 19.29 ± 0.85 (fine) vs 5.97 ± 0.35 (flat).
    - The authors say these Tmax values "should be interpreted as trends rather than precise kinetic parameters due to the limited temporal resolution" (p. 11; also p. 12).
  - Hexanal in deep-corrugated chips stays flat over time: "0.65-0.63-0.65, p > 0.05" (p. 9).
  - Texture (Table 8, p. 10): hardness 1.83 ± 0.39 / 2.27 ± 0.50 / 3.90 ± 1.60 N; fracture 1.82 / 2.24 / 3.67 N (flat/fine/deep).
  - Fragment size at 15 s: "2.54 to 3.10 mm" (p. 11). Quadratic hardness-AUC fit: R² > 0.99 on n = 3 points, so the authors flag it as preliminary (p. 11).
  - "retronasal olfaction accounts for 80-95% of flavor perception", citing Pu 2022 (p. 9-10).
  - None of these numbers is comparable to f2 or a curve loss: there are only 3 sampling times and no target profile.
- **How our project differs:** They do analysis, not design. Their release comes from fracture of a brittle, porous chip, measured at 3 time points over 15 s; there is no forward model and no optimiser. We design concentric dissolvable coats with an erosion-front model over 60 s and optimise them toward a target two-aroma timeline. Their timeline is emergent; ours is prescribed. They do have real human breath data; we do not.
- **Table row:** `| Wang et al., 2026, Curr. Res. Food Sci. | Chip corrugation slows breakdown, delays aroma Tmax and prolongs dominance (GC-IMS, TDS) | We prescribe a 60 s two-aroma timeline and optimise layered coats with a physical erosion model | Fried-aroma peak dominance 6 / 10 / 12 s, flat vs fine vs deep (p. 9) |`
- **Citation flags:**
  - Metadata matches: Curr. Res. Food Sci. 12 (2026) 101432, doi 10.1016/j.crfs.2026.101432, online 2 May 2026 (p. 1).
  - Wording inconsistencies inside the paper:
    - It says "strictly controlled simulated oral conditions" (p. 2), but the methods use human chewers (p. 5).
    - It says "Texture Profile Analysis" (p. 10), but the method is a puncture test (p. 7).
    - It says "A total of 36 VOCs were identified" (p. 9), while Table 2 lists 41 rows including unknowns and monomer/dimer duplicates.

#### souto2022edible — Souto et al. 2022, Soft Matter
- **What it does:** Builds 3D-printed (extruded) dark-chocolate mechanical metamaterials and tests them in compression and with a 10-person bite panel. S-shaped structures give anisotropic ease of bite, and spirals give a tunable number of cracks.
  It also uses level-set topology optimisation (XFEM-type enrichment + MMA) to maximise fracture anisotropy.
- **Setting:**
  - Inputs: 2D cell geometry (S-pattern, spiral winding number n = 1-3, or TO layout); volume fraction fixed at 49.9-50.1% (p. 4, p. 7).
  - Objective: J = ωJ1 − (1−ω)J2, with energy release rates from topological derivatives (p. 7).
  - Time scale: a single bite/compression at 5 mm/s (p. 7). There is no time-resolved release.
  - Representation: level-set function with an enriched FE mesh, quarter domain by symmetry (p. 7-8).
  - Model: linear elastic FE with crack-nucleation energy release rate (plane strain).
  - Method: gradient-based (MMA), solved for each ω.
- **Numbers usable as reference / "performance on our metric":**
  - Sample sizes: spirals and S-structure 15 × 15 × 10 mm³; reference 15 × 15 × 4 mm³ (p. 5). Nozzle 1.2 mm (Table 1, p. 6). Spirals with n > 3 were not printable at bite size (p. 5).
  - S-structure: stiffness and strength are 40× and 25× lower in the vertical direction (p. 3). Table 2 (p. 6) gives strength 3.41 kgf (x) vs 0.148 kgf (y); volume fraction 0.64.
  - Topology optimisation: maximum anisotropy at ω = 0.5, with J2/J1 = 14.85 (p. 8). Measured strength at ω = 0.5 is 4.76 kgf (x) vs 27.7 kgf (y) (Table 2, p. 6).
  - Sensory results (Table 3, p. 6; Fisher tests p. 3-4):
    - ease-of-bite anisotropy significant at p = 3%;
    - crack count for the S-structure not significant (p = 9%);
    - spirals n = 2, 3 vs n = 1: p = 0%.
  - Cocoa butter form V crystals melt at 34 °C; print temperatures were 32 °C syringe and 12 °C platform (p. 6, Table 1).
  - No comparable number for our metrics: there is no release or time-course quantity.
- **How our project differs:** They control mechanical mouthfeel at the first bite, not aroma release over time. Their forward model is static elastic fracture, and their method is gradient-based level-set topology optimisation of a 2D cell. We design a time-resolved erosion and release schedule with a front-propagation model and use CMA-ES plus a QP over discrete coats. This is the closest edible + computational-design precedent, and like us it uses a level set.
- **Table row:** `| Souto et al., 2022, Soft Matter | 3D-printed chocolate metamaterials; level-set topology optimisation of fracture anisotropy for bite feel | Ours targets time-resolved aroma release, not first-bite mechanics; erosion model, CMA-ES plus QP | TO optimum J2/J1 = 14.85 at ω = 0.5 (p. 8); none comparable for release |`
- **Citation flags:**
  - Title is "Edible mechanical metamaterials with designed fracture for mouthfeel control", Soft Matter 2022, 18, 2910-2919, doi 10.1039/d1sm01761f (p. 1-2).
  - Only one of three design families is topology-optimised. The S-structure and spirals are hand or CAD designs (p. 5).
  - The text says the ω = 0.5 anisotropy is "twice as large as that of the structure in Fig. 1" (p. 5). That does not obviously match Table 2: about 5.8× (my calculation from 27.7 / 4.76) vs 25× quoted for the S-structure (p. 3). The likely cause is a different anisotropy definition; do not quote this claim without checking.

#### padhy2026pillcode — Padhy et al. 2026 (arXiv 2512.09154v2), Computer-Aided Design
- **What it does:** PILL-CoDe co-designs 2D tablet geometry (a 7-parameter Gielis supershape) and the layout of several excipients (a coordinate-based neural network with softmax output). The goal is to match a prescribed instantaneous release-rate curve.
  The dissolution model is a modified Allen-Cahn phase field coupled to Fickian diffusion. Gradients come from end-to-end JAX autodiff with the implicit function theorem and checkpointing.
- **Setting:**
  - Inputs: supershape ζ ∈ R⁷ plus network weights; S excipients with rate constants k (Table 2, p. 13).
  - Objective: MSE between simulated and target mass-release rate (Eq. 18, p. 10), plus log-barrier terms for grayness and minimum volume fraction (≥ 5% each) (p. 10-13).
  - Time scale: non-dimensional, T* ∈ [0, 1], 100 time steps (p. 16).
  - Representation: supershape → tanh-projected phase field; per-point material fractions from the network (2 × 40 ReLU, Fourier features) (p. 6-8, 13).
  - Model: FE with bilinear quads on a 75 × 75 mesh, backward Euler, Newton-Raphson, sink boundary conditions (p. 9, 12).
  - Method: Adam (learning rate 8e-3), at most 100 iterations (p. 13).
- **Numbers usable as reference / "performance on our metric":**
  - Non-monotonic target (p. 14):
    - single-material design: normalized MSE 3.01 × 10⁻² (normalized RMSE 17.4%);
    - multi-material design: normalized MSE 9.52 × 10⁻⁵ (normalized RMSE 0.98%).
  - Burst-dominated target: normalized MSE 6.44 × 10⁻⁶ (normalized RMSE 0.25%) (p. 14).
  - Peak release near T* ≈ 0.4. The optimiser places the slowest excipient at the periphery and the fastest in the core (p. 14). This is the same "slow shell, then burst" logic as our sequential capsule.
  - Run time: "converges in approximately 30 minutes, averaging 10 Newton-Raphson iterations per time step (over 100 total time steps)" on a MacBook (p. 12, 16).
  - Layer sizes: no physical sizes; the whole model is non-dimensional (domain 1 × 1, p. 12).
  - No f2 is reported. Error is reported only as MSE or RMSE on the release rate.
  - Stated limits (p. 14-15):
    - no targets with terminal release > 0;
    - "very sharp discontinuities or narrow pulses are also difficult to reproduce exactly because the diffuse-interface formulation and implicit time stepping smooth the release dynamics".
    - This resembles the front smear in our old grid level-set solver.
- **How our project differs:**
  - Theirs is 2D, non-dimensional, has one active ingredient (p. 18) and no experiments. Ours is 3D, in physical units, with two aromas, a mouth-air compartment, chew/bite events and literature erosion speeds.
  - They state that eikonal front models (Panetta 2022, Altunay 2025, i.e. the family our solver belongs to) "do not explicitly resolve" diffusion or saturation, but are "effective when dissolution is well stirred or reaction limited" (p. 2-3). We should cite this as the assumption we make: saliva as a sink, erosion-limited release.
  - Method: they use autodiff with Adam on a neural field; we use derivative-free CMA-ES over discrete coats plus an exact QP for doses.
- **Table row:** `| Padhy et al., 2026, Computer-Aided Design (arXiv 2512.09154) | Differentiable phase-field co-design of 2D pill shape and multi-excipient layout for target release-rate curves | Ours is 3D, physical units, two aromas plus mouth-air model; eikonal erosion with CMA-ES and QP, not autodiff | Multi-material normalized RMSE 0.98% vs 17.4% single-material; ~30 min per optimisation (p. 14, 16) |`
- **Citation flags:**
  - The PDF is arXiv:2512.09154v2 [cs.CE], dated 4 May 2026, marked "Preprint submitted to Computer-Aided Design, SI: AI + Design" (p. 1). Acceptance, volume and pages for the 2026 CAD paper cannot be confirmed from this PDF; check before citing as published.
  - Authors: Rahul Kumar Padhy, Aaditya Chandrasekhar, Amir M. Mirzendehdel. The text extraction shows "Padhya" because of a superscript.
  - Despite "polypill" in the title, the dissolution analysis models a single active ingredient (p. 18).

#### yoo2026multicompartment — Yoo et al. 2026, Drug Delivery and Translational Research
- **What it does:** A dual-material FDM-printed capsule (PLA frame plus water-soluble PVA walls) holds ordinary immediate-release tablets. An open-window compartment releases at once; PVA-walled compartments release after a lag set by wall thickness.
  It is tested in vitro (ketoprofen, then esomeprazole and naproxen) and in beagle dogs with X-ray and pharmacokinetics.
- **Setting:**
  - Inputs: PVA wall thickness, 1.2-3.6 mm (p. 6).
  - Objective: sequential pulsed release (PPI first, NSAID later).
  - Time scale: hours. Lags of 2.5-11 h in vitro.
  - Representation: discrete compartments.
  - Model: empirical linear regression of Tlag on thickness (p. 6). There is no physics model.
  - Method: experimental trial; thickness chosen from the regression (3.6 mm for naproxen, p. 7).
- **Numbers usable as reference / "performance on our metric":**
  - Lag vs thickness: 2.51 ± 0.59 h at 1.2 mm to 10.35 ± 0.58 h at 3.6 mm. Linear fit R² = 0.943, p < 0.001, n = 34 (p. 6).
    - My calculation from these endpoints, not stated in the paper: about 3.3 h per mm, i.e. PVA erodes at roughly 0.3 mm/h (≈ 8 × 10⁻⁵ mm/s). That is about 60× slower than our isomalt speed (0.005 mm/s).
  - Three-compartment ketoprofen device with walls of 1.5 / 3.0 mm: pulses at 3.50 ± 0.63 h and 8.00 ± 0.93 h (p. 6). In vivo X-ray shows the compartments separating at about 4 h and 8-12 h (p. 7).
  - Esomeprazole + naproxen device, in vitro (Table 2, p. 8):
    - esomeprazole: Tlag 0.00 h, T80 0.15 ± 0.06 h;
    - naproxen: Tlag 11.33 ± 1.37 h, T80 13.00 ± 1.86 h.
  - Bare tablets without the device: T80 1.77 min (esomeprazole) and 11.01 min (naproxen) (p. 9).
  - In vivo in dogs (Table 3, p. 9):
    - esomeprazole: Tmax 0.67 ± 0.67 h;
    - naproxen: Tlag 4.75 ± 1.17 h, Tmax 9.83 ± 2.40 h.
    - The in vivo lag is less than half the in vitro lag (p. 11). This is a cautionary in vitro vs in vivo gap, comparable to our missing chew/saliva validation.
  - Variability: Tlag CV 12.1% (in vitro), 24.6% (in vivo); batch-to-batch CV 5.6-23.7% (p. 11). Device size 15.0 × 18.5 mm (p. 7, p. 11).
  - No f2 is reported.
- **How our project differs:**
  - Their sequencing is a binary barrier: each compartment is fully withheld, then released as a pulse, on a scale of hours. Our coats are designed for continuous two-aroma concentration curves over 60 s in the mouth, with an explicit erosion-front model, mouth-air kinetics and optimisation.
  - Their only design rule is a linear thickness→lag fit. It does give a direct experimental precedent for "barrier thickness sets onset time", which is our lime→lavender delay mechanism.
  - Unlike us, they have in vivo data.
- **Table row:** `| Yoo et al., 2026, Drug Deliv. Transl. Res. | 3D-printed PLA/PVA capsule; PVA wall thickness sets the lag before sequential tablet release | Ours is seconds-scale continuous release in the mouth, optimised with an erosion model; theirs is hours-scale pulses from an empirical fit | Tlag 2.51 h (1.2 mm) to 10.35 h (3.6 mm), R² = 0.943 (p. 6) |`
- **Citation flags:**
  - Metadata matches: Drug Deliv. Transl. Res. (2026) 16:3804-3816, doi 10.1007/s13346-026-02071-3, published 3 March 2026 (p. 1). Authors: Seung-Dong Yoo, Yejin An, Gayoung Kim, Beom Soo Shin, Soyoung Shin.
  - PDF page n = journal page 3803 + n.

#### madzarevic2019ibuprofen — Madzarevic et al. 2019, Pharmaceutics
- **What it does:** DLP-prints ibuprofen tablets from PEGDA / PEG 400 / water using a D-optimal mixture design (11 formulations plus 3 tests). It trains two multilayer-perceptron neural networks (STATISTICA; MATLAB) to predict cumulative release at 1/2-8 h.
  It then picks an optimal formulation with a desirability function and checks the network predictions against experiment using R², f1 and f2.
- **Setting:**
  - Inputs: % PEGDA, PEG 400 and water. Network 2 also uses exposure time (p. 5).
  - Objective: extended release with a 2 h / 4 h / 6 h / 8 h target window (p. 6).
  - Time scale: 8 h dissolution, USP II at 75 rpm (p. 5).
  - Representation: composition only. Geometry is fixed: a cylinder 10.00 mm × 3.02 mm with 100 µm layers (p. 4).
  - Model: black-box neural network; Higuchi and Korsmeyer-Peppas fits for mechanism (p. 10).
  - Method: desirability-function numerical optimisation over network-predicted data (p. 6).
- **Numbers usable as reference / "performance on our metric":**
  - Model vs experiment for the optimal formulation (p. 13):
    - Network 1: f1 = 14.30, f2 = 52.15 (similar by f2 ≥ 50).
    - Network 2: f1 = 22.34, f2 = 44.91 (not similar).
    - R² of experiment vs prediction is 0.9811 (network 1) and 0.9960 (network 2) (p. 1, 14). So the network with the higher R² fails f2; the authors argue R² is not a suitable metric (p. 14).
  - Table 6 (p. 13), released at 2 / 4 / 6 / 8 h:

    | Source | 2 h | 4 h | 6 h | 8 h |
    |---|---|---|---|---|
    | Experiment | 29.85 | 51.18 | 65.73 | 76.60 |
    | Network 1 | 41.96 | 63.34 | 70.00 | 79.99 |
    | Network 2 | 45.37 | 62.77 | 76.66 | 88.46 |

    f2 is computed on only 4 time points (Eq. 2, p. 6). Our f2 uses every 5 s over 60 s.
  - Network 1 fit: one hidden layer of 8 units (3-8-5); RMS 0.0296, R² 0.9994 on validation; R² 0.9478 on 3 unseen test formulations (p. 11).
  - Network 2: five hidden layers (5, 5, 6, 5, 6 units); R² = 0.99877 on the whole dataset (p. 11).
  - Release mechanism: the Higuchi model fits best (R² 0.9746-0.9993); Fickian diffusion, "no erosion or swelling" (p. 10).
  - Fastest and slowest release at 8 h: F7 90.72 ± 5.06%, F8 38.04 ± 1.41% (p. 8).
- **How our project differs:**
  - Theirs is a surrogate trained on 11 experiments; ours is a physics-based forward model with no lab data yet.
  - Their design variable is composition at fixed geometry; ours is coat geometry and material order with prescribed doses.
  - Their release is diffusion from a non-eroding matrix over hours; ours is erosion-driven over seconds.
  - Useful precedent: the same FDA f2 ≥ 50 threshold used as a model-vs-reality accuracy score, landing barely above 50.
- **Table row:** `| Madzarevic et al., 2019, Pharmaceutics | Neural-network surrogate plus desirability optimisation of DLP-printed ibuprofen tablet composition for 8 h extended release | Ours: physics-based erosion model, geometry and coat design, seconds-scale two-aroma release; no training data | Prediction vs experiment f2 = 52.15 (network 1) and 44.91 (network 2) (p. 13) |`
- **Citation flags:**
  - Metadata matches: Pharmaceutics 2019, 11, 544, doi 10.3390/pharmaceutics11100544, published 18 Oct 2019 (p. 1).
  - Possible inconsistency inside the paper: the optimisation criterion asked for "not more than 30%" released at 2 h (p. 6), yet the chosen optimum was predicted at 41.96% at 2 h (p. 12). The measured value (29.85%) does meet the criterion.

### Methods


Page numbers are PDF pages (from the "=== PAGE n ===" markers, or rendered page images for Sethian).
Where the printed page number differs it is given as "printed p. X".

#### fda1997dissolution — FDA (CDER) 1997, FDA Guidance for Industry
- **What it does:** FDA guidance "Dissolution Testing of Immediate Release Solid Oral Dosage Forms" (Aug 1997): how to set
  dissolution specifications and how to compare dissolution profiles before/after a manufacturing change (f1, f2, multivariate/model-dependent methods).
- **Setting:**
  - inputs: mean % dissolved over time for a test (postchange) and a reference (prechange) batch, 12 units each
  - objective: decide whether two dissolution profiles are "similar"
  - time scale: minutes (example time points 15, 30, 45, 60 min; 85% in 15 min marks rapidly dissolving)
  - representation: cumulative % dissolved at n shared time points
  - model: model-independent (f1, f2) or model-dependent / multivariate confidence region
  - method: closed-form difference/similarity factors on mean profiles
- **Numbers usable as reference / "performance on our metric":**
  - f2 = 50 · log{[1 + (1/n) Σ_{t=1..n} (R_t − T_t)²]^−0.5 · 100}; f1 = {Σ|R_t − T_t| / Σ R_t} · 100; source cited as Moore & Flanner 1996 (p. 11, printed p. 8)
  - "Generally, f1 values up to 15 (0-15) and f2 values greater than 50 (50-100) ensure sameness or equivalence of the two curves" (p. 12, printed p. 9)
  - Conditions for using f2 (p. 12, printed p. 9): 12 units each of test and reference; mean values used; "most suitable ... when three to four or more dissolution time points are available"; same conditions and same time points for both profiles; "Only one measurement should be considered after 85% dissolution of both the products"; to use mean data, %CV at early time points (e.g. 15 min) should be ≤ 20% and ≤ 10% at other time points
  - If within-batch variation is more than 15% CV, a multivariate model-independent procedure (90% CI of the multivariate statistical distance) "is more suitable" (pp. 12–13, printed pp. 9–10)
  - 85% dissolution in 15 min in 0.1N HCl: product behaves like a solution / bioavailability not dissolution-limited (p. 6)
  - SUPAC-IR recommends profile comparison with the model-independent approach and f2 (p. 14, printed p. 11)
- **How our project differs:** we use f2 as a shape score between a simulated cumulative aroma release and a design target
  (not test vs reference batches), sampled every 5 s over 60 s (12 points, seconds not minutes), on deterministic model output
  so the 12-unit / %CV preconditions do not apply. If our curves exceed 85% early, the guidance's "only one point after 85%" rule
  would cut the points used; check whether our f2 applies it (I could not verify from the brief). The ≥ 50 threshold is a regulatory convention for "sameness"; it is not calibrated for aroma perception.
- **Table row:** `| FDA (CDER), 1997, FDA Guidance for Industry | Guidance on dissolution testing; defines f1/f2 profile-similarity factors | We apply f2 to simulated aroma release vs target (5 s grid, 60 s), not batch-vs-batch drug dissolution | f2 > 50 (50-100) = similar (p. 12); formula p. 11 |`
- **Citation flags:** corporate author (U.S. FDA, CDER), dated August 1997, document code "BP 1" (p. 1). f2 originates in Moore & Flanner 1996 (cited on p. 11), not the FDA document itself.

#### hansen2016cmaes — Hansen 2016, arXiv:1604.00772 (tutorial)
- **What it does:** Tutorial on the Covariance Matrix Adaptation Evolution Strategy: sampling, selection/recombination,
  covariance adaptation (rank-one, rank-μ), step-size control (CSA), default parameters, boundary handling, MATLAB code.
- **Setting:**
  - inputs: black-box objective f: R^n → R (only rankings of f-values used)
  - objective: minimise non-linear, non-convex, possibly rugged functions in continuous domain
  - time scale: iterations/generations (function evaluations)
  - representation: multivariate normal search distribution m, σ, C
  - model: evolution strategy with derandomised covariance and step-size adaptation
  - method: (μ/μ_W, λ)-CMA-ES with weighted recombination, negative weights (default since 2016)
- **Numbers usable as reference / "performance on our metric":**
  - Default population size λ = 4 + ⌊3 ln n⌋ ("can be increased"), Eq. (48), Table 1 (Table 1, p. 31)
  - μ = ⌊λ/2⌋ positive weights; raw weights w'_i = ln((λ+1)/2) − ln i; c_m = 1 (Table 1, p. 31)
  - Step size: c_σ = (μ_eff + 2)/(n + μ_eff + 5); d_σ = 1 + 2 max(0, sqrt((μ_eff − 1)/(n + 1)) − 1) + c_σ (Table 1, p. 31)
  - Covariance: c_c = (4 + μ_eff/n)/(n + 4 + 2μ_eff/n); c_1 = α_cov/((n + 1.3)² + μ_eff); c_μ = min(1 − c_1, α_cov(1/4 + μ_eff + 1/μ_eff − 2)/((n + 2)² + α_cov μ_eff/2)), α_cov = 2 (Table 1, p. 31)
  - The author advises not to change defaults "apart from increasing the population size λ ... and possibly decreasing α_cov on noisy functions"; restarts with increasing population size recommended (p. 32)
  - Initialisation: if optimum is expected in [a, b]^n, choose m uniformly in [a, b]^n and σ = 0.3(b − a) (footnote, p. 29)
  - Termination guidance: TolFun 10^−12 as "conservative first guess", TolX 10^−12 × initial σ (p. 34)
  - Boundary handling: repair-with-penalty f(x_repaired) + α‖x − x_repaired‖² for box constraints; plain repair "not recommended" (p. 35)
  - Invariance to strictly monotonic transforms of f (rank-based), and to affine search-space transforms given matching initialisation (p. 24)
- **How our project differs:** we use CMA-ES only as the outer loop of a bilevel optimiser over a few coat depths
  (≥ 0.3 mm, i.e. box/feasibility constraints) plus discrete material choices; the inner exact convex QP for aroma doses
  makes f the QP optimum, so the outer objective is cheap and deterministic. Discrete material choice is outside CMA-ES's
  continuous setting (needs encoding/enumeration). State which λ we used relative to the default 4 + ⌊3 ln n⌋.
- **Table row:** `| Hansen, 2016, arXiv:1604.00772 | Tutorial and default settings for the CMA-ES black-box optimiser | We use CMA-ES as outer loop over coat depths/materials with exact inner QP for doses | λ = 4 + ⌊3 ln n⌋ (Table 1, p. 31) |`
- **Citation flags:** the PDF is arXiv:1604.00772**v2**, dated 10 Mar 2023 ("Compiled March 13, 2023", p. 1); v1 was 2016. Table 1 is titled "Default Parameters (in 2016)". Single author (N. Hansen, Inria). If citing page numbers, say v2.

#### angelopoulos2021ltt — Angelopoulos et al. 2021, arXiv:2110.01052
- **What it does:** "Learn then Test": calibrates any predictive model so a user-chosen risk is controlled with a finite-sample
  guarantee, by recasting parameter selection as multiple hypothesis testing (one null per candidate λ).
- **Setting:**
  - inputs: pretrained model, i.i.d. calibration set of size n, discrete grid Λ = {λ_1..λ_N}, risk tolerance α, error level δ
  - objective: find λ̂ with P(R(T_λ̂) ≤ α) ≥ 1 − δ ((α, δ)-risk-controlling prediction, Definition 1)
  - time scale: n/a (offline calibration)
  - representation: per-λ empirical risk and p-value
  - model: distribution-free; risk need not be monotone in λ, λ may be multi-dimensional
  - method: null H_j: R(λ_j) > α; p-values from concentration inequalities (Hoeffding-Bentkus); FWER-controlling procedure (Bonferroni, fixed-sequence, graph-based)
- **Numbers usable as reference / "performance on our metric":**
  - Guarantee (Theorem 1): if each p_j is super-uniform under H_j and A controls FWER at level δ, then P(sup_{λ∈Λ̂} R(λ) ≤ α) ≥ 1 − δ; so any λ ∈ Λ̂ is an (α, δ)-RCP (p. 3)
  - Any λ in Λ̂ may be chosen, even data-driven, "without concern about double-dipping" (p. 4)
  - Hoeffding-Bentkus p-value for losses in [0, 1]: p_j^HB = min(exp{−n h1(R̂_j ∧ α, α)}, e·P(Bin(n, α) ≤ ⌈n R̂_j⌉)), h1(a,b) = a log(a/b) + (1−a) log((1−a)/(1−b)) (Proposition 1, p. 4)
  - Bonferroni: Λ̂ = {λ_j : p_j ≤ δ/|Λ|} (p. 3; Proposition 2, p. 4); fixed-sequence testing also controls FWER (Proposition 3, p. 5)
  - "10% as a representative value of δ" (p. 2); experiments use e.g. α = 0.2, δ = 0.1, n = 4000 MS COCO points, Λ = {0, 0.001, ..., 1} (p. 8)
  - Requires i.i.d. calibration data (p. 2); for unbounded losses only asymptotically valid CLT p-values (p. 4)
- **How our project differs:** our "calibration data" are simulated eaters drawn from our own parameter distribution, so the
  guarantee holds only with respect to that simulated population, not real people. Our λ is a design/tolerance choice
  for a fixed capsule rather than a post-processing threshold of an ML model; the loss must be bounded in [0, 1] (e.g.
  indicator of f2 < 50 or onset error > tolerance) for the HB p-value to be valid.
- **Table row:** `| Angelopoulos et al., 2021, arXiv:2110.01052 | Distribution-free risk control by multiple testing over candidate parameters (Learn then Test) | We apply LTT to simulated eaters, so the guarantee holds for the model population, not real mouths | P(sup R(λ) ≤ α) ≥ 1−δ (Thm 1, p. 3) |`
- **Citation flags:** authors Angelopoulos, Bates, Candès, Jordan, Lei. The PDF is arXiv v5 (29 Sep 2022), header dated
  October 3, 2022 (p. 1); first version 2021. The text gives no journal venue. I believe it was later published in a
  journal (Annals of Applied Statistics?) but this PDF does not confirm it.

#### sethian1996fastmarching — Sethian 1996, PNAS (read from the Oct. 1995 preprint)
- **What it does:** Introduces the fast marching level set method for monotonically advancing fronts (speed F > 0 depending
  only on position). It solves the eikonal equation |∇T| F = 1 in one upwind pass, using a heap to order narrow-band points.
- **Setting:**
  - inputs: speed function F(x) > 0 on a grid; initial front Γ
  - objective: arrival-time surface T(x) of the front
  - time scale: n/a (stationary; T is the output)
  - representation: Eulerian grid; points tagged Alive / NarrowBand (trial) / FarAway
  - model: eikonal |∇T| F = 1 (Eq. 6), viscosity solution
  - method: upwind quadratic update (Rouy–Tourin-style gradient, Eq. 8), accept smallest trial value, heap with back pointers
- **Numbers usable as reference / "performance on our metric":**
  - Eikonal form |∇T| F = 1, Eq. (6) (p. 6)
  - Upwind discretisation [max(max(D^−x T, 0), −min(D^+x T, 0))² + max(max(D^−y T, 0), −min(D^+y T, 0))²] = 1/F²_ij, Eq. (8), taken from Rouy & Tourin; choose the largest root of the quadratic (pp. 7, 9)
  - Algorithm (initialise Alive / NarrowBand T = dy/F / FarAway T = ∞; loop: accept min, update 4 neighbours) (pp. 8–9)
  - Complexity as stated in this preprint: O(N²) work on an N×N grid "assuming ... it takes no work" to find the minimum (p. 9); heap-sort with back pointers "results in an O(log N) algorithm for the total amount of work, where N is the number of points in the narrow band" (p. 12). It does **not** state "O(N log N)" verbatim; that is the usual reading (O(log N) per accepted point).
  - Narrow band level set: work in 3D on N³ grid drops to O(kN²), k = band width in cells (p. 5)
  - Timings on a Sparc10 to T = 10 (Fig. 7, p. 14): 50³: 0.2 s total; 100³: 9.4 s; 150³: 41.7 s; 200³: 89 s (front propagation alone 0.1 / 8.2 / 37.8 / 80.0 s)
  - Test speed F = e^{−64 r²}(cos²(12z) + .01) (lithographic development), 50×50×50 grid (Eq. 11, Fig. 6, p. 13); timing study used cos²(6z) (p. 13)
- **How our project differs:** our voxel solver is a 3D Godunov upwind eikonal solver of the same family, with piecewise-constant
  speeds per material (and a chew-factor jump in time after the bite), applied to saliva erosion of a 12 mm sphere
  inward from the surface (and from cracks). Sethian's speeds are smooth and time-independent; a time-varying chew factor
  is not a pure eikonal problem unless handled by re-scaling time. For concentric coats we bypass this with an exact closed form.
- **Table row:** `| Sethian, 1996, PNAS | Fast marching: one-pass heap-ordered upwind solver for eikonal arrival times | We use a Godunov eikonal voxel solver for capsule erosion with per-material speeds and a chew-factor step | O(log N) heap per update; 100³ in 9.4 s on Sparc10 (Fig. 7, p. 14, preprint) |`
- **Citation flags:** the PDF is the author's preprint "A Fast Marching Level Set Method for Monotonically Advancing
  Fronts", J.A. Sethian, dated Oct. 20, 1995, "Submitted for Publication: Proceedings of the National Academy of
  Sciences" (p. 1). Page numbers above are preprint pages (17 PDF pages), not the PNAS pagination (PNAS 93(4), 1996, as cited).
  Contents may differ from the published version. The text says the scheme "was first described in [25]" (p. 2), so there is an earlier source. Page 14 ends with a truncated "Furth".

#### sigmund2001topopt99 — Sigmund 2001, Structural and Multidisciplinary Optimization 21:120–127
- **What it does:** Educational 99-line MATLAB code for SIMP compliance-minimisation topology optimisation, with an
  optimality-criteria optimiser, a mesh-independency sensitivity filter and a compact FE solver (36 + 12 + 16 + 35 lines).
- **Setting:**
  - inputs: nelx, nely, volfrac, penal, rmin (top(nelx,nely,volfrac,penal,rmin))
  - objective: minimise compliance c = UᵀKU subject to volume fraction f and KU = F, 0 < x_min ≤ x ≤ 1 (Eq. 1)
  - time scale: n/a (static)
  - representation: element densities on a rectangular grid of square bilinear elements
  - model: SIMP power law (x_e)^p · k0, linear elasticity
  - method: OC update with move limit and damping, Lagrange multiplier by bisection, sensitivity filter
- **Numbers usable as reference / "performance on our metric":**
  - Line count: 99 total = 36 main + 12 OC + 16 filter + 35 FE; 49 lines suffice excluding comments/output/FE (p. 1, printed p. 120)
  - Default example: top(60,20,0.5,3.0,1.5) on half MBB-beam (p. 3, printed p. 122)
  - Penalisation typically p = 3 (p. 2); OC damping η = 1/2 (p. 2); move = 0.2, bisection l1 = 0, l2 = 100000 until l2 − l1 > 1e-4 is false (code line 39–40, p. 7)
  - x_min = 0.001 (code, p. 7); stop when max change < 0.01 ("rather 'sloppy'", p. 3; code line 8, p. 7)
  - Material: E = 1, nu = 0.3 (code lines 88–89, p. 8, printed p. 127)
  - Other examples: cantilever top(32,20,0.4,3.0,1.2) (p. 4); two-load top(30,30,0.4,3.0,1.2) (p. 5); passive hole top(45,30,0.5,3.0,1.5) (p. 5)
  - Filter: Ĥ_f = rmin − dist(e,f), modified sensitivities Eq. (5); "not yet been proven to ensure existence" but mesh-independent in practice (p. 3)
  - No run times given; says MATLAB is "rather slow compared to a Fortran implementation" (p. 6)
- **How our project differs:** it is only a reference for gradient-based, density-on-grid design. We optimise a handful of
  coat depths, materials and doses (bilevel CMA-ES + exact QP), not a voxel density field, and our objective is a time-dependent
  release curve, not static compliance. So there are no adjoint FE sensitivities, and no filter or SIMP penalisation is needed.
- **Table row:** `| Sigmund, 2001, Struct. Multidisc. Optim. | 99-line MATLAB SIMP topology optimisation with OC update and sensitivity filter | We optimise few layer parameters via bilevel CMA-ES+QP for a release-time target, not a density field | top(60,20,0.5,3.0,1.5), p = 3, move 0.2 (pp. 2–3, 7) |`
- **Citation flags:** venue printed as "Struct Multidisc Optim 21, 120–127, Springer-Verlag 2001", "Educational article",
  received October 22, 1999 (p. 1). PDF p. n = journal page 119 + n. Single author.

## Not read (PDF pending; see DOWNLOADS_TODO.md)

These works are in `references.bib` but their PDFs are not downloaded yet, so they were **not read**. The one-line
description is from the team's `papers.db` / `curation.csv` (abstract level only), **not checked against the paper**;
no numbers are given. Do not cite numbers from them until the PDF is in `papers/` and these notes are completed.

| key | work | abstract-level description (from papers.db, unverified) | status |
|---|---|---|---|
| `meng2026emulsions` | Meng, Chen, Yang, Zhu, Food Hydrocolloids 172 (2026) 111929 | Two emulsifiers with different saliva sensitivity give sequential in-mouth release of two aromas. | not read |
| `sadovoy2013lbl` | Sadovoy et al., ACS AMI 5 (2013) 8948-8954 | Layer-by-layer protein/polyphenol shells hold a fragrance emulsion; release order follows volatility. | not read |
| `harrison1998simulation` | Harrison, Campbell, Hills, J. Agric. Food Chem. 46 (1998) 2736-2743 | Mechanistic simulation of flavour release from solid food during chewing (mass transfer at food-saliva interface). | not read |
| `peltier2026digimouth` | Peltier, Mourabit, Andriot, Coulibaly, Trelea, bioRxiv (2026) | Python framework of mouth-pharynx-nose reactors (ODEs) for in vivo aroma release, liquid and melting foods. | not read |
| `miyatake2026chewtect` | Miyatake, Yamada, Peng, Punpongsanon, ACM DIS 2026, pp. 3060-3073 | Computational moulding of internal structure to author a time-varying food texture. | not read |
| `li2025aromabite` | Li et al., CHI EA 2025, pp. 1-8 | Edible capsules that release scent retronasally while eating. | not read |
| `mercadeprieto2011failure` | Mercade-Prieto et al., AIChE J. 58 (2012) 2674-2681 | FEM of elastic-plastic core-shell microcapsules under compression; predicts shell failure. | not read |
| `novak2018virtual` | Novak et al., AAPS PharmSciTech 19 (2018) 3414-3424 | Inverse design of 3D-printed tablet structure for a prescribed drug release profile from precomputed motifs. | not read |
| `gupta2015printed` | Gupta et al., Nano Letters 15 (2015) 5321-5329 | 3D-printed core-shell capsules whose shells rupture on demand under laser light. | not read |
| `lee2018capsules` | Lee, Lee, Amstad, Kim, Adv. Mater. Technol. 3 (2018) 1800006 | Microfluidic capsules-in-capsules; two membranes degrade at different rates for sequential release. | not read |
| `saltelli2010variance` | Saltelli et al., Comput. Phys. Commun. 181 (2010) 259-270 | Estimators and sampling design for first-order and total Sobol sensitivity indices (method we use for Sobol indices). | not read |
| `moore1996f2` | Moore and Flanner, Pharm. Technol. 20(6) (1996) 64-74 | Origin of the f1/f2 dissolution-profile comparison factors. | not read |

## Added 2026-12-08: bounds on the optimal design
- Angeris, Vučković, Boyd, "Computational Bounds for Photonic Design", arXiv 1811.12936 (papers/angeris2019bounds.pdf).
  p. 1 (abstract): computes a bound on the true optimal value of a physical design problem, "physical designs with
  objective smaller than our bound are impossible to achieve"; the bound uses Lagrange duality. Closest prior
  idea to our E35 certificate (we bound the loss of every concentric capsule by a convex relaxation plus branch
  and bound).
