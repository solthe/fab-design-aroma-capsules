# E31. 3D design: fracture-robust coats, non-axisymmetric features, and the printed capsule

Files (all new): `sim/e31_core.py` (3D solver with crack scenarios, multi-scenario dose QP, crack distribution),
`sim/e31_check.py`, `sim/e31a_robust.py`, `sim/e31a_eval.py`, `sim/e31b_3d.py`, `sim/e31b_eval.py`,
`sim/e31b_print.py`, `sim/e31c_fab.py`, `sim/e31_tables.py`, `sim/e31_figs.py`, `sim/e31_anim.py`.
Results are in `sim/runs/v2/e31/`:
- `PREREG.md`, written before any optimisation, with an addendum written before the print-aware runs;
- `check.log`; `a/`, `b/`, `p/`, `c/` (designs, as-built exports, G-code);
- `a_eval_*.json`, `b_eval.json`, `tables.md` (every number below);
- queue logs.

Figures are `sim/runs/v2/figs/e31_*.png`; animations are `sim/runs/v2/anim/e31_*.gif`.
Baselines are the exact concentric optima (`shell_exact.py` and the `exact_bl.py` dose QP; E30 queue, K = 5, t_min 0.3 mm, best seed per target). The old `aroma_sim` designs are not used.

## 1. Questions, hypotheses and targets (pre-registered)

E24/E29 showed that a bite which cracks the capsule moves the inner aroma's onset by 7-14 s, while the optimisers model the bite only as a speed-up. E31 asks three questions:
- (a) Can a coat design that expects cracks keep its curves?
- (b) Do non-axisymmetric, printable 3D features beat the best concentric design?
- (c) Does the printed object reproduce the simulated one?

Targets: the four v2 targets with the `lit_fast` parameters, scored by `optimize.curve_loss`; burst and alternating come first. Pass/fail thresholds are in `runs/v2/e31/PREREG.md`.

| id | hypothesis / pass criterion | result |
|---|---|---|
| H1 | exact optimum: expected held-out fracture loss >= 2x its nominal loss (burst, alternating) | **pass** (3.4x, 3.6x; lavender_first 4.7x; sequential 1.2x) |
| H2 | re-dosing only (same coats, expected-loss QP) cuts the expected loss >= 15% on >= 2 targets | **FAIL** (2%, 5%, 5%, 14.8%) |
| H3 | robust coats: expected loss <= 0.7x exact for burst AND alternating, nominal rising <= 0.01 | **FAIL on the nominal clause**: 0.67-0.68x and 0.58-0.61x, but nominal +0.014 / +0.010-0.011 |
| H4 | train vs held-out expected loss within 20% | **pass** (-5% to 0%) |
| H5 | brittle-only cracks (exploratory) | burst helps (0.71-0.74x); alternating blind-trained design is *worse* (2.1x), see 3.4 |
| H6 | 64 fresh eaters, robust better than exact, paired Wilcoxon p < 0.01, burst and alternating | **FAIL** (burst p 0.50-0.79; alternating s1 p 8e-5, s0 p 0.97) |
| H7 | 3D features beat the best exact concentric design (any K <= 8) by >= 10% nominal on >= 1 target (expected FAIL) | **FAIL** as expected, see 4 |
| H8 | 3D beats robust concentric by >= 10% under fracture (exploratory) | **FAIL** (held-out expected: burst 0.0475 vs 0.0481 robust concentric, -1%; alternating 0.0403 vs 0.0415, -3%, other seed 0.0530) |
| H9 | burst lime f2 <= 56.2 (E17 instant-release bound), expected <= 47.4 +- 1.5 | **pass** (every burst design: lime f2 45.6-46.5, including robust and print-aware ones) |
| H10 | exported fine-grid 3D design, as built at 0.4 x 0.3 mm, within 0.005 loss | **FAIL** (+0.052 on alternating; 0.2 mm raster +0.0039) |
| H11a | printed concentric (optimised as printed, 0.4 x 0.3 mm) within 0.005 of exact K5 | **pass** (alternating 0.0210 vs 0.0201; burst 0.0227 vs 0.0216) |
| H11b | printed 3D beats printed concentric by >= 10% on >= 1 target | **pass vs K5** (alternating -32% at dx 0.1, -23% at dx 0.05; lavender_first -12%); **vs printed K8 unresolved** (alternating -9.5% / -15%, burst +4.5% / -7% at dx 0.1 / 0.05) |
| H11c | exported print-aware design reproduces its optimised loss within 0.002 | **mixed**: bit-exact at the optimiser resolution (dx 0.1, gap 1e-9); at dx 0.05 gaps 0.0003 / 0.006 (alternating s1 / s0), 0.0018 / 0.0023 (burst s0 / s1) |

## 2. What was built, end to end

**Solver (`e31_core.py`).** The E24 voxel physics, rewritten for batches of scenarios:
- arrival-time erosion with a per-material time warp for the bite;
- 6-neighbour Godunov sweeps inside a `while_loop`; release ramps; the clearance filter of `aroma_sim`;
- one solve gives the unit-dose response G[region, t, aroma] for every scenario at once (`lax.map`).

The dose problem stays an exact convex QP: for scenario weights w_s, minimise sum_s w_s ||G_s m - C*||^2 over masses m on each aroma's simplex (FISTA plus simplex projection; `place_aroma_multi`).

**A crack** is a plane with a normal n and an offset o. At t_bite every voxel within a half-voxel of the plane becomes a free surface, with arrival time W(t_bite) + |distance| x slowness. Its release floor is t_bite: aroma on a crack face starts leaking at the bite. Two variants:
- *partial*: the face exists only within depth d_lim of the outer surface;
- *brittle-only*: the face opens only in isomalt voxels.

**Checks (`check.log`).** At dx 0.1 mm the 3D nominal loss of the exact burst optimum is 0.0210, against 0.0216 from the exact 1D solver. Over 7 random crack scenarios the loss is within 0.0018 of dx 0.075 at dx 0.1, and within 0.008 at dx 0.2 (used only inside CMA-ES). Every number in the tables is re-evaluated at dx 0.1 or finer.

**Fracture distribution (input to E31a).**
- Number of cracks at t_bite: P(0, 1, 2, 3) = 0.25 / 0.35 / 0.25 / 0.15. *Assumption*: no source gives these numbers, so results are also reported per crack count and can be reweighted.
- Orientation isotropic; offset U(-0.5 R, 0.5 R).
- Full opening with p = 0.5; otherwise partial with d_lim ~ U(1, 4) mm. Justification: Agrawal & Lucas (2003, *Proc R Soc B* 270:1277-1282) show that the first-bite crack starts at the incisor indentation and that the resistance to it scales with sqrt(E R). A crack that has not run through is therefore a crack from the surface to a finite depth.
- Brittle-only sensitivity: Agrawal, Lucas, Prinz & Bruce (1997, *Arch Oral Biol* 42:1-9) relate food breakdown to the toughness/modulus ratio. Glassy isomalt fragments; tough gelatin and soft cocoa butter do not.
- Sets: training = nominal + (4, 3, 3) scenarios with 1/2/3 cracks (seed 1001). Held-out = nominal + (16, 12, 12) (seed 2002), in a blind version and a brittle-only version.
- Expected loss = sum over crack counts of P(n) x the mean loss of that stratum.

**E31a optimisation.**
- Design: 5 coats parameterised as in `exact_bl` (thicknesses via `designspaces.shell_depths`, t_min 0.3 mm; material by argmax). Doses come from the expected-loss QP over the 11 training scenarios.
- Search: CMA-ES (`bench.m_cmaes`, IPOP), budget 1500, dx 0.2, two seeds, started from the exact optimum.
- Output: coats, materials and doses (JSON). Evaluation: held-out and brittle-only sets at dx 0.1, plus 64 fresh eaters (`RB.sample_cfgs(256, 2027)[:64]`, dx 0.15, nominal + 12 held-out scenarios, per-eater targets via `O.target_curves`).

**E31b 3D design space (`e31b_3d.py`).**
- The same 5 coats, plus one *pocket set* and one *radial channel set*.
- Each set: count in {0, 6, 8, 12, 14, 18, 20, 26}, the octahedral-symmetric direction sets of the cube (faces, corners, edges); radius >= 0.15 mm (diameter >= the 0.3 mm minimum feature); depth; material; its own dose region.
- Pockets are spheres at a chosen depth. Channels are cylinders from the surface inwards.
- 3 + 3 + 6 numbers on top of the coat vector; octant symmetry; doses by the same QP (K + 2 regions).
- CMA-ES with budget 3000 at dx 0.1, three seeds per target, started from the exact optimum with features off; re-evaluated at dx 0.05 with the doses fixed.

**E31c printing (`e31c_fab.py`, `e31b_print.py`).** `fabricate.py` writes recipes and ring G-code only for axisymmetric designs, so a raster slicer was added, following the same conventions:
- two hemispheres printed flat side down and joined; one tool per ink (material + aroma concentration); 1.75 mm filament-equivalent extrusion; 2 mg of each aroma per capsule (E7);
- the print grid is a 0.4 mm raster x 0.3 mm layers, and each print cell takes the design at its centre;
- as-built check: each fine voxel (dx 0.05) takes its print cell's material and region, the outer surface becomes the printed staircase, and ink concentrations are held fixed, so region masses follow the as-printed volumes.

*Print-aware optimisation* (after H10 failed) puts exactly this quantisation inside the CMA-ES loop: the loss being optimised is the loss of the printed object.

### Design choices and why
- **Expected loss, not worst case.** The crack is random and the eater meets one draw. Worst case would sacrifice the nominal capsule entirely to a 3-crack bite (P = 0.15).
- **Blind cracks as the main set.** Without fracture data per material, letting every material crack is the conservative assumption. Brittle-only is the sensitivity case the literature points to.
- **Exact dose QP inside every evaluation.** CMA-ES searches geometry only, and doses are optimal for each geometry. This makes the comparison with the exact baseline fair (H2 isolates the dose effect).
- **Low-dimensional 3D parameterisation.** 12 extra numbers, symmetric sets and a minimum feature of 0.3 mm. Every candidate is printable by construction; a free voxel field is not printable at 0.4 mm and would not converge.
- **Fair 3D comparison.** Same t_min, same materials, same QP. Concentric baselines are the best exact design with K up to 8 (more regions = more freedom; the 3D design has K + 2 = 7).
- **Print-aware optimisation added after a failure.** The pre-registered H10 failed. The fix and its new targets (H11) were written into PREREG.md before those runs.

## 3. E31a results: fracture-robust coats

Held-out expected loss (dx 0.1); full table with the brittle-only set in `runs/v2/e31/tables.md`.

| target | design | nominal | held-out expected | 1 crack | 2 cracks | 3 cracks |
|---|---|---|---|---|---|---|
| burst | exact optimum | 0.0210 | 0.0721 | 0.053 | 0.100 | 0.155 |
| burst | exact, re-dosed | 0.0223 | 0.0710 | 0.051 | 0.098 | 0.154 |
| burst | robust (s1) | 0.0353 | **0.0481** (0.67x) | 0.031 | 0.055 | 0.097 |
| alternating | exact optimum | 0.0200 | 0.0720 | 0.058 | 0.103 | 0.138 |
| alternating | exact, re-dosed | 0.0241 | 0.0687 | 0.053 | 0.097 | 0.133 |
| alternating | robust (s0) | 0.0315 | **0.0415** (0.58x) | 0.035 | 0.047 | 0.065 |
| lavender_first | exact optimum | 0.0093 | 0.0432 | 0.030 | 0.062 | 0.101 |
| lavender_first | robust (s1) | 0.0132 | **0.0145** (0.34x) | 0.010 | 0.015 | 0.025 |
| sequential | exact optimum | 0.0140 | 0.0166 | 0.015 | 0.018 | 0.023 |
| sequential | robust (s0) | 0.0146 | 0.0153 (0.92x) | 0.014 | 0.016 | 0.019 |

**3.1 What the robust designs do (mechanism).** The exact optima hide the inner aroma behind slow gelatin or isomalt and dose it into a thin layer. A crack exposes that layer at 3 s, and the inner aroma floods in early (lavender in burst, the second lime pulse in alternating). The robust designs do two things:
- They put the late aroma in a thick, slow layer, so a crack face exposes only a little of it at a time (burst: lavender in 1.3 mm of isomalt over a 3.4 mm cocoa-butter or isomalt core).
- They move the dosed layers to materials that release slowly even on a crack face.

In alternating, the gelatin stack becomes isomalt with the second lime dose placed farther out. The cost is a flatter nominal curve: the nominal loss rises by 0.010-0.014 for burst and alternating, which is just past the pre-registered 0.01 limit (H3 FAIL on that clause). Lavender_first is the best case: 0.34x expected for only +0.004 nominal.

**3.2 Re-dosing alone is not enough (H2 FAIL).** With the coats fixed, the expected-loss QP gains only 2-5% (14.8% for lavender_first). Robustness has to come from the geometry: which material and which depth hold each aroma.

**3.3 Generalisation (H4 pass).** Held-out losses are 0-5% *lower* than training (the held-out set has proportionally fewer partial cracks with a deep d_lim). Training on 10 scenarios was enough.

**3.4 Brittle-only cracks (H5).** If only isomalt cracks, the exact alternating optimum (all gelatin) does not crack at all, while the robust design trained on blind cracks (mostly isomalt) does: 2.1x worse. A design should therefore be trained for the fracture model it will meet. Brittle-trained runs (`*_brittle.json`):
- Burst: the brittle-trained design removes the isomalt (gelatin and cocoa butter only). It is crack-immune under brittle cracks: expected 0.0297 = its nominal, 0.45x the exact optimum's 0.0661, at a nominal cost of +0.009. Under blind cracks it is the worst design (0.146).
- Alternating: the brittle-trained design is the exact optimum again (all gelatin, 0.0198).

So if the brittle-only model is right, the robust answer is simply "no isomalt in the stack". If the blind model is right, it is "thick slow layers". The two fracture models call for opposite designs, and only a fracture measurement can choose between them (section 8).

**3.5 Fresh eaters (H6 FAIL).** Across 64 eaters, each with their own rates and flow and the same 12 held-out cracks:
- burst: median expected loss 0.133 for the exact optimum vs 0.130-0.134 robust (p 0.50-0.79);
- alternating: 0.139 vs 0.100 (s1, better for 75% of eaters, p 8e-5) and 0.119 (s0, p 0.97);
- sequential s0: 0.084 to 0.060 (p 0.003).

Eater variability (loss about 0.1) is larger than the crack effect (about 0.05), so robustness to cracks is not robustness to eaters. The pass share (loss below the threshold) barely moves, and drops for alternating s1 (0.08 to 0.04).

## 4. E31b results: non-axisymmetric 3D designs

Nominal loss; fine-grid designs re-evaluated at dx 0.05 with fixed doses (`b_eval.json`):

| target | exact K5 | exact best K<=8 | 3D, 3 seeds (dx 0.05) | features CMA-ES chose (best seed) |
|---|---|---|---|---|
| alternating | 0.0201 | 0.0144 | 0.0145 / 0.0147 / 0.0148 | 14-26 deep gelatin pockets (r 0.3-0.37 mm, 3.1-3.7 mm deep) holding the late lime + 6-18 thin channels |
| burst | 0.0216 | 0.0205 | 0.0206 / 0.0211 / 0.0217 | 8-26 gelatin pockets or channels (r 0.5-1.3 mm) |
| sequential | 0.0137 | 0.0134 | 0.0135 / 0.0139 / 0.0143 | none of consequence |
| lavender_first | 0.0094 | 0.0091 | 0.0092 / 0.0092 / 0.0095 | none of consequence |

The concentric start simulated the same way gives 0.0199 / 0.0212 / 0.0137 / 0.0091, so the 3D gains are measured against the same discretisation.

- **Honest answer: on a fine grid, 3D brings nothing beyond more concentric coats (H7 FAIL, as expected).** CMA-ES uses the pockets and channels, but only as extra dose regions. Alternating improves 27% over K5 (0.0200 to 0.0146) by placing lime in 14-26 deep gelatin pockets as a third pulse. The exact K8 concentric design does the same with more coats (0.0144). Burst gains at most 5% over K8, and sequential and lavender_first gain nothing.
- **Under fracture (H8):** robust 3D designs (pockets and channels plus coats, trained on the same 10 crack scenarios) reach a held-out expected loss of 0.0475 (burst, both seeds) and 0.0403 / 0.0530 (alternating). The robust concentric designs reach 0.0481 and 0.0415. Features add nothing to fracture robustness either (H8 FAIL).
- **E17 bound (H9):** every burst design keeps lime f2 at 45.6-46.5: fine-grid, robust, print-aware and as-built. This is below the 47.4 bound for 0.3 mm features (H9 pass); no 3D trick beats the physical bound.

## 5. E31c results: from design to printer

**5.1 Fine-grid designs do not survive printing (H10 FAIL).** The alternating 3D design (s1) exported at a 0.4 mm raster x 0.3 mm layers and re-simulated as built loses +0.052. The 0.3 mm pockets and channels snap to 0 or 1 print cells and the outer staircase changes the thin first coat. Coats alone lose +0.011; the same design at a 0.2 x 0.2 mm raster loses +0.0039.

**5.2 Print-aware optimisation fixes it.** Optimising the as-printed object directly (0.4 x 0.3 mm):

| target | concentric K5, as printed | concentric K8, as printed | 3D (K5 + pockets + channels), as printed | fine-grid 3D design, printed |
|---|---|---|---|---|
| alternating | 0.0210 | 0.0158 | **0.0143** (s0; s1 0.0161) | 0.0194 (s0, printed as is); s1: 0.066 |
| burst | 0.0227 | **0.0198** | 0.0207 (s0), 0.0204 (s1) | 0.0245 (s0, printed as is) |
| sequential | 0.0145 | - | 0.0143 | - |
| lavender_first | 0.0100 | - | 0.0088 | - |

Re-simulated as built at dx 0.05 (doses fixed, `c/*/as_built.json`):

| target | printed K5 | printed K8 | printed 3D s0 | printed 3D s1 |
|---|---|---|---|---|
| alternating | 0.0211 | 0.0191 | 0.0204 | **0.0163** |
| burst | 0.0274 | 0.0241 | **0.0224** | 0.0227 |

On the printer, 3D features beat the printed K5 design at both resolutions: alternating -32% (dx 0.1) and -23% (dx 0.05, best seed); lavender_first -12% (H11b pass). The fair comparison is against a printed K8 concentric design (same number of dose regions or more), and there the answer depends on the solver resolution:
- dx 0.1: -9.5% (alternating), +4.5% (burst);
- dx 0.05: -15% (alternating), -7% (burst).

Re-simulating the same printed design at dx 0.1 vs 0.05 moves its loss by up to 0.006, the same size as these differences. **A 3D advantage over an equally rich concentric print is therefore not resolved.** At most it is about 10%, for alternating only.

Why the printer changes the picture at all: at 0.4 x 0.3 mm the thin coats are staircased and lose definition, which hurts concentric and 3D designs alike. The pockets, meanwhile, survive as single print cells (0.4 x 0.4 x 0.3 mm) and keep a third dose region where the K5 design has none.

**5.3 The exported file (H11c).** Exported designs (`runs/v2/e31/c/<design>_w0.4_z0.3/`) contain:
- `capsule.gcode`: per layer, per tool, serpentine raster; two hemispheres;
- `as_built.json`: inks with mg aroma per g matrix, region volumes, designed vs as-built curves and f2;
- `slices.npz`: per-layer ink maps.

The print-aware alternating design (s1) is 5 gelatin coats (0.52 / 0.70 / 0.48 / 0.48 / 3.83 mm) with:
- 26 gelatin pockets (r 0.30 mm, 3.8 mm deep) holding 46% of the lime;
- 18 undosed isomalt channels (r 0.22 mm, to 2.24 mm depth); isomalt erodes fast after the bite, so they shorten the path towards the pockets, which give the late lime pulse at about 40 s;
- 7 inks, 20 layers and 88 tool changes; about 28 min per hemisphere at 10 mm/s.

As built at dx 0.05 it scores 0.0163, against the 0.0161 it was optimised for (gap 0.0003). Burst s0 scores 0.0224 against 0.0207 (gap 0.0018).

The export and as-built pipeline is exact: re-simulating at the optimiser's dx 0.1 reproduces the loss to 1e-9 (`c/alternating_s0_pa_dx0.1check_w0.4_z0.3`). The remaining gaps (up to 0.006 for alternating s0) are solver resolution, not fabrication: the optimiser partly exploits the dx 0.1 discretisation of features that are one print cell wide. The next print-aware runs should optimise at dx 0.05.

**Practical flag:** the pocket ink needs 242 mg lime per g gelatin (24% w/w), well above the E7 recipes. Either more pockets per capsule or a lower total lime dose would be needed before printing.

For the robust concentric designs (E31a), `fabricate.shells_recipe` applies unchanged: they are 5-coat recipes in the same format as E7.

## 6. Figures and animations

- `figs/e31_robust.png`:
  - (a) held-out expected loss (bars), nominal (o) and brittle-only (-) per target and design. Orange = the design trained on brittle-only cracks: crack-immune under its own model (bar mark = its nominal), the worst design under blind cracks;
  - (b) mean loss vs number of cracks (exact grey, robust red);
  - (c) per-eater expected loss over 64 eaters (log scale).

  The exact optima's loss grows about 0.05 per crack; the robust designs' loss grows about half as fast. The eater spread dwarfs both.
- `figs/e31_robust_curves.png`: burst (top) and alternating (bottom) mouth-air curves for no crack and held-out scenarios #1, #17 and #29 (1-3 cracks). Dashed = exact optimum, solid = robust design, shaded = target. With 2 cracks, the exact burst design's lavender starts at 3 s and peaks early, while the robust design's stays on its plateau. In alternating, the exact design's second lime pulse disappears into a smear, while the robust design keeps the lavender pulse in place.
- `figs/e31_3d.png`: nominal loss per target for the exact K5 and K <= 8 optima, the fine-grid 3D designs, and the print-aware designs (triangles); the burst lime f2 against the E17 bound.
- `figs/e31_fab_alternating_s1_w0.4_z0.3_f1_w0.4_z0.3.png` and `figs/e31_fab_burst_then_sustain_s0_w0.4_z0.3_f1_w0.4_z0.3.png`: five printed layers of one hemisphere from the equator (layer 1) to the pole (colour = ink, i.e. material + dose region; the alternating pockets are the single brown cells), with the curves as optimised and as built at dx 0.05. They overlap: the printed design is the simulated design.
- `figs/e31_fab_alternating_s1_w0.4_z0.3.png`: the H10 failure for contrast. The fine-grid 3D design sliced at 0.4 x 0.3 mm: its as-built curves miss the target (0.0145 to 0.066).
- `anim/e31_robust_burst_then_sustain.gif` and `anim/e31_robust_alternating.gif`:
  - the exact optimum (top) and the robust design (bottom), both cracked by the SAME held-out 2-crack scenario (#17);
  - two orthogonal sections erode over 60 s, coloured by material with aroma-dosed regions tinted;
  - the curves draw themselves, cracked (solid) and uncracked (dashed).
- `anim/e31_3d_alternating.gif`: the print-aware 3D alternating design (s1: 26 gelatin pockets plus 18 isomalt channels) eroding in two sections (geometry drawn unquantised at dx 0.1), with its curves against the exact K5 concentric curves.

## 7. Runtime and limits

- Runtime:
  - one 3D solve (11 scenarios, dx 0.2, full domain): about 0.7 s on one GPU;
  - E31a CMA-ES (1500 evaluations): about 25 min;
  - E31b (3000 evaluations at dx 0.1, octant): 6-8 min; print-aware: 5-8 min;
  - evaluation with eaters: about 2 min per design.
- Total about 6 GPU-hours on two GPUs.
- Limits:
  - the crack-count distribution is an assumption;
  - cracks are planes opened instantly at 3 s, with no fragment separation, saliva penetration or later cracks;
  - the 3D space has one pocket set and one channel set;
  - printed lines are idealised (no bead overlap or bleed between inks);
  - the K8 printed comparison was run only for seed 0.

## 8. Next steps

1. Fracture data: a three-point bend or incisor test on printed isomalt, gelatin and cocoa-butter coupons, to replace the assumed P(n) and to decide between blind and brittle cracks. This decides which robust design to print.
2. Robust to cracks *and* eaters: one objective over (eater x crack) samples (H6 shows these are different uncertainties).
3. Print a K8 concentric capsule and the print-aware 3D alternating capsule, as a measured comparison of what 3D buys.

---

## Ready-to-paste text for EXPERIMENTS.md

## E31. 3D design: fracture-robust coats, non-axisymmetric features, printed capsule (`e31_*.py`; note `runs/v2/E31_3D_NOTE.md`)

**Question.** E24/E29 showed that a bite cracking the capsule moves the inner aroma by 7-14 s. Three questions follow:
- (a) can coats be designed to expect cracks?
- (b) do printable non-axisymmetric features beat the best exact concentric design?
- (c) does the printed object reproduce the simulation?

Hypotheses and thresholds are in `runs/v2/e31/PREREG.md`, written before any run, with an addendum before the print-aware runs.

**Setup.**
- 3D voxel solver (`e31_core.py`, the E24 physics) with planar cracks at t_bite (full or partial depth; blind or brittle-only) and an exact multi-scenario dose QP.
- Crack distribution: P(0..3 cracks) = .25/.35/.25/.15 (assumed); isotropic; offset up to 0.5 R; half partial with depth U(1, 4) mm (first-bite cracks start at the indentation: Agrawal & Lucas 2003; brittle-only from the toughness/modulus argument: Agrawal et al. 1997).
- Robust designs: CMA-ES over 5 coats with the expected-loss QP over 10 training cracks + nominal. Evaluation on 40 held-out cracks and on 64 fresh eaters.
- Baselines: exact concentric optima (`shell_exact`/`exact_bl`, E30, K5, t_min 0.3).

**Results.**
- *Fracture* (dx 0.1, held-out):
  - the exact optima degrade 3.4x (burst) and 3.6x (alternating) in expected loss (H1 pass);
  - re-dosing alone gains 2-15% (H2 FAIL);
  - robust coats cut the expected loss to 0.67x (burst) and 0.58x (alternating), and to 0.34x for lavender_first, with no train/held-out gap (H4 pass);
  - but the nominal loss rises by 0.010-0.014, so H3 fails on its nominal clause;
  - mechanism: the late aroma moves into thick, slow layers so a crack face exposes little of it.
- *Brittle-only cracks*: the best design is simply "no isomalt" (crack-immune, 0.45x for burst). The two fracture models call for opposite designs, so a fracture measurement must decide.
- *Eaters*: across 64 eaters the benefit is not significant for burst (p 0.5-0.8); it is for one alternating seed (p 8e-5) (H6 FAIL). Eater variability (about 0.1) exceeds the crack effect (about 0.05).
- *3D features* (pocket and channel sets, min feature 0.3 mm): on a fine grid they match but do not beat the best concentric design with up to 8 coats (alternating 0.0145 vs 0.0144; H7 FAIL, as predicted). They add nothing under fracture (H8 FAIL). Burst lime f2 stays at 45.6-46.5, under the E17 bound (H9 pass).
- *Printing*:
  - a fine-grid 3D design exported at 0.4 x 0.3 mm loses +0.052 (H10 FAIL);
  - optimising the as-printed voxels fixes this; the export reproduces the optimiser bit-exactly at the same dx, and within 0.0003-0.006 at dx 0.05;
  - printed 3D beats printed K5 by 12-32% (H11b pass), but against a printed K8 concentric design the gain is -15% to +4.5% depending on solver resolution, i.e. unresolved.
  - G-code and ink tables: `runs/v2/e31/c/`.

**Conclusion.**
- Fracture robustness comes from geometry, not doses, and it costs nominal accuracy.
- 3D features are a way to add dose regions, not a new mechanism.
- What gets printed must be optimised as printed.

Figures `figs/e31_robust.png`, `e31_robust_curves.png`, `e31_3d.png`, `e31_fab_*.png`; animations `anim/e31_robust_{burst_then_sustain,alternating}.gif`, `anim/e31_3d_alternating.gif`.

## 2-3 sentences for the page

A bite that cracks the capsule ruins the best concentric designs: the expected loss triples, because the crack exposes the inner aroma at 3 s. Designing for an assumed distribution of cracks recovers 30-65% of that loss by moving the late aroma into thick, slow layers, but it costs nominal accuracy, and the right design depends on which materials actually crack. In 3D, printable pockets and channels only act as extra dose regions: they match but do not beat a concentric capsule with more coats. Any 3D design must be optimised as the printer will build it, since a fine-grid design loses most of its accuracy when sliced at 0.4 mm.
