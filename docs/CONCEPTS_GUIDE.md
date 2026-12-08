# Programming Aroma in Time: a concepts guide

*MIT 6.4420 Computational Design & Fabrication, Fall 2026. Sol Choi & Pablo Blasco.*

This guide is for readers who have never done simulation, optimization or food science. It explains the ideas behind the code in `fab/sim/`, with a small worked number for most of them. Where the course taught an idea, the lecture is named (L6 = Lecture 6, and so on). Example results are taken from `fab/sim/EXPERIMENTS.md` (experiments E0 to E8) and `fab/docs/RELATED_PHARMA.md`; the full tables and caveats are there.

---

## 1. The big picture

1. While you chew, most of what you call "flavor" is actually aroma reaching your nose from inside your mouth, and it changes over the 30–60 s of chewing.
2. We want to *choose* when two aromas, lime and lavender, reach the mouth air. For example: "lime at about 7 s, lavender at about 24 s".
3. The carrier is a ~12 mm edible capsule made of three materials that dissolve at very different speeds: **isomalt** (a sugar glass, like a hard candy), **gelatin** (like a gummy) and **cocoa butter** (a fat, like chocolate).
4. A computer program decides which material and which aroma go where inside the capsule, so that the capsule releases the aromas on the schedule we chose. This is **inverse design** (L9): we start from the behavior we want and work back to the object.
5. The output is a fabrication plan (a coating recipe, or G-code for a printer), and two independent simulators check the final designs.

```
 aroma score (DSL)        "lime = pulse(7s, 1.5s); lavender = pulse(24s, 3s)"      scores.py
        |  compile
        v
 target curves            mouth-air concentration wanted for each aroma            optimize.target_curves
        |
        v
 +--------------+   loss (+ gradient)  +-------------+
 |  simulator   | <------------------> |  optimizer  |   (thousands of times)      aroma_sim.py, bench.py,
 +--------------+                      +-------------+                             bilevel.py
        |  best design
        v
 capsule map              material + aroma in every shell / bead / voxel           designspaces.py
        |  snap to one choice per region
        v
 fabrication plan         coating recipe (moulded core + coats) or ring G-code     fabricate.py
        |
        v
 independent checks       eikonal solver, cellular automaton + gel diffusion,       check_independent.py, indep/
                          sampled uncertain parameters, f2 metric                  robust.py, common.py
```

---

## 2. Why the timing has to come from dissolving

Aroma could reach the mouth in two ways. It can **leak**, diffusing through the material while that material is still solid, or it can be **set free**, released when the material around it dissolves. Which of the two is fast enough?

For diffusion, the rule of thumb is **t ≈ L²/D**. Here *L* is the distance the molecule has to travel and *D* is the diffusion coefficient, which measures how quickly molecules wander through a material.

**Worked example.** Take a gelatin layer *L* = 0.5 mm = 5×10⁻⁴ m thick. For an aroma in hydrated gelatin, *D* ≈ 5×10⁻¹⁰ m²/s (`PARAMS.md`).

  t ≈ (5×10⁻⁴)² / 5×10⁻¹⁰ = 2.5×10⁻⁷ / 5×10⁻¹⁰ = **500 s ≈ 8 minutes.**

A chew lasts about 60 s, so leaking through a layer is far too slow to set the schedule. Diffusion through glassy isomalt or solid fat is slower still. The timing therefore has to come from **the dissolving front reaching the aroma**, helped along by the bite. This is why the main simulator leaves diffusion out (its optional surface `leak` is off by default).

"Too slow to set the schedule" is not the same as "zero". The independent cellular-automaton check (section 4) puts gel diffusion back in. We first read E8 as "diffusion raises the loss by 0.01–0.02", but that was wrong. Switching diffusion off inside that solver changes its losses by at most 0.004 (E14). The difference came from the cellular automaton's erosion front, which runs 10–15% faster than the exact answer for a dissolving sphere. Diffusion really is too slow to matter here.

---

## 3. The forward simulator (`fab/sim/aroma_sim.py`)

A **forward simulator** answers "given this capsule, what happens?". The optimizer asks it that question thousands of times.

### 3.1 The capsule as a grid

The capsule is round and symmetric around its vertical axis. That means a 2D slice through the axis is enough to describe it: *r* is the distance from the axis and *z* is the height. Spinning the slice around the axis gives back the full 3D capsule; this is called **axisymmetric**. The slice is cut into square cells (0.1 mm by default, so 60 cells across the radius *R* = 6 mm, plus a thin margin of saliva; the optimization runs use a coarser 0.15 mm grid to save time). Each cell stores how much of it is still solid (from 1 = solid to 0 = dissolved), which material it is made of, and how much lime and lavender it carries.

### 3.2 Dissolving as a moving surface

Saliva dissolves the capsule from the outside inward. The surface moves inward at the local material speed *v*. Two everyday pictures help:

- **A jawbreaker in water.** The outside erodes first. A soft patch erodes fast and a hard patch slowly.
- **A wildfire spreading over mixed terrain.** It races through dry grass and crawls over rock. If a rock lies in the way, the fire goes around it.

The simulator steps through time like a film, a small time step at a time (explicit time stepping, 0.02–0.05 s per step). At each step it shaves solid off every cell that touches saliva, by an amount proportional to the speed of that cell's material. In equation form this is the **level-set erosion equation**, **dφ/dt = −v |∇φ|**: φ is the solid fraction, and |∇φ| is large only at the surface, so only the surface moves. The gradient |∇φ| is measured with a **Godunov upwind scheme**, which means "look only at the side the front is coming from". This keeps a flat front moving at exactly speed *v* and keeps curved fronts from smearing.

### 3.3 Chewing as a speed switch

At the **first bite** (*t*_bite = 3 s), each material switches to its own chewing speed. Brittle isomalt shatters, cocoa butter smears and melts, and elastic gelatin barely changes. In the code the switch is a smooth S-shaped curve (a sigmoid 0.25 s wide) rather than a sudden jump, so gradients can pass through it. The values are in `literature_config()`; `fab/sim/PARAMS.md` gives the source and the uncertainty range of each one.

| material | speed before bite | chewing factor | speed after bite |
|---|---|---|---|
| isomalt | 5 µm/s = 0.005 mm/s (range 2.5–10) | ×10 (×4–×20, least certain: no direct measurement) | 0.05 mm/s |
| gelatin | 80 µm/s (range 50–150) | ×1.25 (×1–×2) | 0.10 mm/s |
| cocoa butter | 15 µm/s (range 8–30) | ×2.5 (×1.5–×4) | 0.0375 mm/s |

**Worked example: a 1 mm gelatin shell.** In the first 3 s the front moves 3 × 0.08 = 0.24 mm. The remaining 0.76 mm at 0.10 mm/s takes 7.6 s. The front therefore reaches 1 mm depth at about **10.6 s**. A 0.5 mm isomalt shell reaches its inner edge at about 3 + (0.5 − 0.015)/0.05 ≈ **12.7 s**. Notice that isomalt moves only 0.015 mm before the bite: for the first 3 s it is almost frozen.

### 3.4 From dissolving to what you smell: the bathtub

1. **Release.** Aroma is stored inside the solid. When a bit of solid dissolves, the aroma inside that bit is set free at the same moment. Nothing is created or lost.
2. **Fat holds aroma back (κ, "kappa").** Only part of the released aroma reaches the mouth air. Lime's main molecule, limonene, is very fat-loving (log K_ow 4.57), so cocoa butter passes on only about 20% of it (κ = 0.20). Linalool from lavender is less fat-loving (log K_ow 2.97), so cocoa butter passes on about 67% (κ = 0.67). Isomalt and gelatin pass on 100%.
3. **Washout (the bathtub).** Picture mouth air as a bathtub. Released aroma is the tap, and breathing and swallowing are the drain. The level *C* obeys **dC/dt = −λ C + release / V_mouth**, with clearance λ = 0.2 per second (a time constant of 1/λ = 5 s). If the tap stops, the level falls to about 37% after 5 s and to about 5% after 15 s. This curve *C(t)* is the mouth-air concentration, the thing your nose would sense.

The simulator outputs, for each aroma, the cumulative amount released *M(t)* and the mouth-air concentration *C(t)*. Both aromas always have the same total mass, so a design cannot "cheat" by adding more aroma.

### 3.5 What "differentiable" means and why it helps

A simulator is **differentiable** if it can report not only "the loss is 0.03" but also "nudging this cell toward gelatin would lower the loss by this much". That second answer is the **gradient**: a long list with one slope for every design variable. The code is written in JAX, which works out gradients automatically. Measured on one GPU (E0), a forward run takes 11 ms and a forward+backward (gradient) run 63 ms, so **one gradient costs about 5.8 forward runs**, however many variables there are. Without gradients you would need roughly one extra simulation per variable, and a voxel design has tens of thousands of variables (L9, L21).

To get gradients, the materials are made **soft**: each cell holds *probabilities*, for example 70% gelatin and 30% isomalt, and speeds are mixed in proportion (section 5).

Gradients have a limit that turned out to matter a lot here: they tell you how to nudge, not how to *jump*. Switching a region from isomalt to gelatin is a jump, and gradients are poor at it (section 7).

---

## 4. Verification vs. validation, and the sim-to-real gap

L6 separates two questions:

- **Verification:** *did we solve our equations correctly?* This is a question about the code.
- **Validation:** *are our equations right for reality?* This is a question about the physics, and only experiments can answer it.

The verification tests are in `fab/sim/test_aroma_sim.py` and `fab/sim/test_optimize.py` (6 tests, all passing after the v2 changes, E0):

| check | idea | why it convinces |
|---|---|---|
| **Volume** | The grid's sphere has the volume of a real 3 mm sphere, within 1%. | The geometry is right. |
| **Exact shrinking sphere** | For a one-material sphere with no bite, the released fraction is known on paper: 1 − (1 − vt/R)³. Compare. | A pencil calculation catches basic bugs. |
| **Mass conservation** | Released aroma plus aroma still in the solid must equal what was loaded, to 10⁻⁹. | Nothing is created or lost. |
| **Time-step convergence** | Halve the time step; onset times must move by less than 0.5 s. | The answer comes from the physics, not from the step size. |
| **Gradient check** | Compare the automatic gradient with a "nudge it and see" estimate, (L(x+ε) − L(x−ε)) / 2ε, at the cells that matter. | Wrong gradients would mislead the optimizer without any warning. |

One lesson from E0: gradient checks must run in double precision (float64). In single precision the "nudge it and see" estimate is dominated by round-off.

**Independent solvers: a second and third opinion** (`fab/sim/check_independent.py`, folder `fab/sim/indep/`). No optimizer ever sees these, and they share no code with `aroma_sim.py`:

- **The eikonal solver** (`indep/eikonal.py`) computes *the same physics in a different way*. Instead of stepping through time, it computes for every cell one number, the **arrival time T(x)**: the moment the dissolving front first reaches point *x*. The equation is the **eikonal equation**, **v·|∇T| = 1**: moving a small distance *d* deeper costs *d / v* seconds (1/*v* is called the **slowness**). T is the fastest route in from the surface measured in time, not distance, which is exactly how the wildfire behaves. The code finds it like a shortest-path search on a map, with 16 neighbours per cell (including "knight moves") so fronts can bend smoothly, and with the speeds switched at the bite. This is the formulation of *Shape from Release* (Panetta et al., SIGGRAPH Asia 2022), our closest numerical relative. Here it is only a check: another way to compute the same thing, so we are not fooled by our own solver.
- **The cellular automaton with gel diffusion** (`indep/hifi_ca.py`) erodes cells one by one with explicit time steps, like pharma voxel-erosion models, and adds physics the design model leaves out: aroma **diffusion** inside hydrated gelatin, leaking ahead of the front, and optional random cell-to-cell variation in speed.

If an optimized design only worked in the simulator it was optimized against, it would have found a loophole, and these checks would expose it. In E8 (first four sequential designs) the main simulator gave losses of 0.025–0.027, the eikonal solver 0.022–0.024 (agreement: same physics, different numerics), and the cellular automaton 0.032–0.044. That last gap is the automaton's own error, not physics: its front moves 10–15% too fast when tested against the exact sphere solution (E14). A check solver has to be checked too.

**The sim-to-real gap** (L18) is the difference between what any simulator predicts and what a real capsule does in a real mouth. Speeds measured on other foods, the chewing factors, saliva flow and human variation all contribute. Verification can make it smaller but never remove it. Only lab measurements can measure it: a chewing or retronasal-aroma simulator with PTR-MS or GC-MS, then in-nose measurements on eaters (`RELATED_PHARMA.md`, "In-vitro validation route").

---

## 5. Design representations and the fabricability ladder (`fab/sim/designspaces.py`, `fab/sim/optimize.py`)

A **design representation** is the list of numbers the optimizer is allowed to change, together with the rule that turns those numbers into a capsule (L3). More freedom gives lower loss on paper but is harder to build. We use four steps, from most free to most buildable:

```
 freedom  ^   voxel    one choice per grid cell, blurred by a 0.45 mm filter   -> not directly buildable
          |   bead     one choice per printed bead ring, 0.8 x 0.4 mm         -> multi-nozzle printer
          |   shells   K concentric shells, each at least t_min thick         -> panning / dip coating / moulds
          |   4-layer  the checkpoint's hand-chosen structure (baselines.py)  -> hand-made
 buildable v
```

**Voxels: softmax, filter and sharpness.** Each cell has its own "scores" (logits) for the three materials and for three aroma classes (none, lime, lavender). A **softmax** turns scores into probabilities. Left alone, the optimizer produces salt-and-pepper patterns that nobody can build, so a **density filter** first blurs the scores over a 0.45 mm radius; neighbouring cells then tend to agree, which sets a rough **minimum feature size** (L21). The softmax has a **sharpness** β: when β is low the probabilities are mushy (for example 40/35/25), when β is high they snap toward 100/0/0. A cell that stays mushy is **gray**: it describes a material that does not exist. At the end, `binarize()` (or `designspaces.hard()`) snaps every cell to its most likely choice. The **hard** design is the one that counts, because it is the one you would build.

**Printable bead grid.** A food 3D printer lays down beads about one nozzle wide (0.8 mm) and one layer high (0.4 mm). The bead representation has one choice per bead ring, copied to all the cells inside it, so nothing smaller than the printer can make ever appears, *by construction*.

**Concentric shells.** K nested layers with free thicknesses, each at least *t*_min thick (0.5 mm by default), one material per shell, and an aroma amount per shell. Confectioners make this structure with **panning** (tumbling centers in a rotating drum while adding coats of roughly 10–50 µm), **dip coating** or two-part moulds. *t*_min stands for the process: about 0.1 mm for panning, 0.3 mm for dip coating, 0.8 mm for extrusion printing, 1.2 mm for moulding (`e4_resolution.py`). For gradient-free search, a shell design is flattened into a vector of numbers between 0 and 1 (`vec_to_shells`).

**4-layer.** The checkpoint's hand-chosen structure (lavender core, barrier, lime layer, outer shell), used by the checkpoint baselines in `baselines.py`.

**The price of fabricability.** Optimize the same target with ever-coarser processes and record the best loss each time. The increase is what buildability costs, measured instead of guessed. In E4 (`e4_resolution.py`) **the loss roughly doubled per process step**: for the sequential target, 0.015 at panning resolution (0.1–0.2 mm), 0.025 at dip coating (0.3 mm), 0.033 at 0.5 mm, 0.058 at printing (0.8 mm) and 0.084 at moulding (1.2 mm). Below 0.2 mm nothing more was gained. Whether *more* freedom than shells helps (bead grid and free voxels, warm-started from the best shell design) is tested by `e2_ladder.py` (E2): a printable 0.8 mm bead grid refined from the best shells improves every target (burst 0.047 to 0.030), while the same optimiser started from random layers stays about 10x worse. Snapping a soft design to a buildable one can also collapse it, worst for free voxels.

---

## 6. Temporal resolution: how sharp can an aroma "note" be?

A layer of thickness ℓ that erodes at speed *v* releases its aroma over **Δt = ℓ / v** seconds. That is the shortest burst one layer can produce. It works like a pixel, but in time instead of space. If the release is spread evenly over Δt, its standard deviation is **Δt/√12**, a rule from statistics for a uniform spread.

**Worked examples.** After the bite, 0.5 mm of gelatin releases over 0.5/0.10 = **5 s**, and 0.5 mm of isomalt over 0.5/0.05 = **10 s** (E4). A printed layer of 0.4 mm at 50 µm/s gives Δt = 8 s, with standard deviation 8/√12 ≈ **2.3 s**. The score `lime = pulse(7s, 1.5s)` asks for a burst with a 1.5 s standard deviation. That is sharper than one printed layer can produce, so the score validator warns about it (section 10). A 50 µm panned coat at the same speed gives Δt = 1 s, standard deviation ≈ 0.29 s.

This rule explains E4. Thin coats can "play" sharper notes, so the loss doubles at each coarser process. The burst target never passed the f2 similarity test (section 9) at any resolution: its sharp lime burst is harder than any coat can make. **Printers win on spatial freedom, and coating wins on temporal sharpness.**

---

## 7. Optimization methods in plain words (`optimize.py`, `bilevel.py`, `bench.py`)

### 7.1 The loss function

The **loss** (`optimize.curve_loss`) is a single number that says how far a design's mouth-air curves are from the target; lower is better. It adds two parts for each aroma:

- **Cumulative part:** the average squared gap between the running totals (design vs. target), divided by the target's total. This part is useful because it still gives a slope when the design curve and the target curve do not overlap at all, for example when the aroma comes far too early.
- **Pointwise part (weight 0.5):** the average squared gap between the curves themselves, divided by the target's peak. This part cares about the *shape* of what you smell.

The target curves are scaled so that their area is what the loaded aroma can actually deliver: the curve sets *when*, the amount sets *how much*.

**Worked example.** If the running total is wrong by 10% of the total at every time point, the cumulative part is 0.1² = 0.01 for that aroma.

### 7.2 Gradient descent, Adam, and sharpness continuation

**Gradient descent** means repeatedly taking a small step downhill on the loss. **Adam** is a popular version that gives every variable its own automatic step size, as a hiker adjusts stride differently on steep and flat ground.

**Topology optimization** (TO, L21) means letting the optimizer decide the material at every point, holes and islands included, instead of only tuning a few sizes. The checkpoint's method (`optimize.optimize`) runs Adam on the voxel scores for 200 steps from 3 starts, with **β continuation**: the softmax sharpness starts at β = 1 (mushy, smooth, easy to improve) and grows geometrically to β = 8 (nearly crisp). It works like annealing metal: the design settles while soft and is then "frozen" into clear choices.

### 7.3 Local minima and multiple seeds

The loss landscape has many valleys. Gradient descent rolls into the nearest one, a **local minimum**, which may not be the deepest. The usual remedy is to start from several random initial designs (**seeds**) and report the spread of results, not just the luckiest run.

With literature physics this problem became severe. In E1 the checkpoint's voxel optimizer **lost to a hand-designed coated particle on all 4 targets** (for example 0.254 vs 0.120 on sequential). Before the bite only gelatin moves fast and isomalt barely moves (5 µm/s), so most of the landscape is flat, and gradients cannot switch a region's material.

### 7.4 The bilevel trick (`fab/sim/bilevel.py`)

Material and aroma placement depend on each other, which makes the joint problem bumpy. We split it into two levels:

- **Inner level (exact).** Fix the materials. Then every shell's dissolving history is fixed too, and aroma simply leaves with the solid. So the mouth-air concentration is **linear** in the aroma mass put in each shell: a weighted sum of fixed per-shell response curves. The loss is a squared gap, so it is a **convex** quadratic in those masses. "Convex" means the landscape has a single valley and no false bottoms, so "go downhill" always ends at the true best answer. The masses must be non-negative and add up to the fixed amount (a **simplex**), which is also convex. We solve this exactly with an accelerated projected-gradient method (**FISTA**, with a projection back onto the simplex after each step). It also allows *graded* loading: one shell may carry some lime and some lavender at chosen strengths, like inks of different concentration. This per-shell linear model agrees with the full simulator to about 8% (E3).
- **Outer level.** Choose shell thicknesses and materials. Two options:
  - **CMA-ES** (`cmaes_bl` in `bench.py`): a gradient-free search over thicknesses and materials, where every candidate's aroma is placed by the exact inner solve. About 1 ms per design, batched on the GPU.
  - **Gradients** (`optimize_shells_bilevel`): Adam on thicknesses and material scores, using the **envelope theorem**. In one sentence: when the inner problem is already at its optimum, small changes to that optimum do not change the loss to first order, so the outer gradient can be computed *as if the aroma placement were frozen* (the `stop_gradient` in the code).

The first gradient version (E2-pre) reached 0.120, while random search over 6 shells reached 0.058 and CMA-ES 0.049. Material choice is discrete, and gradients cannot switch it. This gave the recipe we kept (L9): **global search for the discrete part, an exact convex solve for the aroma, gradients only for refinement.**

### 7.5 Gradient-free baselines (`fab/sim/bench.py`)

These methods treat the simulator as a black box: "design in, loss out". They run on the 6-shell vector (41 numbers) and always score the snapped design.

- **Random search.** Try many random designs and keep the best. This is the honest floor.
- **CMA-ES.** It keeps a cloud of candidate designs and repeatedly moves and reshapes the cloud toward the better ones, like a search party that spreads wider or closer depending on what they find (L9 "population methods"). It restarts when it stalls.
- **Bayesian optimization (BO).** It fits a **Gaussian process**, a statistical model that predicts the loss *and how unsure it is* everywhere, to all the designs seen so far (we use BoTorch and model −log(loss)). It then picks the next 16 designs by **expected improvement**: how much better than the current best each design is likely to be, counting both "predicted good" and "unexplored".
- **Neural-network surrogate ensemble** (L8, L17). Five small neural networks, each trained on a different resampling of the data, predict the loss; where they disagree, the region is unfamiliar. **Trust guards** keep the search honest: candidates are scored by *mean + disagreement* (penalizing uncertain regions), the search starts from the current best designs, and every proposed design is **re-run in the real simulator** before it counts.
- **LLM-proposed starting designs** (`llm_zero_shot.py`, `llm_round2.py`). A language model suggests designs ("fat outer shell, gelatin lime layer...") from a text description. They are scored as-is and also used as warm starts for CMA-ES or BO. As L9 puts it: "gradient-free search finds where to start; gradients finish the job."
- **Voxel topology optimization**: the checkpoint's method, run at the same budget.

### 7.6 Fair comparisons: matched budget and several seeds

The checkpoint comparison was unequal: topology optimization used about 600 gradient steps, while the baselines used at most 72 runs with one seed. E3 fixes this:

- **Matched budget**, counted in **forward-simulation equivalents (FSE)**. One black-box evaluation costs 1 FSE; one gradient step costs 5.8 FSE (section 3.5). **Example:** the checkpoint method's 3 starts × 200 steps × 5.8 ≈ **3500 FSE**, so every method gets 3500 evaluations.
- **5 seeds per method**, reported as a median and spread. One lucky run proves nothing.

Main findings of E3 (median of 5 seeds, design as built):
- The checkpoint voxel optimizer became the **worst** method, by a factor of 5–10 (e.g. 0.351 on sequential, vs 0.039 for plain CMA-ES).
- **Exact aroma placement matters more than the search algorithm.** Random search plus the exact inner solve (0.036 on sequential) beat CMA-ES, BO and the surrogate without it. `cmaes_bl` was best on all 4 targets (0.033 / 0.020 / 0.047 / 0.037).
- BO was the most sample-efficient black-box method, but its own model-fitting overhead was about 5000× the simulator cost here. It would win if each evaluation were a lab experiment.
- The surrogate did not beat plain CMA-ES: the 41-number landscape is too rugged for 5 networks trained on a few hundred points.
- LLM warm starts helped most where the model's physical intuition was right (lavender first: 0.026 vs 0.055). With feedback (round 2) it diagnosed fat retention correctly but could not do precise bookkeeping: an LLM is a good prior, and search does the refinement.

---

## 8. Robustness and uncertainty (`fab/sim/robust.py`)

The speeds come from papers on other foods. The ×10 chewing factor for isomalt is very uncertain, and people chew differently. A design that only works for exactly the nominal numbers is fragile.

- **Sampling the uncertain world.** `robust.py` draws the uncertain inputs (three sucking speeds, three chewing factors, fat retention for each aroma, clearance and bite time) **log-uniformly** over the ranges in `PARAMS.md`. "Log-uniform" means that ×0.5 and ×2 are equally likely, which suits quantities known only to within a factor.
- **Robust design** (L18: "what cannot be fitted: randomize it"; Kan et al. 2026 do this for drugs). Optimize the **average loss over a few sampled worlds** (8 training samples), then judge on **held-out** samples (64) that the optimizer never saw, just as you test a model on data it was not trained on. The aroma placement stays an exact convex problem, because an average of convex bowls is still a convex bowl.
- **QbD design space and f2 pass rate.** In pharmaceutical *Quality by Design*, the deliverable is not one recipe but a **design space**: the range of inputs within which the product is shown to meet its specification. Our version is the **f2 pass rate**: the fraction of sampled "eaters" for which both aromas pass the FDA similarity test (section 9).

**What E5 found (a mostly negative result, reported as such).** **Parameter uncertainty dominates design quality**: every design's held-out median loss was 2–5× its nominal loss (lavender first: 0.020 at nominal, 0.093 held-out median). The robust design traded nominal fit for a better worst-case tail (lower 90th percentile on all 4 targets), but its f2 pass rate got *worse* on 3 of 4 targets: averaging the loss flattens the curves, and f2 punishes a flat curve everywhere. The practical conclusion: until the speeds are measured, a better optimizer buys little.

**What came after E5 (E9-E15).** We tried to design for the pass rate itself. The f2 test has a neat
property: it passes when a single number X (the average squared miss of the cumulative curve, divided
by 99) is at most 1, and X is a convex bowl in the aroma doses, so even "risk-aware" dosing stays an
exact convex problem. It still did not help: on 256 fresh test eaters (E20), no single capsule passes for more than about
a quarter of them (2-23%), and aiming at the pass rate directly made things worse (E9, E20). The spread between eaters is simply too wide for one capsule. So the question became which
uncertainty to remove. A **sensitivity analysis** (E10: how much of the loss's variation each
parameter explains on its own) found one dominant knob, the gelatin dissolution speed. A **virtual lab**
(E11: hidden "true" parameters, simulated noisy measurements, redesign, test at the truth) showed that 4
measurements chosen by that ranking beat 4 random ones, significantly, and come close to measuring
everything. Finally, a **size chart** (E13): make 3-4 variants of the capsule for slow, medium and fast
dissolvers and pick one per person with a quick calibration; this cuts the typical miss by about a quarter.
Also sorting people by how fast their mouth clears the air (6 variants, E13b) mainly helps the worst-served
tenth. Pharma calls the region of conditions where a product meets its spec its **design space**. Drawing it
(E15: pass or fail over a grid of gelatin speed and clearance) shows each capsule works in a diagonal band:
a fast dissolver can be offset by fast clearance. The size charts more than double the band. Very slow
clearance stays out of reach, because the mouth itself then blurs the pulses.

---

## 9. Metrics (`fab/sim/common.py`)

All metrics are computed on the **hard** design, in the simulator *without* the design filter (the filter is part of the optimizer's model, not of the fabricated part; E3 found that leaving it on flattered graded designs, 0.025 vs 0.033 as built).

| metric | definition | worked example |
|---|---|---|
| **Loss** | section 7.1; the number the optimizer minimizes | 0.01 ≈ "10% off everywhere" in the cumulative part of one aroma |
| **Onset time** | first time C(t) reaches **10% of its own peak** | peak 0.08 → onset when C first hits 0.008 |
| **Overlap** | scale each aroma's curve to peak 1, add up the smaller of the two at each time, divide by the smaller curve's area; 0 = cleanly separated, 1 = identical | two curves sharing a quarter of their area → about 0.25 |
| **Peak ratio** | simulated peak divided by the target's peak; 1 is ideal, < 1 means the note is smeared out | 0.6 → the burst is too flat |
| **Released to air** | fraction of the target's delivered amount that actually reached mouth air | low for lime in cocoa butter (κ = 0.20) |
| **f2 similarity** | FDA dissolution test on cumulative % released, sampled every 5 s: f2 = 50·log₁₀(100 / √(1 + mean squared % difference)); **f2 ≥ 50 = "similar"** | a 10% gap at every point → mean square 100 → f2 = 50·log₁₀(100/√101) ≈ **49.9**: just at the threshold |

f2 is borrowed from pharma regulation. It gives the project a yardstick that pharma reviewers already recognize.

---

## 10. The aroma-score DSL (`fab/sim/scores.py`)

A **DSL** (domain-specific language, L14) is a tiny language for one job. Ours describes "what should the mouth smell, and when", written like a musical part:

```
score alternating   # lime, then lavender, then lime again
lime     = pulse(6s, 1.5s, 0.5) + pulse(40s, 3s, 0.5)
lavender = pulse(22s, 3s)
```

| primitive | meaning |
|---|---|
| `pulse(t, width[, w])` | a bell-shaped burst centered at t |
| `hold(t0, t1[, w])` | a steady release between t0 and t1 |
| `ramp(t0, t1[, w])` | a release that grows steadily from t0 to t1 |
| `decay(t0, tau[, w])` | starts at t0, then fades exponentially |

Parts combine with `+`, and the optional `w` sets their relative weight. The pipeline follows the lecture's phases: **parse → typed intermediate form with units → validate → compile** to target curves (`to_target_json` writes them into `targets/`).

**Why a language instead of hand-drawn curves?**
- **Checkable.** The validator rejects nonsense with a clear message: a time without a unit (`pulse(7, 1.5s)`), a missing aroma (both are required because their amounts are equal), a hold that ends before it starts, times outside 0–60 s, or a non-positive weight.
- **Writable by people and by LLMs.** A short, strict text format is easy for a language model to produce from "lime first, then lavender lingering", and the validator catches its mistakes.
- **Reusable.** Named scores (`sequential`, `lavender_first`, `burst_sustain`, `alternating`) form a benchmark library.

**The resolution validator.** `resolution(score, layer_mm, speed)` applies the rule from section 6: it warns when a feature is narrower than (layer / speed)/√12. For example, `pulse(7s, 1.5s)` with 0.4 mm layers at 50 µm/s triggers a warning (1.5 s < 2.3 s). The same pulse with 50 µm panned coats passes.

---

## 11. From design to kitchen (`fab/sim/fabricate.py`, `fab/sim/e6_pareto.py`)

"The loop closes when the design becomes a program a machine can run" (L10). `fabricate.py` writes two kinds of instructions:

- **Coating recipe** (`shells_recipe`): the shell design read inside-out, in the order you would make it: mould the core, then add each coat by panning (thin coats) or dip coating. Each step lists material, outer diameter, thickness, layer mass, aroma dose in mg and % w/w, and process notes (for example, cool molten isomalt to ~120–130 °C before adding aroma, because limonene boils at 176 °C).
- **Ring G-code** (`bead_gcode`): for a bead-grid design, a multi-tool printer program made of concentric circles, one tool per (material, aroma) ink, printed as two hemispheres flat side down and then joined. It reports tool changes, path length and an estimated print time.

**How many coats?** Each coat is one more manufacturing step, so the number of coats K is a cost, traded against fit (a two-objective problem, L22). In E6 (dip-coating resolution, 0.3 mm) the **knee is at 4–5 coats** for every target: beyond that, extra steps improve the loss by less than 0.01. Lavender first needs only 4. A 5-dip recipe is the recommended operating point.

---

## 12. Glossary

- **Adam:** gradient descent with a separate, self-tuning step size for each variable.
- **Arrival time T(x):** when the dissolving front first reaches point x; computed by the eikonal check solver.
- **Axisymmetric:** symmetric around an axis, so a 2D slice describes the whole 3D object.
- **Bayesian optimization (BO):** black-box search that fits an uncertainty-aware model and picks the most promising next tries.
- **β (beta), sharpness continuation:** how crisp the softmax choices are; raised slowly during optimization so soft choices become firm ones.
- **Bilevel optimization:** an optimization nested inside another; here aroma placement (inner, exact) sits inside material and thickness choice (outer).
- **Clearance λ (lambda):** how fast aroma is washed out of mouth air; 0.2 per second, a 5 s time constant.
- **CMA-ES:** an evolution-style search that moves and reshapes a cloud of candidates.
- **Convex:** a bowl-shaped problem with one valley, so going downhill always reaches the true best.
- **Density filter:** a blur applied to the design scores so that features have a minimum size.
- **Differentiable:** able to report how the output changes when each input is nudged (the gradient).
- **DSL:** a small language made for one task (here, aroma scores).
- **Eikonal equation:** v·|∇T| = 1; arrival time grows by distance ÷ speed along the fastest path. Used here as an independent check.
- **Envelope theorem:** at an inner optimum, the outer gradient can treat the inner solution as fixed.
- **Expected improvement:** how much better than the current best a candidate is likely to be.
- **f2:** the FDA similarity score for dissolution curves; ≥ 50 means similar (about ≤10% average difference).
- **FISTA:** an accelerated "step downhill, then project back onto the allowed set" method for convex problems.
- **FSE (forward-simulation equivalent):** the unit of compute used to match budgets; 1 gradient step = 5.8 FSE.
- **Gaussian process:** a statistical model that predicts a value and its uncertainty everywhere.
- **Godunov upwind scheme:** a way to measure the slope at a moving front by looking only at the side the front comes from.
- **Gradient:** the list of slopes of the loss with respect to every design variable.
- **Gray cell:** a cell with a mixed, non-physical material probability; it cannot be built.
- **Hard design:** every cell or shell snapped to a single material, the design you would actually build.
- **Held-out samples:** test cases the optimizer never saw, used to judge it honestly.
- **Isomalt / gelatin / cocoa butter:** sugar glass (slow, shatters when bitten) / gummy (fast) / fat (medium, holds back fat-loving aromas).
- **κ (kappa):** the fraction of released aroma that reaches mouth air from a given material.
- **Level-set erosion:** dφ/dt = −v|∇φ|, a surface moving inward at the local speed.
- **Local minimum:** a valley that is not the deepest one.
- **Log K_ow:** how much a molecule prefers fat to water; higher means more fat-loving.
- **Log-uniform sampling:** drawing values so that each factor of 2 up or down is equally likely.
- **Loss:** the single number measuring distance from the target (lower is better).
- **Onset time:** when the mouth-air concentration first reaches 10% of its peak.
- **Panning:** building up thin sugar or fat coats on centers in a rotating drum.
- **Price of fabricability:** how much the loss increases when the design must be buildable by a given process.
- **QbD design space:** the pharma idea of a proven range of inputs, not just one recipe.
- **Seed:** the random starting point of an optimization run.
- **Sim-to-real gap:** the difference between simulated and real-world behavior.
- **Simplex:** the set of non-negative amounts that add up to a fixed total.
- **Slowness:** 1/speed, in seconds per mm.
- **Softmax:** turns a list of scores into probabilities that add up to 1.
- **Surrogate:** a fast learned approximation of the simulator.
- **t_min:** the thinnest shell a process can make; stands for the process in E4.
- **Topology optimization:** optimizing material choice at every point of a design region.
- **Trust region / guard:** rules that stop a surrogate-guided search from leaving the area where the surrogate has data.
- **Verification / validation:** solving the equations right / solving the right equations.
- **Voxel:** a single cell of the design grid (0.1 mm, or 0.15 mm during optimization).

## Common misconceptions

- **"Lower loss means it will work in a real mouth."** No. Loss only measures agreement with *our model*. In E5 the uncertainty in the speeds alone made held-out losses 2–5× the nominal ones, larger than the gaps between the best methods.
- **"The optimizer's soft design is the answer."** Gray designs can't be built. Always report the **hard** design, scored without the design filter.
- **"More freedom always wins."** With literature physics the free voxel optimizer lost to a hand-designed coated particle (E1). A simple, buildable representation searched well beat a rich one searched badly.
- **"A better search algorithm is the key."** In E3, exact aroma placement mattered more: random search with the exact inner solve beat CMA-ES, BO and the surrogate without it.
- **"A surrogate found a great design."** A surrogate's optimum is often where the surrogate is *wrong*. It counts only after re-checking with the real simulator, as our loop does.
- **"Method A beat method B in one run."** Without a matched budget (FSE) and several seeds, this is anecdote, not evidence.
- **"Passing the independent checks means the physics is right."** It only shows the result does not depend on one solver's quirks. All solvers share the same literature speeds.
- **"A robust design is better on every measure."** In E5 it improved the worst cases but lowered the f2 pass rate on 3 of 4 targets. What you average and what you test must match.
- **"Thinner layers always help."** Below what the process can make (and, in E4, below about 0.2 mm), extra detail cannot be built or cannot be tasted. See the resolution rule.
- **"Aroma leaks out gradually through the layers."** On a 60 s timescale it barely leaks (L²/D ≈ minutes). Timing comes from dissolving and biting; diffusion changes the curves by less than 0.004 in loss (E14).
- **"Released means smelled."** Fat holds back lime strongly, and breathing washes aroma out within seconds. We model release into the mouth air, not human perception.

### Related work in one line each (details in `fab/docs/RELATED_PHARMA.md`)

- **PILL-CoDe** (Padhy et al. 2026): inverse design of pills with phase-field dissolution and neural fields; it names missing manufacturing constraints as a gap, which is what our ladder measures.
- **Shape from Release** (Panetta et al. 2022): arrival-time (eikonal) dissolution and topology optimization for drug release; our independent check solver uses its formulation.
- **Kan et al. 2026:** robust drug design under uncertainty, the model for our E5.
- **Sun & Soh 2015:** printing tablets with custom release profiles; "release rate = what the front crosses", the reason aroma placement is a linear problem.
- **Bussemer & Bodmeier 2003:** rupturable pulsatile coatings, where lag time is set by coat thickness and material (compare our lag = thickness / speed, with the bite as a trigger).
