# E33: a print kit for the capsules

**What it is.** Everything needed to build the four 5-coat exact recipes (`runs/v2/recipes_exact/{target}_K5.json`,
E29/E30 solver) from the inside out. One two-part spherical mould per coat, in two forms: food-safe silicone
from printed masters, or the mould printed directly. A coloured 4x cut-away teaching model per recipe. A build
sheet per recipe, with bill of materials, step order, quality checks and predicted release timing. Web assets
for the page. Display models of the E31b non-concentric designs are included as well (`runs/v2/e31/b/` existed;
they are printed, not cast).

Scripts (new): `sim/e33_predict.py` (timing and tolerances, about 10 min on 1 loaded core), `sim/e33_printkit.py`
(all meshes, sheets and web files, about 35 s), `sim/e33_figs.py` (figure and GIF). Run them from `fab/sim` with
the aroma env, in that order.

**Dependency note.** No mesh library was installed, so I pip-installed `manifold3d` 3.5.5 and `trimesh` 5.2.2 into
`/data/rbg/users/pblascof/envs/aroma` (took under a minute; nothing system-wide). manifold3d does the exact mesh
booleans, and its output is manifold by construction. trimesh is used for checks and GLB export. STL (binary) and
3MF are written with numpy and zipfile in our own code.

## Design choices, and why

- **One mould per coat, built inside out.** Stage 0 is the core sphere. Stage s casts coat s around the stage s-1
  part, in a cavity of that coat's outer diameter. This follows the "moulded core, then coats" route of
  `fabricate.shells_recipe` (E7) and LAB_PROTOCOL stage C.
- **Two halves with a flat parting plane, both printed flat back down with the parting face up.** The cavity is
  then a bowl, so no supports are needed. This is checked on every printed part: there is no face steeper than
  45 deg anywhere except on the bed. Walls are 3 mm, back 3 mm (the minimum asked for was 2 mm). Blocks are at
  least 22 mm wide, so they are easy to handle.
- **Half A** has two tapered registration pins (3 mm), a 0.8 mm needle hole on the axis, and 3 vertical standoffs.
- **Half B** has pin holes (+0.3 mm clearance for FDM), a sprue at the pole with a 35 deg funnel (no support needed
  on the bed side), an air vent at 0.6 r, and 3 standoffs that hold the part down. The sprue is never wider than
  half the cavity. Dots on the parting face count the stage.
- **Core centring.** The standoffs are vertical posts, so they print without support. Their tips touch the
  previous part's sphere at 0.55 r_core from the axis, which gives a 3-point cradle (unique, concentric seat).
  Those in B also stop a light core floating up in a denser melt: gelatin 1.25 in isomalt 1.45, or cocoa butter
  0.91 in gelatin. Where posts do not fit (core < 0.8 mm radius, or gap < 0.2 mm), the core is centred on a
  0.5-0.6 mm stainless pin through the needle hole instead.
- **Silicone path (recommended, food-safe).** Print a master plate per stage: a hemisphere of the cavity size on a
  base. It has blind holes that become silicone standoffs, plus bump and dimple keys placed so that the two
  silicone halves are identical and mate when one is flipped. Master B also carries the sprue and vent rods. A
  pouring frame (2.4 mm walls) goes with each plate. Cast the silicone (food-contact platinum cure, e.g. FDA
  21 CFR 177.2600 compliant, rated >= 150 C for isomalt) twice. A needle can be pushed straight through the
  silicone.
- **Direct-print path: test only.** Printed plastic is porous and scratches, so it is not food-safe for repeated
  contact. PLA (~60 C) and PETG (~80 C) also cannot take isomalt at 120-130 C.
- **Method per coat.** Thickness >= 1 mm: cast. 0.5-1 mm: cast in a resin or silicone mould, or dip. < 0.5 mm:
  dip-coat, and use the mould cavity as a go/no-go gauge. Cores < 3 mm across are drop-formed or cast in resin or
  silicone. These thresholds are [ASSUMPTION], based on E4's process table (0.3 mm = dip, ~1.2 mm = moulding).
  Result: most coats in these recipes are thin. Of the 16 coats around the cores, 4 are cast, 4 are "cast or dip" and 8 are dip.
  The moulds for the thin coats serve as gauges and finishing moulds.
- **Isomalt on a soft core.** Isomalt is poured at about 125 C; gelatin softens at ~33 C and cocoa butter at
  ~34 C [ASSUMPTION]. Each such stage is flagged with options: freeze the part and pour minimal melt, or cast two
  isomalt cups with the supplied plug (`*_isomalt_cup_plug.stl`) and join them around the part. Joining two
  hemispheres is the same idea as `fabricate.bead_gcode` (E7).
- **Display model.** Each coat is a separate half-shell body at 4x (48 mm). They are written as one coloured
  multi-body 3MF (basematerials plus components, imported as one multi-part object) and as one STL per coat. The
  colour shows the material (isomalt amber, gelatin rose, cocoa butter brown), tinted green for lime or purple for
  lavender, more strongly for a larger share of that aroma. All coats printed together are watertight and need no
  supports. Single shells printed alone would need support.
- **Volume-preserving tessellation.** Every sphere radius is scaled so that the faceted volume equals 4/3 pi r^3.
  The volume check therefore measures the mould, not the facets. Sphere facets are chosen so the sagitta is
  <= 0.02 mm.

## Assumptions (marked [ASSUMPTION] in the sheets)

1. **Shrinkage allowances (linear).**
   - Gelatin +0.3%: water density 0.9902 -> 0.99997 g/cm^3 from 45 C to 4 C; the gel is assumed to behave like
     water, with no syneresis.
   - Isomalt +0.3%: no clean coefficient found; assumed.
   - Cocoa butter +2.0%: Lovegren & Feuge 1965 (JAOCS, doi 10.1007/BF02540135) measured a maximum linear
     contraction of ~2% when cocoa butter is solidified at 16 C, nearly all of it within 30 min. Using the maximum
     may leave a shell around a rigid core slightly thick, or cracked.

   All three are smaller than FDM dimensional error (~0.1-0.2 mm). The sheet therefore asks you to cast a blank,
   measure it and rescale. Platinum silicone shrinkage < 0.1% is a typical datasheet value, not checked.
2. **Densities** are the E7 values (`fabricate.DENSITY`). A hydrated gelatin gel is nearer 1.05 than 1.25 g/cm^3,
   so gelatin masses are probably 15-20% high. The sheet asks for a blank gelatin sphere to be weighed first.
3. **Aroma** is 2 mg lime + 2 mg lavender per capsule (E7 convention), on a pure-compound basis. Doses are the
   recipe's per-coat shares. The concentration in mg per g of coat material is given for batch mixing.
4. **Temperatures** come from `fabricate.PROCESS` (E7). Set times are assumptions: gelatin >= 20 min at 4-10 C
   (the conduction time is ~4 min); isomalt 5-10 min at room temperature; cocoa butter >= 30 min at 15-18 C
   (Lovegren & Feuge).
5. **Method thresholds** and the drop-forming of the tiny cores (1.0 mm for sequential, 0.9 mm for burst).

## Checks (`runs/v2/printkit/checks.json`)

- **Meshes.** 154/154 are watertight, consistently wound, manifold (manifold3d status NoError), have positive
  volume, and have no overhang off the bed (max 0.0 mm^2). That is 150 STLs plus the 4 combined display models.
- **Cavity volume.** It is measured on the assembled meshes: block minus both halves, intersected with a sphere 1%
  larger. All 20 moulds are within 2% of the intended cavity sphere; the worst is -1.48%.
  - The negative part is the standoffs, which displace up to ~1.4% in small gaps. Without them the max error is
    0.31%.
  - The cavity is larger than the nominal coat sphere by exactly the allowance: about +0.9% in volume for gelatin
    and isomalt, +6.1% for cocoa butter.
- **Web assets.** Capsule GLBs are 55 KB, mould GLBs 49 KB and E31 GLBs 136-225 KB (all < 300 KB). They reload in
  trimesh, and so does the 3MF.

## Build tolerance and timing (`e33_predict.py`, `printkit/predictions.json`)

Method: each coat boundary was moved by +-delta, one at a time, with coat aroma masses fixed. The tolerance is the
largest delta that keeps both onsets within 1 s, which is half the protocol's +-2 s criterion.

- **Onsets.** Tolerances are +-0.025 to >= 0.3 mm. The tight ones are the boundaries next to the inner aroma coat:
  sequential coat 2/3 is +-0.025 mm, burst coat 2/3 is +-0.025 mm. The timer coat's inner boundary is tolerant
  (>= 0.3 mm).
- **f2 is much more sensitive.** On most boundaries, 25-50 µm already costs 5 f2 points (e.g. sequential: outer
  radius +-0.05 mm costs up to 5.9 points). Dip coating or casting is unlikely to hold that. **Expect measured f2 to fall
  below the design value even when the onsets are on target.** This is a new finding: E4 priced the minimum coat
  thickness, not build error.
- **Timing (nominal).** The sheets give, as predicted onset / peak per aroma:
  - sequential: lime 1.0 / 4 s, lavender 12.7 / 20 s;
  - lavender first: lime 14.3 / 26 s, lavender 1.0 / 5 s;
  - burst: lime 1.0 / 4 s, lavender 13.6 / 26 s;
  - alternating: lime 1.0 / 6 s, lavender 16.5 / 21 s.
- **Timing (fresh eaters).** The sheets also give the p10/p50/p90 over the 256 E20 fresh eaters, and the share
  passing both f2: 16-23%.
- **Sequential vs lab_predictions_exact.** The sequential sheet also quotes `e30/lab_predictions_exact.json`, which
  used 128 eaters: lavender onset 8.2/12.3/19.8 s. With 256 eaters the p90 is wider (26.8 s); the p10 and median
  are close.

## Files

- `sim/e33_predict.py`, `sim/e33_printkit.py`, `sim/e33_figs.py`
- `runs/v2/printkit/README.md` (index), `checks.json`, `predictions.json`, `{target}_kit.zip` (~460 KB each: the whole
  kit for one recipe)
- `runs/v2/printkit/{target}/`:
  - `BUILD.md`, `recipe.json`;
  - `direct/stage{k}_{material}_D{dia}_half_A.stl` and `_half_B.stl` (and `_isomalt_cup_plug.stl`);
  - `silicone/..._master_A.stl`, `_master_B.stl`, `_frame.stl`;
  - `model/coat{n}_..._x4_half.stl` and `{target}_cutaway_x4.3mf`
- `runs/v2/printkit/e31/{target}/`: E31b display models (STL per body, 3MF) and `BUILD.md` (region volumes, masses,
  doses)
- `runs/v2/printkit/web/`:
  - per recipe: `{target}.json` (coat geometry, materials, colours, predictions, GitHub download links),
    `{target}_capsule.glb` (quarter cut-away, 1x, mm) and `{target}_mould_outer.glb` (open final-coat mould);
  - for the E31 designs: `{target}_e31.json` and `{target}_e31_capsule.glb`;
  - `index.json`
- `runs/v2/figs/e33_printkit.png`, `runs/v2/anim/e33_build.gif`

The download links in the web JSON point to `github.com/solthe/fab-design-aroma-capsules`, branch `sim-v2`, under
`sim/runs/v2/printkit/`. They work once these files are committed and pushed (nothing has been committed). None of
the outputs are git-ignored. The kit is 9.1 MB in total.

## Ready-to-paste for EXPERIMENTS.md

```
## E33. A print kit for the capsules (`e33_printkit.py`, `e33_predict.py`, `e33_figs.py`; note `runs/v2/E33_PRINTKIT_NOTE.md`)
The four 5-coat exact recipes turned into files a fab lab can use: one two-part spherical mould per coat for
building the capsule inside out, as printed masters for food-grade platinum-silicone moulds (recommended) or as
directly printed test moulds. Each mould has registration pins, a sprue with funnel, a vent, a needle hole and
3-point standoffs that centre the previous part and hold it against buoyancy. Both halves print flat back down
with no supports. Cavities carry a linear shrinkage allowance: gelatin 0.3% (water density, assumption),
isomalt 0.3% (assumption), cocoa butter 2% (Lovegren & Feuge 1965). There is also a coloured multi-body 3MF
cut-away teaching model at 4x, and a build sheet per recipe (BOM with masses and aroma doses, temperatures and
set times from E7, risks, checks, predicted timing). Meshes are made with manifold3d booleans.
Checks: 154/154 meshes watertight, manifold and support-free; assembled cavity volume within 1.5% of the intended
sphere for all 20 moulds (0.31% without the standoffs).
Findings: (1) most coats are thin. Of 16 coats only 4 are clearly castable (>= 1 mm), and 8 are < 0.5 mm and
should be dip-coated with the mould as a gauge. The sequential and burst cores are about 1 mm across. (2) Pouring
isomalt (about 125 C) onto a gelatin or cocoa-butter part is a real process risk. Isomalt cups joined around
the part are offered as the alternative. (3) Build tolerance (exact solver, one boundary at a time): onsets stay
within 1 s for boundary errors of 0.025 to >= 0.3 mm, tightest next to the inner aroma coat. f2 is far more
sensitive: 25-50 µm costs 5 points on most boundaries. Measured f2 should therefore be expected below the design
value even when the onsets are right.
Figures: figs/e33_printkit.png, anim/e33_build.gif. Kit: runs/v2/printkit/ (README, BUILD.md per recipe, zips).
```

## Three sentences for the page

Every capsule comes with a ready-to-print kit: one two-part mould per coat, for building the capsule from the
inside out. The moulds come as masters for casting food-safe silicone moulds, or as quick test moulds to print
directly, with pins, a pour hole, a vent and small posts that keep the core centred. Each recipe also has a
coloured 4x cut-away model for multi-colour printing and a step-by-step build sheet. The sheet lists what to
weigh, the diameter to measure after each coat, and the release timing to compare against. The files can be
downloaded from the repository.
