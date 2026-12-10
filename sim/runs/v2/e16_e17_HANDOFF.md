# E16 / E17 handoff (fork, written before session migration)

Nothing was committed. No existing file was edited. `runs/v2/bench` is untouched: the scripts call
`bench.m_cmaes` and the evaluator directly, never `bench.run`.
New files:
- `sim/e16_optimality.py`, `sim/e17_bead_burst.py`
- `runs/v2/e16_*.log`, which become `runs/v2/e16_*.json` when the runs finish
- `runs/v2/e17_bead0{6,8}_L{1,2,3}.json` / `.log`
- `runs/v2/e17_bead0{6,8}_L{1,2,3}_s{0,1,2}.npz`
- `runs/v2/e17_bound.json`
- `runs/v2/e17_heldout.json` / `.log`

## What they do
- **E16 (`e16_optimality.py`)**: the optimality gap of `cmaes_bl`. It enumerates every material sequence
  (3^K, no pruning, because adjacent equal materials can carry different doses). For each sequence:
  - Stage 1 scores 256 Sobol thickness vectors, with the exact aroma QP inside (`BL.make_vec_eval_bl`).
  - Stage 2 runs lock-step batched CMA-ES on thicknesses only, for the top 32 sequences (4 starts, sigma 0.08, 40 generations of 12).
  - The baseline is `cmaes_bl` with 3500 designs and 5 seeds (seeds 0-4), using the same evaluator.
  - Rescoring is `params_of` -> `pr.sim_j` -> `metrics_from_out`, as in `rescore.py` and `e6_pareto.py`.
  - Output: `runs/v2/e16_{t3}_K{K}_t{tmin}.json`, with a summary of enum_best, cmaes_best, cmaes_median and gap%.
- **E17 (`e17_bead_burst.py`)**: printed beads with DILUTION inks on burst_then_sustain.
  - Each bead has one material and one aroma at one of L levels: {1}, {1/2, 1} or {1/3, 2/3, 1}.
  - Refinement is E2b-style safe refinement: straight-through hard phase plus keep-best-built. It warm-starts from `cmaes_bl_K6` seeds 0-2.
  - Modes: `--bound` (physical f2 upper bound) and `--heldout` (fresh held-out set `RB.sample_cfgs(256, 2027)`).

## Still running (do not restart; 16 processes, all in stage 1 at handoff)
`JAX_PLATFORMS=cpu python e16_optimality.py --target {sequential,lavender_first,burst_then_sustain,alternating} --K {5,6} --tmin {0.3,0.5}`
Logs are `runs/v2/e16_{seq,lav,bur,alt}_K{5,6}_t{0.3,0.5}.log`, run from `sim/`. Each prints "stage 1 done",
then "stage 2 done", then a JSON summary line. The baseline part is finished.
If they die, rerun the same command; each run is independent. Expect about 30-90 min per run on a loaded CPU.

## Results so far
**E16 cmaes_bl baseline (rescored loss, seeds 0-4, from the logs).** Seed spread is larger at K = 5 than the "< 0.001" claimed in E4/E6:
- seq K5 t0.5: seeds range from 0.0333 to 0.0522 (seed 4).
- seq K5 t0.3: 0.026-0.029.
- bur K5 t0.3: 0.037-0.040.

K = 6 runs agree within about 0.002, apart from alt K6 t0.3 (0.035-0.037).

**E17 nominal (rescored)**, lime f2 / lavender f2, mean loss over 3 seeds:

| | L1 | L2 | L3 |
|---|---|---|---|
| bead 0.8 x 0.4 | 0.033, lime 41.2-43.3 | 0.031, lime 42.0-43.3 | 0.031, lime 42.2-43.3 |
| bead 0.6 x 0.3 | 0.036, lime 42.1-43.3 | 0.034, lime 42.2-43.7 | 0.035, lime 42.1-43.7 |

- Lavender always passes (61-82).
- Lime never passes. No design passes at nominal, so no G-code was exported (the criterion failed).
- Snapped warm starts score 0.09-0.20; refinement recovers them.

**E17 physical bound (`e17_bound.json`).** This is the best lime f2 achievable when the shortest release note lasts
Tr = l / v_gel(0.08 mm/s), through first-order clearance λ:

| l (mm) | 0 (instant) | 0.1 | 0.2 | 0.3 | 0.4 | 0.8 |
|---|---|---|---|---|---|---|
| bound at nominal λ 0.2 | 56.2 | 55.2 | 51.5 | 47.4 | 43.6 | 33.3 |

- At λ = 0.1 even an instant release gives only 36.5; at λ = 0.3 it gives 78.9; at λ = 0.5, 98.6.
- Passing at nominal needs the lime in a layer of 0.22 mm or less of the fastest material.
- The bead designs sit at the bound for a 0.4 mm layer height (43.3 vs 43.6). Burst is therefore limited by physics (mouth clearance plus erosion speed), not by the design representation.

**E17 held-out (fresh set, n = 256; done, see `e17_heldout.json`; all 22 designs are listed there).** Read the bead rows
from the json. Coat baselines:
- cmaes_bl K6 s0/s1/s2: pass 6.3% / 6.3% / 1.2%, lime pass 22%, held-out p50 0.110-0.143.
- K5 recipe: pass 12.1%, lime pass 38%, p50 0.103.
- bead08 L3 s2: pass 8.6%, lime pass 43%, p50 0.139.

## Commands after the jobs finish (from `sim/`)
- Summary table:
  ```
  python3 -c "import json,glob;[print(f, json.load(open(f))['summary']) for f in sorted(glob.glob('runs/v2/e16_*_K*_t*.json'))]"
  ```
- Winning sequences: `json['enumerated'][0]['seq']`; compare with `json['cmaes_bl'][i]['seq']`.
- Falsifiable criterion: gap_best_pct or gap_median_pct of 10% or more on any target means search was the bottleneck.
- No figures were made yet. Suggested: `figs/e16_gap.png`, a bar chart of enum_best vs the cmaes_bl median per config.

## Known issues
- E16's stage 1 + 2 budget is about 200k designs for K = 6, so it is a strong heuristic, not a proof of optimality.
- Stage 2 refines only the top 32 sequences.
- bead06 is coarse on the dx 0.15 grid (4 x 2 cells per bead).
- `e17_bound` uses Tr = l / 0.08. Isomalt after the bite (0.05 mm/s) is slower, so the bound is optimistic. It ignores the chew factor of gelatin after 3 s (x1.25), which makes it slightly pessimistic, but only after t = 3 s.

## Draft EXPERIMENTS.md text
### E17. Printed beads with dilution inks for burst, and a physical bound (`e17_bead_burst.py`)
Each 0.8 x 0.4 mm (or 0.6 x 0.3) bead carries one material and one aroma at 1, 2 or 3 dilution levels.
Refinement is E2b's safe refinement, warm-started from the 6-coat designs, 3 seeds. Dilution changes nothing:
- Loss is 0.033 / 0.031 / 0.031 for L = 1 / 2 / 3 at 0.8 mm.
- Lime f2 stays at 41-44 and lavender at 61-82.
- No design passes at nominal; 0.6 mm beads are no better.

Bound: route any non-negative release schedule whose shortest note lasts l / v through the mouth's
first-order clearance and maximize lime f2 exactly (NNLS). The results are 56.2 for an instant release,
51.5 at l = 0.2 mm, 47.4 at 0.3 and 43.6 at 0.4. The bead designs reach 43.3, at the bound for their
0.4 mm layer height. Burst is limited by physics, not by the representation: the target wants 84.5% of the
cumulative lime exposure within 5 s, while a 5 s clearance constant allows at most 63% even for an instant
release. Only a lime layer of 0.22 mm or thinner of gelatin, i.e. panning, can pass, and only for typical
or faster clearance.
On a fresh held-out set (n = 256), beads and coats both pass rarely (1-12%). [Fill in the bead rows from
e17_heldout.json.]

### E16. Optimality gap of cmaes_bl by enumeration (`e16_optimality.py`)
[Fill in from the JSON summaries. Setup as described above. Note the K = 5 seed spread seen in the baselines.]

## UPDATE (after handoff): all 16 E16 jobs were STOPPED in stage 1 by the scheduled 17:00 stop on rosetta22 (`stop_rosetta22_1700.sh`, see `runs/v2/stop_1700.log`), not crashed. No e16_*.json exists. Partial logs are in `runs/v2/stopped_1700_rosetta22/`; relaunched on rosetta21.
Restart each with the same command (independent; ~200k designs each for K=6). To reduce memory/CPU contention run <= 8 at a time.
cmaes_bl baselines (rescored loss, seeds 0-4) recovered from the logs:

| config | seeds 0-4 | best | median |
|---|---|---|---|
| e16_alt_K5_t0.3 | 0.0380 0.0451 0.0380 0.0380 0.0380 | 0.0380 | 0.0380 |
| e16_alt_K5_t0.5 | 0.0426 0.0406 0.0406 0.0459 0.0406 | 0.0406 | 0.0406 |
| e16_alt_K6_t0.3 | 0.0350 0.0369 0.0354 0.0359 0.0353 | 0.0350 | 0.0354 |
| e16_alt_K6_t0.5 | 0.0386 0.0373 0.0386 0.0371 0.0374 | 0.0371 | 0.0374 |
| e16_bur_K5_t0.3 | 0.0383 0.0366 0.0371 0.0377 0.0396 | 0.0366 | 0.0377 |
| e16_bur_K5_t0.5 | 0.0487 0.0499 0.0483 0.0494 0.0483 | 0.0483 | 0.0487 |
| e16_bur_K6_t0.3 | 0.0328 0.0366 0.0345 0.0350 0.0341 | 0.0328 | 0.0345 |
| e16_bur_K6_t0.5 | 0.0467 0.0467 0.0451 0.0467 0.0467 | 0.0451 | 0.0467 |
| e16_lav_K5_t0.3 | 0.0160 0.0162 0.0161 0.0160 0.0165 | 0.0160 | 0.0161 |
| e16_lav_K5_t0.5 | 0.0210 0.0208 0.0198 0.0198 0.0205 | 0.0198 | 0.0205 |
| e16_lav_K6_t0.3 | 0.0160 0.0160 0.0160 0.0160 0.0159 | 0.0159 | 0.0160 |
| e16_lav_K6_t0.5 | 0.0198 0.0221 0.0198 0.0202 0.0198 | 0.0198 | 0.0198 |
| e16_seq_K5_t0.3 | 0.0285 0.0291 0.0248 0.0254 0.0263 | 0.0248 | 0.0263 |
| e16_seq_K5_t0.5 | 0.0333 0.0333 0.0333 0.0333 0.0522 | 0.0333 | 0.0333 |
| e16_seq_K6_t0.3 | 0.0244 0.0255 0.0244 0.0244 0.0244 | 0.0244 | 0.0244 |
| e16_seq_K6_t0.5 | 0.0333 0.0333 0.0333 0.0333 0.0333 | 0.0333 | 0.0333 |
