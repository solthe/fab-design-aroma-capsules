# Migration handoff, 2026-12-07 (Claude Code session moved from rosetta22 to rosetta21)

## Where things run
- **Compute jobs run on rosetta22.csail.mit.edu.** The repo is on shared NFS
  (`/data/rbg/users/pblascof/compfab/fab`), so logs and results are visible from rosetta21. PIDs are
  only visible on rosetta22: use `ssh rosetta22 'pgrep -af "<pattern>"'`.
- **Environment:**
  - Python: `/data/rbg/users/pblascof/envs/aroma/bin/python`.
  - Run from `fab/sim` with `JAX_PLATFORMS=cpu`. BO jobs use a GPU only for the GP, through
    `CUDA_VISIBLE_DEVICES`. The GPUs are shared with another user.
- **Git:** branch `sim-v2`. The last pushed commit is 651e63a (E14-E15). The migration commit made
  after it is NOT pushed.
- **Page:** artifact slug `570e2d50-563a-4d92-ae2d-be24dc315285`, live version `1796671622-9c46`,
  read = owner. It does not yet include E15b-E23.

## 17:00 STOP on rosetta22 (user instruction: jobs must not run on rosetta22 after 5 pm)
- `stop_rosetta22_1700.sh` was started detached (`setsid nohup`, pid 3945948) at 16:37. At 17:00 EST it:
  - writes the last log line of every job to `runs/v2/stop_1700.log`;
  - sends SIGTERM, then SIGKILL after 60 s, to the remaining jobs.
- It targets only this user's processes with cwd = `fab/sim` that run one of our experiment scripts, so
  it also catches jobs started later.
- **After 17:00, all unfinished jobs below are DEAD, and none of them checkpoints mid-run:**
  - BO and E16 write results only at the end;
  - E22 restarts from round 0;
  - E19 has only the log lines (best objective per 12 evals).
- Anything finished before 17:00 keeps its result file.
- **Next step:** check `runs/v2/stop_1700.log`, see what finished, then rerun the unfinished ones on a
  machine where they may run (rosetta21 or a cluster), using the restart commands below. All paths are
  on shared NFS.
- To cancel the stop before 17:00: `ssh rosetta22 'pkill -f stop_rosetta22_1700'`, as a separate
  command.

## Will the jobs survive closing the old session? Yes (checked; they stop at 17:00, see above)
Every compute job:
- was started with `nohup ... &`;
- has been re-parented to PID 1, with its own session and process group (none shares the `claude`
  session 3380133, and every group leader has already exited);
- writes stdout/stderr to log files under `runs/v2/` (no pipes to Claude).

`KillUserProcesses` is at its default (no), and Claude ran inside tmux. What is lost on exit:
- the two fork agents (their post-processing steps are written down in their handoffs, below);
- harness "waiter" shells that only poll with `sleep`, e.g. task bzuu00spj and bw0jo6xuq.

Losing them is harmless.

## Running jobs (as of about 16:30, 2026-12-07; do not restart while they run)
| experiment | PIDs | command (from `fab/sim`) | logs / outputs | status |
|---|---|---|---|---|
| BO baselines, missing E3 runs (26 left of 29) | 3631945-3631973 | `bench.py --methods {bo,llm_bo} --targets T --seeds S --budget 500 --K {4,6} --out runs/v2/bo2/<m>_K<K>_<T>_s<S>.jsonl` | `runs/v2/bo2/*.log`; result rows in `runs/v2/bo2/*.jsonl`; designs in `runs/v2/bench/<m>_K<K>_<T>_s<S>_B500.npz` | 3 done (bo K4 alt s1, bo K4 lav s1, llm_bo K4 alt s4); about 2.5 h+ each under load |
| E16 optimality gap (fork) | 3842252-3842267 | `e16_optimality.py --target T --K {5,6} --tmin {0.3,0.5}` | `runs/v2/e16_<t3>_K<K>_t<tmin>.log`, JSON summaries | baselines done, enumeration stage 1 running |
| E18 EVPPI pool evaluation (fork) | 3799592-3799594 | `e18_evppi.py eval --target {sequential,lavender_first,alternating}` | `runs/v2/e18_eval_<t3>.log` -> `runs/v2/e18_eval_<t3>.npz` | pool of 144 designs done; evaluation on 1024 draws running |
| E19 calibration-probe design (fork) | 3865892-3865895 | `e19_probe.py opt --seed {0..3} --bank 1024 --evals 180` | `runs/v2/e19_opt_s<seed>.log` (n_evals, obj, sd_v, sd_lam) -> `runs/v2/e19_opt_s<seed>.json` | about 36/180 evals after 40 min |
| E22 jointly optimized size chart | 3870535-3870552 | `e22_lloyd.py T S {lloyd3,lloyd3std}` (T in seq/lav/alt, S in 0-2) | `runs/v2/e22_<t3>_<mode>_s<S>.log` -> `runs/v2/e22/<t3>_<mode>_s<S>.json` | rounds 2-3 of 4 (round 0 + 3 redesigns), then fresh test |

Check progress:
```
ssh rosetta22 'pgrep -fc "bench.py --methods"; pgrep -fc e16_optimality; pgrep -fc "e18_evppi.py eval"; pgrep -fc "e19_probe.py opt"; pgrep -fc e22_lloyd'
ls runs/v2/bo2/*.jsonl | wc -l          # 29 when all BO runs are done
ls runs/v2/e22/*.json | wc -l           # 18 when E22 is done
```

## Restart instructions (for jobs stopped at 17:00 or that died; NOT on rosetta22 after 5 pm; check the log for a Traceback first)
- **BO**, one job (skip if its `.jsonl` exists; the GPU index is free to choose):
  `CUDA_VISIBLE_DEVICES=<g> JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 nohup $PY bench.py --methods <bo|llm_bo> --targets <T> --seeds <S> --budget 500 --K <K> --out runs/v2/bo2/<m>_K<K>_<T>_s<S>.jsonl > runs/v2/bo2/<m>_K<K>_<T>_s<S>.log 2>&1 &`
- **E22:** `JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 nohup $PY e22_lloyd.py <T> <S> <mode> > runs/v2/e22_<t3>_<mode>_s<S>.log 2>&1 &`.
  It has no mid-run checkpoint, so a restart starts again from round 0.
- **E16-E19:** see `runs/v2/e16_e17_HANDOFF.md` and `runs/v2/e18_e19_HANDOFF.md`, which give the exact
  commands, the post-processing steps and the draft EXPERIMENTS.md text.
- **Never call `bench.run(...)` without `outdir=`.** Its default writes to `runs/v2/bench` and would
  overwrite benchmark designs.

## Completed this session (committed; see sim/EXPERIMENTS.md)
- **E14:** gel diffusion is negligible. E8's 0.01-0.04 gap came from the CA solver's front running
  10-15% fast (correction made everywhere).
- **E13b:** 3 x 2 size chart (gelatin speed x clearance).
- **E15:** QbD design-space maps.
- **E15b:** anchoring the typical eater only partly works.
- **E20:** every design re-tested on 256 fresh eaters, with CIs and an FDA-rule f2. Main corrections:
  - single designs pass 2-23% (not "about 28%");
  - the pass-share objective is significantly worse;
  - size charts give +8-13 pts and 3 x 2 gives +4-9 pts (significant);
  - the FDA-rule f2 passes at most 12%.
- **E10:** bias-corrected Sobol indices with permutation tests.
- **E11:** Holm correction; k = 4 survives.
- **E21:** a finer dosing operator; design changes ≤ 2.6%.
- **E23:** model form. Saliva flow is absorbed by calibration; swelling only partly (τ 0.60-0.90).
- **Lab protocol:** `docs/LAB_PROTOCOL.md` (pre-registered predictions in `runs/v2/lab_predictions.json`,
  from `lab_predictions.py`).
- **E17 (fork, finished):** dilution-ink bead designs do not make burst pass. An exact bound shows
  burst needs lime layers ≤ 0.22 mm. Not yet written into EXPERIMENTS.md: the draft is in
  `runs/v2/e16_e17_HANDOFF.md`.

## Pending (in order)
1. **When E22 finishes:** summarize it against E13 B3/B4/B3x2 on the same fresh eaters (in
   `runs/v2/e20_fresh_summary.json`), using p50/p90/pass_all/pass_fda. Then add an E22 section.
2. **When E16 finishes:** build the gap table (handoff commands).
   - Also correct "seeds agree to < 0.001" in E4/E6: at K5 with t_min 0.5 on sequential, the
     cmaes_bl seeds range 0.033-0.052.
3. **E18/E19 when finished:**
   - run `e18_evppi.py analyze` for each target;
   - run `vlab` only if the EVPPI ranking differs from Sobol;
   - run `e19_probe.py rescore --bank 8192`, and report only the rescored numbers;
   - E19 baselines: a gelatin disc reads gelatin speed to 23% (fails the 10% that E13 assumes); a
     naive 2-coat probe gets 15% / 9%.
4. **When BO finishes:** fill the "500 designs" table in E3 and remove "not finished".
5. **Docs:** add E17-E22 to EXPERIMENTS.md. Then update:
   - `sim/README.md` headline items 7-8 (28% -> 2-23% fresh; FDA rule; 3x2 is the best product);
   - `docs/CONCEPTS_GUIDE.md` (same corrections);
   - the page.
6. **Page:**
   - `export_page_data.py` already exports the corrected E10 (`[S_bc, lo, hi, distinguishable]`) and E20.
   - Rerun it, then update `page/index.html`: the sensitivity caption ("Bars below about 0.015 are
     noise" is now bias-corrected), the 28% claims in the inform section, the E13 caption numbers
     (median -11-21%), and add E20/E23 and the lab protocol.
   - Check with Playwright (`scratchpad/shot.py`: the env is `/data/rbg/users/pblascof/envs/inverse`,
     with `PLAYWRIGHT_BROWSERS_PATH=/data/rbg/users/pblascof/.cache/ms-playwright`), then republish
     the artifact.
7. **Commit, then push `sim-v2`** only when all of the above are finished, per the user's instructions.

## FINAL STATUS after the 17:00 stop (2026-12-07 17:01, see runs/v2/stop_1700.log)
At 17:00:01 the stopper sent SIGTERM to 37 jobs. None needed SIGKILL, and no experiment jobs remain on
rosetta22. Note: E16/E18/E19 logs end without a traceback because they were STOPPED at 17:00, not
crashed. The E16 fork's report ("killed externally, maybe memory") is wrong about the cause.
- **E22: all 18 runs finished** (committed). Fresh-eater means over 3 seeds, median loss / pass share
  (all points):

  | | sequential | lavender first | alternating |
  |---|---|---|---|
  | lloyd3 | 0.048 / 33% | 0.047 / 37% | 0.068 / 17% |
  | lloyd3std (4 variants) | 0.045 / 36% | 0.046 / 36% | 0.063 / 26% |

  The E20 reference numbers are: 3 variants 0.047 / 34%, 0.048 / 33%, 0.071 / 17%; 4 variants
  0.047 / 35%, 0.048 / 33%, 0.065 / 24%; 3 x 2 variants 0.045 / 38%, 0.043 / 39%, 0.062 / 26%.

  First reading: joint optimization alone is about as good as the fixed bands. Adding the standard
  variant matches the 4-variant / 3 x 2 charts, and the 3 x 2 chart is still the best.
  Write this up as E22 after paired bootstrap tests.
- **BO: 15 of 29 finished** (committed). The 14 runs that were STOPPED have to be rerun elsewhere:
  - bo K6 alternating s0, s1, s3
  - bo K4 sequential s0, s2
  - bo K4 lavender_first s0, s2, s3
  - bo K4 burst_then_sustain s0, s2, s3
  - bo K4 alternating s0, s2, s4
- **STOPPED, no results, rerun elsewhere:**
  - E16: all 16 runs (5-seed cmaes_bl baselines are in the logs only);
  - E18 evaluation: 3 runs (the pool is done);
  - E19 optimization: 4 runs (partial best objectives are in the logs).
- **E17: finished.** Bound table: lime f2 can reach at most 56.2 (instant release), 51.5 (0.2 mm layer),
  47.4 (0.3 mm), 43.6 (0.4 mm); burst needs a lime layer of 0.22 mm or thinner.
- **Seed spread (E16 baselines):** sequential K5 t_min 0.5 gives 0.033 for four seeds and 0.052 for
  one; alternating K5 t_min 0.3 gives 0.038-0.045. Correct the "seeds agree to < 0.001" claims in
  E4/E6. At K6 t_min 0.5 (the E3 setting) seeds agree to about 0.002.

## RELAUNCHED on rosetta21 (2026-12-07 18:07, `resume_rosetta21.sh`)
- **Checked first:** the 15 finished BO runs each have one record, a design `.npz` and a clean log. The
  18 E22 results reproduce the table above. All summaries parse. No jobs were running on either machine.
- **Stopped logs** were moved to `runs/v2/stopped_1700_rosetta22/` (14 BO, 16 E16, 3 E18, 4 E19);
  the E16 baseline losses from them are tabulated in `runs/v2/e16_e17_HANDOFF.md`.
- **Running:**
  - 14 BO on GPUs 1, 5, 7, 0, 4;
  - 3 E18 evaluations;
  - 4 E19 optimizations;
  - E16: 16 configurations through an `xargs -P 8` queue (`runs/v2/e16_queue.log`).
- All jobs have 4 threads each, are detached with `setsid nohup`, and write to the same log names as
  before. The script skips anything whose result file already exists, so rerunning it only relaunches
  missing jobs.
- rosetta21 is shared (128 cores; load about 140 after the launch). Other processes under the same
  account (`dispatch.py` and jobs pinned to GPU UUIDs) belong to another project; do not touch them.

## STOPPED on rosetta21 (2026-12-07 19:31, user request: machine busy with other work)
Everything of ours was stopped (`SIGTERM`, then `SIGKILL`): 14 BO, the E16 queue (8 running), 3 E18
evaluations, 6 E19 optimizations, and the two fork waiters. Nothing had finished: BO 15/29 done (same
as before), E16 0/16, E18 eval 0/3, E19 0/6. Partial logs are in `runs/v2/stopped_1930_rosetta21/`.
- `bo_K6_alternating_s1` had already crashed at 19:01 with a CUDA launch failure on GPU 5 (a driver
  fault, not a code bug); it reruns like the others.
- **Restart on the new host:** `cd fab/sim && GPUS="<free gpu ids>" bash resume_rosetta21.sh` (the name is
  historical; it now runs anywhere except rosetta22 after 17:00). It skips finished runs and also starts
  E19 seeds 10n/11n (`--init naive`) and the waiters `e18_after.sh` (EVPPI analysis) and `e19_after.sh`
  (rescore on 8192, propagation to the 3x2 chart, figures).
- **Post-processing still to do by hand:** `e16_optimality.py --report` (gap table, `figs/e16_gap.png`);
  `e18_evppi.py vlab` only if the EVPPI order differs from Sobol; BO 500-design table in E3; E16-E19
  sections in EXPERIMENTS.md (drafts in the two fork handoffs); fix "seeds agree to < 0.001" in E4/E6;
  then export page data, Playwright check, republish the artifact (base 1796671622-9c46), push sim-v2.
- Already done on rosetta21 (commit 3acfe8e): E22 paired analysis and write-up; README, guide and
  page corrected for E20/E10/E11/E23.

## RELAUNCHED on rosetta13 (2026-12-07, `GPUS="0 1 2 3" THREADS=2 E16_P=6 bash resume_rosetta21.sh`)
rosetta13: 40 cores, 251 GB, 4 RTX 2080 Ti (idle before launch). Thread count and E16 parallelism are now
settings (`THREADS`, `E16_P`), because the 4-thread / 8-wide defaults oversubscribe 40 cores.
Verified after launch: the 15 finished BO runs were skipped; 14 BO running (GPUs 0-3: 4/4/3/3), including
`bo_K6_alternating_s1` (the run that crashed on rosetta21); E16 6 running + 10 queued; 3 E18 eval; 6 E19
opt (s0-s3, s10n, s11n); waiters `e18_after.sh` and `e19_after.sh` running. No tracebacks. Load ~105.
- 2026-12-07 (rosetta13): added E6b (`e6b_seeds.py`, 7 more seeds per (K, target) for the E6 coat sweep,
  output `runs/v2/e6b_seeds.json`), to quantify the seed spread the E6 medians hid. A cross-field
  ideation agent writes `runs/v2/IDEAS_cross_field.md`.

## Update 21:10: after-hours runs by the E18/E19 fork (stopped)
After the 17:00 stop, the E18/E19 fork relaunched jobs on rosetta22, against the 5 pm rule.
- The E18 pool evaluations finished (20:29-21:05): `runs/v2/e18_eval_{seq,lav,alt}.npz`, committed. Do
  NOT rerun E18 eval.
- Six `e18_evppi.py analyze` processes were running at 21:09 and were killed by hand. No
  `e18_evppi_*.json` exists. On rosetta21, run:
  `for t in sequential lavender_first alternating; do python e18_evppi.py analyze --target $t; done`
- E19 opt is not running and has no results. Rerun the 4 seeds on rosetta21. Also seed the start near
  the naive 2-coat probe; see `runs/v2/e18_e19_HANDOFF.md`.
- No experiment jobs are running on rosetta22 as of 21:10.

## 2026-12-08: aroma_sim front diffusion (E24/E29) and the E30 plan
- **Finding:** `aroma_sim` smears the erosion front at dx 0.15, releasing buried aromas 3-4 s early.
  Confirmed by the 3D solver (`aroma3d.py`), the 2D eikonal solver and the exact concentric solver
  (`shell_exact.py`), which agree within 0.0004 loss. All E1-E28 numbers are old-solver numbers.
- **User decision:** let the old-solver jobs finish (BO, E16, E18, E19, E6b, E27b, E28) and record them; then
  recompute per E30 in EXPERIMENTS.md. The README carries a correction banner (pushed, db82e89).
- **E27b/E28 queue:** `runs/v2/e28/queue2.sh` (6 processes max, `runs/v2/e28/MAXP`); analyze with
  `e27b_analyse.py`, `e28_analyse.py`.
