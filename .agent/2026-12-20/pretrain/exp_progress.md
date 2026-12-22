# Experiment progress log

- **2026-12-21 17-40 HKT**: Clarification email sent with five design questions.
- **2026-12-21 17-46 / 18-16 HKT**: User replies: first Y% clips in time order;
  fixed 100 epochs, 3 seeds; two outputs enough; tau sweep {0,1,2}; v_scale
  {0.1,0.5}; no implicit tau/v_scale defaults; revised pretraining strategy.
- **2026-12-21 18-20 HKT**: Final 18-config grid confirmed in email.
- **2026-12-21 18-30 HKT**: Built and verified 8026-frame pretraining dataset and
  graph cache; dataset subset support, pretrained checkpoint loader and trainer
  validation/step-budget extensions implemented with unit tests.
- **2026-12-21 18-43 HKT**: Smoke E2E: 20-step pretraining (X=20, tau=1,
  v_scale=0.1) -> 1-epoch Y=20 finetuning with pretrained load -> 1000-window
  evaluation (ADE 0.210, FDE 0.252).
- **2026-12-21 18-44 HKT**: Fixed runner `PYTHONPATH` (editable install pointed at
  `../trajcast`; see `emails/2026-12-21/import-path-mismatch.md`).
- **2026-12-21 18-46 HKT**: Focused/regression unit tests launched in background.
- **2026-12-21 18-50 HKT**: Phase A utilization benchmark v1 ran; bs128 result
  was contaminated (2 warmup steps), bs512/1024 median GPU utilization 82%/100%.
  Will rerun clean benchmark and lr pilots before the 18-run grid.
- **2026-12-21 20-21 HKT**: Focused/regression tests completed: 89 tests, 88 OK,
  1 known baseline error (`test_models` missing optional `cuequivariance_torch`);
  no new failures. Runtime was slow because default thread count thrashing.
- **2026-12-21 20-24 HKT**: Clean Phase A benchmark: bs512 with 8 DataLoader
  workers + pin_memory reached 96.2% mean / 100% median GPU utilization
  (0.332 s/step, 20.0 GB, 1541 samples/s); bs1024 same throughput at 2x step
  time. Added `num_workers`/`pin_memory` config to pretraining trainer.
- **2026-12-21 20-25 to 20-31 HKT**: LR pilots at bs512 (300/600 steps) ran;
  lr 3e-3 and 1e-2 candidates; 1200-step stability pilot launched in background.
- **2026-12-21 20-32 HKT**: Full unit test suite launched in background with
  OMP/MKL/OpenBLAS threads limited to 4.
- **2026-12-21 20-36 HKT**: Full unit test suite completed: `Ran 298 tests in
  210.794s`, only the 3 known baseline errors (2 ASE `type` in `test_dataset`, 1
  missing optional `cuequivariance_torch` in `test_models`); all new/changed tests
  pass. 1200-step lr pilots at 600 steps: lr 3e-3 val 5.981, lr 1e-2 val 5.989.
- **2026-12-21 20-39 HKT**: 1200-step lr pilots done: lr 1e-2 val MSE 1.4365 at
  step 1200 vs 5.8579 for lr 3e-3; selected pretraining batch 512, lr 1e-2,
  workers 8, pin_memory, 4000 steps. Launching the 18-config pretraining sweep.
- **2026-12-21 20-39 HKT**: Pretraining sweep launched (18 configs, 4 GPU
  workers): first four jobs `PT_X100_tau0_vs0p1`, `PT_X100_tau0_vs0p5`,
  `PT_X100_tau1_vs0p1`, `PT_X100_tau1_vs0p5` started on GPUs 0-3.
- **2026-12-21 20-44 HKT**: First four pretraining jobs running at ~0.34 s/step
  (step 800; GPUs 97-100% util, 27 GB each); wandb online runs created under
  project `trajcast_pretrain`; val MSE step 800: tau0/vs0.1 4.61, tau0/vs0.5
  5.92, tau1/vs0.1 5.37, tau1/vs0.5 2.66. ETA ~21:02 for first wave.
- **2026-12-21 20-50 HKT**: `PT_X100_tau1_vs0p5` had a training-loss spike at
  step ~1650 (logged running train loss 8110 at step 1700/1800) after best val
  0.664 at step 1600; its best backbone is saved from step 1600. Other three
  X=100 runs healthy (val 0.77-1.08 at step 1600). Waiting for step 2000 val
  check; will record failure/email if it does not recover.
- **2026-12-21 21-04 HKT**: First wave of 4 pretraining runs DONE at 21:01
  (`PT_X100_tau{0,1}_vs{0.1,0.5}`), all best backbones finite. Best val MSE at
  4000 steps: tau0/vs0.1 0.518, tau0/vs0.5 0.489, tau1/vs0.1 0.532, tau1/vs0.5
  0.464. Occasional huge training-batch losses occurred in v_scale=0.5 runs but
  validation stayed finite and improved. Wave 2 started 21:01:
  `PT_X100_tau2_vs0.1`, `PT_X100_tau2_vs0.5`, `PT_X60_tau0_vs0.1`,
  `PT_X60_tau0_vs0.5`.
- **2026-12-21 21-24 HKT**: Wave 2 DONE at 21:23-24; best val MSE: X100 tau2
  vs0.1 0.490 (step 3600), X100 tau2 vs0.5 0.464 (4000), X60 tau0 vs0.1 0.518
  (4000), X60 tau0 vs0.5 0.537 (3600). Wave 3 started: `PT_X60_tau1_*`,
  `PT_X60_tau2_*`; 6 jobs remain queued.
- **2026-12-21 21-45 HKT**: Wave 3 DONE at 21:45 (`PT_X60_tau1_*`,
  `PT_X60_tau2_*`): best val MSE 0.4706, 0.4950, 0.6348, 0.5010. Final best
  values for waves 1-2 updated in `exp_report.md` (e.g., X100 tau0 vs0.1 0.4922,
  tau0 vs0.5 0.4510, tau1 vs0.1 0.4997, tau1 vs0.5 0.4448). Wave 4 started
  21:45: `PT_X20_tau0_*`, `PT_X20_tau1_*`; 2 X20 tau2 jobs queued.
- **2026-12-21 21-50 HKT**: Status check: 12/18 DONE, 0 failed; X20 wave 4 at
  step ~700/4000 (best val 6.0-7.5 so far). `exp_report.md` updated with current
  status and completed pretraining metrics.
- **2026-12-21 21-58 HKT**: User requested a cosine-LR repeat of the pretraining
  set (fixed hyperparameters, not swept). Chosen `CosineAnnealingLR` per
  optimizer step, `T_max=4000`, `eta_min=1e-5`, base lr 1e-2, no warmup.
  Added `--scheduler cosine` flags to `train_pretrain.py`, unit test
  `test_cosine_scheduler_steps_per_optimizer_step` (passed), cosine launcher
  `launch_cosine_pretrain_sweep.sh`, and extended finetuning launcher/plots for
  37 arms (18 constant + 18 cosine + baseline). Replying in
  `emails/2026-12-21/add_lr_scheduler.md`; cosine sweep queued to start after
  current sweep completes (~22:25 HKT).
- **2026-12-21 22-05 HKT**: User revised cosine-set settings: lr=1e-2 too
  large; tune starting lr in [1e-4, 1e-3], raise epochs to 5000, do not test
  1e-2. Replied 22-12 (interpreting 5000 epochs as 5000 optimizer steps).
  Started cosine pilots at lr 1e-3 and 3e-4 (steps 1500, T_max 5000, eta_min
  1e-5) on GPUs 2-3 at 22:10 while constant-lr X20 tau2 jobs finish on GPUs
  0-1; lr 1e-4 pilot queued after ~22:23.
- **2026-12-21 22-14 HKT**: User clarified lr candidates are exactly 1e-3 and
  1e-4 (not intermediate) and 5000 steps confirmed. Stopped 3e-4 pilot, launched
  1e-4 pilot; lr 1e-3 pilot finished 22:18 with best val MSE 5.942 @1500.
- **2026-12-21 22-15 HKT**: Added complete experiment registry
  (finished/running/to do) to `exp_report.md`.
- **2026-12-21 22-20 HKT**: User instructed to leave finetuning of non-cosine
  (constant-lr) pretrained arms aside for now. Immediate finetuning sweep is 19
  arms (18 cosine + baseline) x 5 Y x 3 seeds = 285 runs (282 new, 3 baseline
  Y=100 reused); 270 constant-lr finetuning runs deferred. Updated
  `launch_finetune_sweep.sh` (cosine-only default; `INCLUDE_CONSTANT=1`
  optional), `plot_results.py`, `task_finalized`, and `exp_report.md` registry.
  Cosine pretraining sweep launches as soon as remaining jobs finish (~22:24).
- **2026-12-21 22-20 HKT**: User instructed to PAUSE after cosine pilots
  `pilot_cos_lr1e-3` and `pilot_cos_lr1e-4` finish so they can inspect the
  curves and select starting lr themselves. Added `plot_cosine_pilots.py`
  (val total/per-signal curves + table). Cosine sweep will NOT launch until
  user confirms lr.
- **2026-12-22 00-40 HKT**: Cosine-lr pretraining sweep COMPLETE: 18/18
  `PT_cos_*` runs DONE (0 failed), 18 best backbones present and all finite;
  best val MSE range 0.9974 (`X100_tau2_vs0.5`) to 1.7422 (`X20_tau2_vs0.5`).
  Updated exp_report registry (all cosine rows DONE with values) and marked the
  cosine checklist item complete.
- **2026-12-22 09-29 HKT**: Finetuning sweep COMPLETE: 282/282 new runs DONE
  (0 failed). Y=20 summary: best cos_X60_tau0_vs0p5 ADE 0.08331±0.00292 / FDE
  0.12737±0.00529; baseline Y20 seeds 100/102 rolled out/exploded (1/9 windows,
  seed102 max coord ~2e13); all cosine arms clean. Recorded email
  `baseline-y20-explosion.md`, progress file 2026-12-22, and exp_report results.
- **2026-12-22 08-35 HKT**: Y=40 finetuning evals complete (57/57) with one baseline seed anomaly: `ft_base_Y40_s100` has 8/1000 exploded test windows (max coord 5173 Å, ADE 0.8745) though validation was finite; other baseline seeds normal (ADE 0.102/0.117). Recorded in email `emails/2026-12-22/baseline-y40-explosion.md`; no cosine arm exploded at any Y. Y=20 running.
- **2026-12-22 08-33 HKT**: Y=40 finetuning COMPLETE (57 new runs, 0 failed,
  0 NaN/exploded); best `cos_X60_tau0_vs0p5` ADE 0.07189±0.00044 / FDE 0.10918±0.00063;
  baseline ADE 0.36470 / FDE 0.91235. Y=20 started 08:30 HKT.
- **2026-12-22 07-13 HKT**: Y=60 finetuning COMPLETE (57 new runs, 0 failed,
  0 NaN/exploded); best `cos_X60_tau0_vs0p5` ADE 0.06135±0.00162 / FDE 0.09510±0.00346;
  baseline ADE 0.08473 / FDE 0.12527. Y=40 started 07:09 HKT.
- **2026-12-22 05-22 HKT**: Y=80 finetuning COMPLETE (57 new runs, 0 failed,
  0 NaN/exploded); best `cos_X60_tau0_vs0p5` ADE 0.05732±0.00279 / FDE 0.08985±0.00552;
  baseline ADE 0.07037 / FDE 0.10582. Y=60 started 05:20 HKT.
- **2026-12-22 03-09 HKT**: Y=100 finetuning barrier passed: 54 new runs + 3
  reused baseline all DONE (0 failed, 54 new eval.json); Y=80 sweep started with
  57 new runs.
- **2026-12-22 03-12 HKT**: Y=100 results summary added to exp_report Results:
  baseline ADE 0.05985±0.00173 / FDE 0.09038±0.00213; best arm
  cos_X100_tau2_vs0p5 ADE 0.05381±0.00062 / FDE 0.08267±0.00123; 7 arms beat
  baseline ADE. Y=80 running.
- **2026-12-22 00-41 HKT**: Launched 19-arm finetuning sweep (18 cosine arms +
  baseline) in Y order (Y=100 first: 54 new jobs + 3 reused baseline seeds; 282
  new runs total). First four Y=100 jobs running on GPUs 0-3 with wandb online
  and pretrained checkpoints loaded; constant-lr finetuning remains deferred.
- **2026-12-21 22-29 HKT**: User selected lr=1e-3 with cosine after checking
  pilot curves. Launched the 18 `PT_cos_*` pretraining runs at 22:28 HKT (5000
  steps, T_max=5000, eta_min=1e-5, batch 512, workers 8, pin_memory, eval every
  400); first four X=100 jobs started on GPUs 0-3. Simplified `exp_report.md`
  from the old duplicate `Pretraining grid` sections onward into a single
  registry pointer; updated current status and registry for the cosine run.
- **2026-12-21 22-23 HKT**: Constant-lr pretraining sweep COMPLETE: all 18/18
  runs DONE (0 failed), 18 best backbones present and all finite. X20 tau2 final
  best val: vs0.1 0.5601 @4000, vs0.5 0.4608 @4000. Cosine pilots DONE and
  uploaded to wandb (`pikaf6ya`, `7jd32kv8`); paused awaiting user lr selection.
- **2026-12-21 22-22 HKT**: Both cosine pilots DONE (1500 steps, T_max=5000):
  lr=1e-3 best val 5.9421 @1500; lr=1e-4 best val 7.0984 @1500. Uploaded the
  recorded curves to wandb project `trajcast_pretrain` (entity mr_spongebob):
  `pilot_cos_lr1e-3` run `pikaf6ya`
  (https://forge.coreweave.com/wandb/mr_spongebob/trajcast_pretrain/runs/pikaf6ya),
  `pilot_cos_lr1e-4` run `7jd32kv8`
  (https://forge.coreweave.com/wandb/mr_spongebob/trajcast_pretrain/runs/7jd32kv8),
  tagged `uploaded_from_local`. Local curves:
  `figs/cosine_lr_pilots.png`, `figs/cosine_lr_pilots.txt`. PAUSED awaiting
  user lr selection before launching cosine sweep.
- **2026-12-22 09-43 HKT**: FINAL REPORT COMPLETE: generated output 1 figures
  (`figs/val_loss_Y{100,80,60,40,20}.png`), output 2 figures
  (`figs/finetune_metrics_vs_Y_cosine.png`, `figs/finetune_metrics_vs_Y.png`),
  `figs/pretrain_val_mse.png`, `figs/results.json`, `report_tables.md`; updated
  `exp_report.md` Results/observations/convergence and Figures explanations;
  all checklist items complete with evidence; `task.md` unchanged. Final
  focused tests: 89 tests OK in 440.187s (exit 0); changed-module rerun 80
  tests OK in 235.120s; earlier full suite 298 tests: only 3 known baseline
  errors.
- **2026-12-22 11-38 HKT**: Uploaded 95 seed-averaged finetuning runs
  `ft_<arm>_Y<y>_avg3` to `mr_spongebob/trajcast_md17` (group/tag `avg3`),
  averaging epochs over seeds 100/101/102 from local TensorBoard/log/eval files
  without changing original per-seed wandb runs or local logs. Script
  `.agent/2026-12-20/pretrain/upload_avg3_wandb.py`; manifest
  `avg3_wandb_runs.json` has 95 unique run IDs/URLs; verified all 95 runs
  finished via wandb API. Also generated no-baseline copies of finetuning
  figures (`*_no_baseline.png`).
