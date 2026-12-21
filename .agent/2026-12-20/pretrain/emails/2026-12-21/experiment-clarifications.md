Linked progress entry: [progress/2026-12-21.md](../../progress/2026-12-21.md#17-40---experiment-design-questions-raised)

# Agent Message 17-40 HKT

I read the task, the geometry-pretraining and MD17-reproduction records, and inspected
the uracil data. Before running any experiment I need five design choices confirmed.
No training job has been started yet.

| # | Topic | Question (recommended default in bold) |
|---|---|---|
| 1 | Strategy 2 frame set | Training clips overlap almost completely (5000 sliding 30-frame windows, start step 1). Keeping the first X% frames of every clip gives many repeated frames; deduplicating leaves almost the same 5000 frames as strategy 1. **Keep per-clip occurrences** (X=20/60/100 gives 30k/90k/150k samples) or deduplicate to unique frames (5005/5017/5029 frames)? Which X values should I sweep (suggest **{20, 60, 100}**)? |
| 2 | Finetuning Y% data | A random Y% of clips still covers ~99.8% of the 5028 training transitions because clips overlap. **Take the first Y% clips in time order**: transitions become 5028/4028/3028/2028/1028 for Y=100/80/60/40/20. Alternative: seeded random subset of the 5028 transitions (5028/4022/3017/2011/1006). Which do you want? |
| 3 | Finetuning budget and seeds | Keep the R2 recipe (batch 128, lr 3e-3, 100 epochs). For smaller Y: **fixed 100 epochs** (steps scale down with Y) or fixed ~4000 steps for every Y? **Three seeds (100/101/102) per setting** (the existing Y=100 baseline can be reused), or one seed during the sweep? |
| 4 | Result metrics | Output 1: **validation loss curve vs finetuning optimizer steps** for each Y (trainer already logs epoch train/val loss). Output 2: **test ADE/FDE at the best val-loss checkpoint vs Y** (plus val loss), using the 1000 test windows as in the reproduction. Also need ADE/FDE curves over intermediate checkpoints, or are these two outputs enough? |
| 5 | Pretraining sweep grid | Phase A: short batch-size benchmark ({128, 256, 512, 1024}) to pick a high-GPU-utilization pretraining setting. Phase B: **strategy 1 default, strategy 2 with X in {20, 60, 100} default, hyperparameter variants (suggest tau in {1, 2, 3}, v_scale in {0.1, 0.5})**, and baseline strategy 3 (no pretraining). Each pretraining setting is finetuned at all 5 Y values. Pretraining budget **fixed optimizer steps (e.g. 4000), best val-MSE checkpoint on val.extxyz**, chosen after a pilot. Is this grid OK / which other hyperparameters do you want? |

Any item you leave unspecified will use the recommended default.

## Details

<details>
<summary>Technical details</summary>

### Data facts used above

- `data/md17/trajcast_uracil/train.extxyz`: 5028 transitions from unique frames
  0..5028 (frame 5027 carries displacement/update velocity to frame 5028).
- Train clips: 5000 GeoTDM windows, starts 0..4999, each covers frames s..s+29, so
  the union is frames 0..5028.
- Strategy 1 frames: t=0 of each clip -> unique frames 0..4999 (5000).
- Strategy 2 with n_X = round(30 X / 100) frames per clip (X=20/60/100 -> n_X = 6/18/30):
  - per-clip occurrences: 5000 * n_X = 30,000 / 90,000 / 150,000 samples;
  - deduplicated unique frames: 4999 + n_X = 5005 / 5017 / 5029 frames.
- Finetuning with first N_Y = 5000 Y/100 clips: frames 0..N_Y+28 -> N_Y+28
  transitions = 5028 / 4028 / 3028 / 2028 / 1028.
- A random 20% clip subset leaves a transition uncovered with probability about
  0.8^29 = 0.0016 (each transition lies in 29 clips), so ~5020 transitions remain.

### Planned code changes (before experiments)

1. Add optional `training.pretrained_ckpt` loading to `trajcast/model/training.py`.
   `GeometryPretrainingModel.backbone_state_dict()` keys match finetuning
   `EfficientTrajCastModel` keys except the buffers `rms_targets`, `mean_targets`
   (1.0/1.0 vs dataset RMS) and `avg_num_neighbors`; the loader must skip those so
   finetuning recomputes normalization and neighbour count from its own Y subset.
2. Extend `GeometryPretrainingTrainer` with validation, per-signal MSE logging and
   best-checkpoint saving (currently it logs only the weighted total train loss and
   saves only the final model).
3. Add data-selection helpers for strategy 1 / strategy 2 X / Y finetuning subsets
   and sweep scripts under `scripts/md17_uracil/`, plus plotting and report files
   (`exp_report.md`, `exp_progress.md`, `figs/` in this task directory).

### Default pretraining configuration (unless changed)

- Backbone = R2 finetuning model config: hidden 64, 5 MP layers, cutoff 5.0 A,
  lmax 2, `conserve_ang_mom: true`, `o3_backend: e3nn`, `units: real`,
  `net_lin_mom/net_ang_mom = 0`.
- Geometry head defaults: `head_channels 64`, `head_hidden_channels 64`,
  `activation silu`, `pseudo_timestep 1.0`, signals `edge_vector`, `edge_length`,
  `three_body_angle` with weight 1, initial `tau = 4`, `v_scale = 0.1`.
- Pretraining validation: frames from `val.extxyz` (2579 transitions).

### Preliminary measurements on H200 (GPU 0)

- Pretraining step (R2 backbone + all three signal heads, forward+backward+Adam):
  bs 512 = 0.36 s/step, 21.8 GB peak; bs 1024 = 0.66 s/step, 43.4 GB peak
  (bs 64-256 measurements were contaminated by the GPU watchdog placeholder while it
  was releasing the card; the full utilisation benchmark will be done in phase A).
- Finetuning R2 at Y=100 (existing reproduction): 100 epochs = ~9.5 min per seed.
- Proposed grid (1 baseline + ~7 pretrained settings) x 5 Y x 3 seeds: estimated
  ~15-20 GPU-hours wall on 4 GPUs (~4-5 h), including pretraining.

</details>

# User Message 17-46 HKT
1. re-read the revised task.md, where pretraining strategy has been revised.
2. using first Y% in time order rather than random.
3. For smaller Y: just fixed epochs. still three seeds.
4. no need ADE/FDE curves over intermediate checkpoints. these two outputs are enough
5. check 1 first since pretraining strategy already changed.

# Agent Message 18-14 HKT

Re-read the revised task.md and your answers. Updated understanding:

| # | Topic | Resolved plan |
|---|---|---|
| 1 | Pretraining strategy | Strategy 1: first X% of the uracil subsampled training trajectory, X in {100, 60, 20} -> frames 0..N_X-1, N_X = 8026 / 4816 / 1605 (I read "training trajectory" as the 8026 downsampled frames of the 60% train split). Strategy 2: no pretraining baseline. |
| 2 | Finetuning Y% | First Y% training clips in time order -> transitions 5028 / 4028 / 3028 / 2028 / 1028 for Y = 100 / 80 / 60 / 40 / 20. |
| 3 | Finetuning budget & seeds | R2 recipe fixed: batch 128, lr 3e-3, 100 epochs for every Y; seeds 100 / 101 / 102. Existing R2 Y=100 baseline reused. |
| 4 | Outputs | (1) val loss vs finetuning steps per Y across pretraining settings; (2) test ADE/FDE at best val-loss checkpoint vs Y (plus val loss). No intermediate ADE/FDE curves. |
| 5 | Pretraining sweep | Phase A: short batch-size benchmark {128, 256, 512, 1024} to pick a high-GPU-utilization setting. Phase B: strategy 1 with X in {100, 60, 20} (default tau=4, v_scale=0.1, all three signals), hyperparameter variants (suggest tau in {1, 2, 3}, v_scale in {0.1, 0.5}), and baseline. Each pretraining setting is finetuned at all 5 Y, one Y finished before moving to the next Y. Fixed pretraining step budget (e.g. 4000 steps), best val-MSE checkpoint on val.extxyz. |

One check before I finalize and start: is "uracil subsampled training trajectory" the full 8026-frame downsampled training split (giving 8026 / 4816 / 1605 pretraining frames), or only the 5029 frames covered by the 5000 training clips (giving 5029 / 3017 / 1006)? Also confirm the hyperparameter variants or tell me which ones you want. Everything else is fixed as above.

## Details

<details>
<summary>Technical details</summary>

### Pretraining frame source

- Raw MD17 uracil: `data/md17/md17_uracil.npz`; downsampled every 10 raw 0.5 fs
  frames (dt = 5 fs), total 13377 frames. The 60% training split has frames
  0..8025 (8026 frames; `meta.json` `split_frames`).
- Velocities use the existing train-split definition: central difference of raw
  0.5 fs frames `(R[i+1]-R[i-1])/(2*0.5 fs)` (forward difference at frame 0), with
  raw index `i = 10*k`. This matches `prepare_data.py` and extends it from the
  5029 clip-covered frames to all 8026 training frames.
- Prefix length `N_X = round(8026 * X / 100)`: X=100 -> 8026, X=60 -> 4816,
  X=20 -> 1605. (Floor would give 8026 / 4815 / 1605; only the 60% point differs
  by one frame.)
- Current `data/md17/trajcast_uracil/train.extxyz` has 5028 transitions over
  unique frames 0..5028 covered by the 5000 training clips; it stays unchanged for
  finetuning. A separate pretraining dataset file/cache will hold the selected
  trajectory frames.

### Finetuning data

- Clips 0..N_Y-1 with N_Y = 5000*Y/100; covered unique frames 0..N_Y+28 ->
  N_Y+28 transitions (frames 0..N_Y+27 carry displacement/update velocity):
  5028 / 4028 / 3028 / 2028 / 1028 at Y = 100 / 80 / 60 / 40 / 20.
- Y=100 uses the full existing `train.extxyz`; subsets are contiguous prefixes.
- Evaluation protocol unchanged: 1000 test windows from `test_uracil.pt`,
  conditioning frames 0..9, 20-step deterministic rollout from frame 9, ADE/FDE.

### Pretraining and checkpoint transfer

- Pretraining validation: `val.extxyz` frames (2579 transitions; positions and
  velocities only, no labels needed).
- Pretraining backbone config = R2 finetuning config (hidden 64, 5 MP layers,
  cutoff 5.0 A, lmax 2, `conserve_ang_mom: true`, `o3_backend: e3nn`, `units: real`);
  geometry head defaults: `head_channels 64`, `head_hidden_channels 64`,
  `activation silu`, `pseudo_timestep 1.0`, all three signals weight 1.
- Transfer: `GeometryPretrainingModel.backbone_state_dict()` into finetuning
  `EfficientTrajCastModel`; skip buffers `rms_targets`, `mean_targets` and
  `avg_num_neighbors` so finetuning recomputes them from its own Y subset.
- Code additions: `training.pretrained_ckpt` loading, validation + per-signal MSE
  logging + best-checkpoint saving in `GeometryPretrainingTrainer`, data-selection
  helpers and sweep scripts under `scripts/md17_uracil/`.

### Preliminary timing (H200 GPU 0)

- Pretraining step: bs 512 = 0.36 s, 21.8 GB peak; bs 1024 = 0.66 s, 43.4 GB peak
  (bs 64-256 timings were contaminated by watchdog placeholder release; full
  utilisation benchmark will be run in phase A).
- Finetuning R2 at Y=100: ~9.5 min per 100-epoch seed.
- Estimated grid (baseline + ~5-8 pretrained settings) x 5 Y x 3 seeds:
  ~15-20 GPU-hours, ~4-5 h wall on 4 GPUs.

</details>

# User Message 18-16 HKT
5. iterating tau over 0, 1, 2. vscale is ok. there should be no default values of vscale and tau
other are acceptable.

# Agent Message 18-20 HKT - unread

Confirmed. Final sweep axes and plan:

| item | plan |
|---|---|
| tau | {0, 1, 2} |
| v_scale | {0.1, 0.5} |
| X (strategy 1) | {100, 60, 20} |
| grid | full cross product X x tau x v_scale = 18 pretraining configs; every config writes tau and v_scale explicitly, no library defaults used |
| baseline | strategy 2 (no pretraining), 1 arm |
| finetuning | all 19 arms x 5 Y x 3 seeds (100/101/102), R2 recipe (batch 128, lr 3e-3, 100 epochs); finish one Y before the next Y |
| outputs | (1) val loss vs finetuning steps per Y; (2) test ADE/FDE at best val-loss checkpoint vs Y |

Other points confirmed: trajectory = the 8026 downsampled frames of the 60% training split (X=100/60/20 -> 8026/4816/1605 frames); finetuning subsets = first Y% clips in time order; pretraining = fixed 4000 optimizer steps, one pretraining seed per setting, best val-MSE checkpoint on `val.extxyz` frames, transferred to finetuning.

Size check: 18 pretraining runs (~2 h wall on 4 GPUs) and 285 finetuning runs (~8 h wall on 4 GPUs). If this is too large, tell me which axis/levels to trim; otherwise I will finalize the task and start phase A.

## Details

<details>
<summary>Technical details</summary>

- Pretraining arms: `(X, tau, v_scale)` in `{100, 60, 20} x {0, 1, 2} x {0.1, 0.5}`
  = 18 configurations, each trained for 4000 optimizer steps with seed 100. Validation
  on `val.extxyz` frames every epoch (or a fixed interval if epoch cost is high);
  best val-MSE checkpoint saved for transfer.
- Phase A (GPU utilization): benchmark pretraining batch sizes {128, 256, 512, 1024}
  (and corresponding lr) for step time, peak memory and GPU utilization; choose the
  setting with high GPU utilization and good convergence for the 18-run grid. The
  benchmark uses explicit `tau=1, v_scale=0.1` (throughput only, not part of results).
- Backbone/head config: R2 model config (hidden 64, 5 MP layers, cutoff 5.0 A,
  lmax 2, `conserve_ang_mom: true`, `o3_backend: e3nn`, `units: real`); geometry head
  `head_channels 64`, `head_hidden_channels 64`, `activation silu`,
  `pseudo_timestep 1.0`, all three signals weight 1.
- Finetuning: 19 arms (18 pretrained + baseline) x 5 Y x 3 seeds = 285 runs; the
  Y=100 baseline seeds 100/101/102 reuse the existing R2 reproduction runs
  (`logs/trajcast_md17/R2_bs128_lr3e-3_s{100,101,102}`). Each run evaluates ADE/FDE
  on the 1000 test windows at its best val-loss checkpoint.
- Transfer loader will skip `rms_targets`, `mean_targets` and `avg_num_neighbors`
  buffers so finetuning recomputes normalization and neighbour count on its Y subset.
- Order of execution: phase A benchmark -> 18 pretraining runs -> for Y = 100, 80,
  60, 40, 20: all 19 arms x 3 seeds, finishing one Y before starting the next.

</details>

