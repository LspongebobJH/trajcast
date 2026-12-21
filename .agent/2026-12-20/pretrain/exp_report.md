# Experiment report: TrajCast geometry-dynamics-coupling pretraining

This report lists the complete plan, settings, experiment names, pretraining
metrics and finetuning results for self-supervised geometry pretraining of
TrajCast on MD17 uracil, followed by conditional-generation finetuning.

## Current status

- **2026-12-21 21-58 HKT**: user requested a cosine-LR repeat of the pretraining
  set (email `emails/2026-12-21/add_lr_scheduler.md`, 21-54): added
  `--scheduler cosine` (`CosineAnnealingLR` per-step, fixed `T_max=4000`,
  `eta_min=1e-5`, base lr 1e-2) to `train_pretrain.py`, a unit test, the
  `PT_cos_*` sweep launcher, and constant/cosine-aware finetuning/plot scripts.
  Cosine sweep will start after the current constant-lr sweep finishes (~22:25
  HKT); finetuning sweep now covers 37 arms (18 constant + 18 cosine + baseline).
- **2026-12-21 21-50 HKT**: implementation + tests complete; Phase A selected
  pretraining setting batch 512 / lr 1e-2 / workers 8 / pinned memory (96.2%
  mean GPU util). Pretraining sweep: **12/18 runs DONE** (all X=100 and X=60
  configs; best val MSE 0.445–0.635); wave 4 (X20 tau0/tau1, 4 jobs) running,
  wave 5 (X20 tau2, 2 jobs) queued. Finetuning sweep not started yet. No failed
  pretraining runs; occasional huge training-batch losses were observed in
  several runs while validation stayed finite and best checkpoints improved.

## Plan

- **Goal**: test whether self-supervised geometry-dynamics-coupling pretraining
  helps TrajCast converge faster with fewer finetuning steps and less finetuning
  data on uracil conditional generation.
- **Pretraining strategy 1**: first X% of the downsampled (5 fs) uracil training
  trajectory, `N_X = round(8026 * X / 100)` frames:
  - X=100 -> 8026 frames, X=60 -> 4816 frames, X=20 -> 1605 frames.
- **Pretraining strategy 2**: no pretraining baseline.
- **Pretraining hyperparameter grid**: full cross product
  `X x tau x v_scale` = `{100, 60, 20} x {0, 1, 2} x {0.1, 0.5}` = 18
  configurations; every config writes `tau` and `v_scale` explicitly (no
  defaults).
- **Cosine-LR repeat (21-54 HKT request)**: same 18 configurations with fixed
  cosine schedule `CosineAnnealingLR` stepped per optimizer step, `T_max=4000`,
  `eta_min=1e-5`, base lr 1e-2, no warmup; exp names `PT_cos_X...` (18 more
  pretraining runs, 36 total).
- **Finetuning**: first Y% of training clips in time order, Y in
  {100, 80, 60, 40, 20}; R2 recipe fixed (batch 128, lr 3e-3, 100 epochs);
  seeds 100/101/102; one Y finished before moving to the next Y.
- **Required outputs**:
  1. For the same Y, compare finetuning loss curves across pretraining settings
     (hyperparameter sweep and strategy sweep): `figs/val_loss_Y{Y}.png`.
  2. X-axis Y, Y-axis finetuning metric across pretraining settings:
     `figs/finetune_metrics_vs_Y.png` (ADE, FDE, best val loss).
  - Additional: pretraining validation MSE curves/table
    (`figs/pretrain_val_mse.png`) and `figs/results.json`.

## Shared settings (all experiments)

### Data

| item | value |
|---|---|
| molecule | uracil (MD17), `data/md17/md17_uracil.npz`, 12 atoms with H |
| downsampling | every 10 raw 0.5 fs frames -> dt = 5 fs; 13377 downsampled frames |
| train split | first 60% = 8026 downsampled frames (indices 0..8025) |
| val split | 2675 downsampled frames; prepared validation windows cover frames 0..2578 |
| test | 1000 windows of 30 frames (`test_uracil.pt`) |
| pretraining data file | `data/md17/trajcast_uracil/pretrain_train.extxyz` (8026 frames, positions + train-split velocities; verified against `train.extxyz` prefix: max pos diff 0.0, max vel diff 4.42e-16, T=499.9 K) |
| finetuning data file | `data/md17/trajcast_uracil/train.extxyz` (5028 transitions over unique frames 0..5028) |
| finetuning Y subsets | first `N_Y=5000*Y/100` clips -> `N_Y+28` transitions: 5028/4028/3028/2028/1028 (frames 0..N_Y+27), via `AtomicGraphDataset(subset_size=N_Y+28)` |
| pretraining validation | `val.extxyz` (2579 graphs) |
| finetuning validation | `val.extxyz` (2579 transitions) |
| evaluation | 1000 test windows, conditioning frames 0..9, 20-step deterministic rollout from frame 9, ADE/FDE (same as TrajCast reproduction) |

### Model and pretraining

| item | value |
|---|---|
| backbone | `EfficientTrajCastModel` R2 config: hidden 64, 5 MP layers, cutoff 5.0 A, lmax 2, edge/vel MLP 3x64 SiLU, `conserve_ang_mom: true`, `o3_backend: e3nn`, `units: real`, `net_lin_mom/net_ang_mom = 0` |
| geometry head | `GeometryPretrainingModel`: `head_channels 64`, `head_hidden_channels 64`, `activation silu`, `pseudo_timestep 1.0`, signals `edge_vector`, `edge_length`, `three_body_angle` weight 1 |
| pretraining budget | fixed 4000 optimizer steps, eval every 400 steps, seed 100, best val-MSE backbone checkpoint saved, per-signal train/val MSE logged |
| transfer | `logs/trajcast_pretrain/PT_<arm>/best_backbone.pt` loaded by finetuning `Trainer` via `training.pretrained_ckpt`, skipping `rms_targets`, `mean_targets`, `avg_num_neighbors` and `_conservation.*` buffers |

### Finetuning

| item | value |
|---|---|
| recipe | R2: `EfficientTrajCastModel`, batch 128, lr 3e-3, Adam amsgrad, max_grad_norm 0.5, scheduler none, 100 epochs, MSE on displacements + update velocities, val batch 1024 every epoch, best checkpoint by val loss |
| arms | 18 pretrained arms `X{X}_tau{T}_vs{V}` + baseline `base` (no pretraining) |
| seeds | 100, 101, 102 |
| exp names | `logs/trajcast_md17/ft_{arm}_Y{Y}_s{seed}/`; baseline Y=100 seeds reuse `R2_bs128_lr3e-3_s{100,101,102}` |
| wandb | entity `mr_spongebob`; pretraining project `trajcast_pretrain`, finetuning project `trajcast_md17` (run name = exp name) |

### Pretraining grid (18 configurations)

Status column: best validation total MSE at the best-checkpoint step (val batch
512, eval every 400 steps, 4000 steps).

| arm | X | frames | tau | v_scale | exp name | status / best val MSE |
|---|---|---|---|---|---|---|
| X100_tau0_vs0.1 | 100 | 8026 | 0 | 0.1 | `PT_X100_tau0_vs0.1` | DONE 21:01, 0.4922 @4000 |
| X100_tau0_vs0.5 | 100 | 8026 | 0 | 0.5 | `PT_X100_tau0_vs0.5` | DONE 21:01, 0.4510 @4000 |
| X100_tau1_vs0.1 | 100 | 8026 | 1 | 0.1 | `PT_X100_tau1_vs0.1` | DONE 21:01, 0.4997 @4000 |
| X100_tau1_vs0.5 | 100 | 8026 | 1 | 0.5 | `PT_X100_tau1_vs0.5` | DONE 21:01, 0.4448 @4000 |
| X100_tau2_vs0.1 | 100 | 8026 | 2 | 0.1 | `PT_X100_tau2_vs0.1` | DONE 21:24, 0.4900 @3600 |
| X100_tau2_vs0.5 | 100 | 8026 | 2 | 0.5 | `PT_X100_tau2_vs0.5` | DONE 21:24, 0.4642 @4000 |
| X60_tau0_vs0.1 | 60 | 4816 | 0 | 0.1 | `PT_X60_tau0_vs0.1` | DONE 21:23, 0.5182 @4000 |
| X60_tau0_vs0.5 | 60 | 4816 | 0 | 0.5 | `PT_X60_tau0_vs0.5` | DONE 21:23, 0.5366 @3600 |
| X60_tau1_vs0.1 | 60 | 4816 | 1 | 0.1 | `PT_X60_tau1_vs0.1` | DONE 21:45, 0.4706 @4000 |
| X60_tau1_vs0.5 | 60 | 4816 | 1 | 0.5 | `PT_X60_tau1_vs0.5` | DONE 21:45, 0.4950 @4000 |
| X60_tau2_vs0.1 | 60 | 4816 | 2 | 0.1 | `PT_X60_tau2_vs0.1` | DONE 21:45, 0.6348 @3200 |
| X60_tau2_vs0.5 | 60 | 4816 | 2 | 0.5 | `PT_X60_tau2_vs0.5` | DONE 21:45, 0.5010 @3200 |
| X20_tau0_vs0.1 | 20 | 1605 | 0 | 0.1 | `PT_X20_tau0_vs0.1` | running (wave 4, started 21:45) |
| X20_tau0_vs0.5 | 20 | 1605 | 0 | 0.5 | `PT_X20_tau0_vs0.5` | running (wave 4, started 21:45) |
| X20_tau1_vs0.1 | 20 | 1605 | 1 | 0.1 | `PT_X20_tau1_vs0.1` | running (wave 4, started 21:45) |
| X20_tau1_vs0.5 | 20 | 1605 | 1 | 0.5 | `PT_X20_tau1_vs0.5` | running (wave 4, started 21:45) |
| X20_tau2_vs0.1 | 20 | 1605 | 2 | 0.1 | `PT_X20_tau2_vs0.1` | queued (wave 5) |
| X20_tau2_vs0.5 | 20 | 1605 | 2 | 0.5 | `PT_X20_tau2_vs0.5` | queued (wave 5) |

### Cosine-LR repeat grid (18 configurations)

Same X / frames / tau / v_scale as the table above; exp name
`PT_cos_X{X}_tau{tau}_vs{tag}`; scheduler `CosineAnnealingLR` per optimizer step
with `T_max=4000`, `eta_min=1e-5`, base lr 1e-2, 4000 steps, eval every 400,
seed 100. All 18 arms are queued after the constant-lr sweep; finetuning
checkpoints will be `logs/trajcast_pretrain/PT_cos_.../best_backbone.pt`.

### Finetuning run matrix

- For each Y in {100, 80, 60, 40, 20}: 37 arms (18 constant-lr pretrained + 18
  cosine-lr pretrained + baseline) x 3 seeds = 111 runs. Baseline Y=100 seeds
  100/101/102 map to existing `logs/trajcast_md17/R2_bs128_lr3e-3_s{100,101,102}`
  (reused).
- New runs: 552 (36 pretrained arms x 15 runs + baseline x 12 runs at Y<100;
  3 baseline Y=100 seeds reused).
- Naming: `ft_{arm}_Y{Y}_s{seed}` where `arm` is `base`,
  `X{X}_tau{T}_vs{0p1|0p5}`, or `cos_X{X}_tau{T}_vs{0p1|0p5}`.
  All pretrained arms pass `--pretrained-ckpt
  logs/trajcast_pretrain/PT_<arm>/best_backbone.pt`.

### Phase A (GPU-utilization tuning)

`bench_pretrain_util.py` (GPU0 H200, R2 backbone + all geometry heads, explicit
tau=1, v_scale=0.1, X=100 dataset; 4 warmup + 10 timed steps; nvidia-smi sampled
every 0.2 s):

| batch | loader | step s | samples/s | peak GB | util mean/median % |
|---|---|---|---|---|---|
| 128 | workers 0 | 0.217 | 589 | 5.19 | 47.9 / 51 |
| 256 | workers 0 | 0.243 | 1053 | 10.08 | 66.6 / 73 |
| 512 | workers 0 | 0.371 | 1380 | 20.01 | 84.5 / 97 |
| 1024 | workers 0 | 0.686 | 1493 | 39.86 | 86.2 / 100 |
| 128 | workers 4 + pin | 0.214 | 599 | 5.19 | 52.0 / 50.5 |
| 256 | workers 4 + pin | 0.233 | 1097 | 10.08 | 80.3 / 75 |
| 512 | workers 4 + pin | 0.344 | 1486 | 20.02 | 92.1 / 96.5 |
| 1024 | workers 4 + pin | 0.674 | 1520 | 39.85 | 88.6 / 100 |
| **512** | **workers 8 + pin** | **0.332** | **1541** | **20.02** | **96.2 / 100** |

Selected pretraining setting: batch 512, `num_workers 8`, `pin_memory true`
(96.2% mean / 100% median GPU utilization, 20 GB memory; bs1024 has the same
sample throughput at ~2x time per fixed optimizer step). Learning-rate pilots at
batch 512 (X=100, tau=1, v_scale=0.1, wandb disabled):

| lr | 300-step val | 600-step val | 900-step val | 1200-step val |
|---|---|---|---|---|
| 1e-3 | 6.531 | - | - | - |
| 3e-3 | 6.032 | 5.981 | 5.958 | 5.858 |
| 6e-3 | 6.007 | 6.261 | - | - |
| **1e-2** | **6.087** | **5.989** | **3.478** | **1.436** |
| 1.2e-2 | 6.181 | - | - | - |

Selected pretraining optimizer setting: **lr 1e-2** (fastest val-MSE drop at
bs512; 1200-step val 1.4365 vs 5.8579 for lr 3e-3), Adam amsgrad, max_grad_norm
1.0, fixed 4000 steps, eval every 400 steps (val batch 512), log every 100,
seed 100, per-signal train/val MSE logged.

## Results

To be filled after the pretraining and finetuning sweeps complete.

## Figures and explanations

To be filled at the end; expected files:
- `figs/val_loss_Y{100,80,60,40,20}.png` (output 1)
- `figs/finetune_metrics_vs_Y.png` (output 2)
- `figs/pretrain_val_mse.png` (additional pretraining metrics)
- `figs/results.json` (all curves/metrics)

<details>
<summary>Details</summary>

### Run bookkeeping

- Pretraining: `logs/trajcast_pretrain/<exp>/` contains `config_input.yaml`,
  `config.yaml`, `train.log`, `logs/log_*.txt`, `wandb/`, `metrics.json`,
  `best_backbone.pt`, `final_model.pt`, `status.txt`.
- Finetuning: `logs/trajcast_md17/<exp>/` contains `config_input.yaml`,
  `config.yaml`, `train.log`, `logs/log_*.txt`, `tb_log/`, `checkpoints/`,
  `model_params.pt`, `wandb/`, `eval.log`, `eval.json`, `status.txt`.
- Analysis: `.agent/2026-12-20/pretrain/plot_results.py` reads these files and
  writes figures + `figs/results.json`.
- Unit test logs: `logs/trajcast_pretrain/prep/tests_focused.log`,
  `logs/trajcast_pretrain/prep/tests_full.log`.

</details>
