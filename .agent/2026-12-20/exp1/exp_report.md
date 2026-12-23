# Experiment report: other MD17 molecules (exp1)

This report records the preparation, probe, pretraining and finetuning
experiments for the seven non-uracil MD17 molecules (aspirin, benzene, ethanol,
malonaldehyde, naphthalene, salicylic, toluene), replicating the uracil
geometry-pretraining study in `.agent/2026-12-20/pretrain`. Each molecule has
its own target figure comparing test ADE, test FDE and best validation loss
against finetuning data fraction Y for a no-pretraining baseline and a
pretrained method whose tau and v_scale are selected by the final-epoch
pretraining training loss.

Latest status: data prepared and verified for all seven molecules; per-molecule
GPU-utilization benchmarks finished; cosine learning-rate pilots running.

<details>
<summary>Details</summary>

## Data

All molecules use the GeoTDM MD17 split formula (`MD17Traj`: downsample every
10 raw 0.5 fs frames, 60/20/20 time split, span 30, 5000 train / 256 val / 1000
test windows) implemented in `scripts/md17_uracil/md17_splits.py`. Prepared
data live in `data/md17/trajcast_<mol>/` with `train.extxyz`, `val.extxyz`,
`test_<mol>.pt`, `pretrain_train.extxyz`, `meta.json` and processed graph
caches. Verification logs are in `logs/trajcast_exp1/prep/`.

| molecule | atoms | train split frames | train interval | Y=100 transitions | X=100/60/20 frames | val interval | val transitions | test interval |
|---|---|---|---|---|---|---|---|---|
| aspirin | 21 | 12706 | 2 | 10027 | 12706 / 7624 / 2541 | 16 | 4109 | 4 |
| benzene | 12 | 37679 | 7 | 35022 | 37679 / 22607 / 7536 | 48 | 12269 | 12 |
| ethanol | 9 | 33306 | 6 | 30023 | 33306 / 19984 / 6661 | 43 | 10994 | 11 |
| malonaldehyde | 9 | 59594 | 11 | 55018 | 59594 / 35756 / 11919 | 77 | 19664 | 19 |
| naphthalene | 18 | 19575 | 3 | 15026 | 19575 / 11745 / 3915 | 25 | 6404 | 6 |
| salicylic | 16 | 19213 | 3 | 15026 | 19213 / 11528 / 3843 | 24 | 6149 | 6 |
| toluene | 15 | 26567 | 5 | 25024 | 26567 / 15940 / 5313 | 34 | 8699 | 8 |

Finetuning Y subset transitions `(N_Y-1)*interval + 29` with
`N_Y = round(5000*Y/100)`:

| molecule | Y=100 | Y=80 | Y=60 | Y=40 | Y=20 |
|---|---|---|---|---|---|
| aspirin | 10027 | 8027 | 6027 | 4027 | 2027 |
| benzene | 35022 | 28022 | 21022 | 14022 | 7022 |
| ethanol | 30023 | 24023 | 18023 | 12023 | 6023 |
| malonaldehyde | 55018 | 44018 | 33018 | 22018 | 11018 |
| naphthalene | 15026 | 12026 | 9026 | 6026 | 3026 |
| salicylic | 15026 | 12026 | 9026 | 6026 | 3026 |
| toluene | 25024 | 20024 | 15024 | 10024 | 5024 |

Verification results: `prepare_data.py` matched GeoTDM saved split tensors for
aspirin (`max_abs_diff_centered <= 4.8e-7`); uracil defaults also reproduced
the existing uracil files byte-for-byte in a dry run. No GeoTDM split tensors
exist for the other six molecules, so their deterministic split parameters
were checked by unit tests and data invariants (`verify_data.py`: all data
checks passed for every molecule). Observation: raw MD17 benzene velocities
imply ~48.2 K versus ~500 K for the other molecules, recorded in the prepared
`meta.json` and verification logs.

## Probe (Phase A per molecule)

Per-molecule GPU utilization benchmark (`bench_pretrain_util_mol.py`, X=100
pretraining dataset, tau=1, v_scale=0.1; 4 warmup + 10 timed steps; results in
`logs/trajcast_exp1/probe/bench_<mol>_{w0,w8}.json`):

| molecule | bs512 w0 step / util / mem | bs512 w8+pin step / util / mem | bs1024 w0 step / util / mem |
|---|---|---|---|
| aspirin | 0.697 s / 96.1% / 44.5 GB | 0.676 s / 99.3% / 44.5 GB | 1.274 s / 98.2% / 88.8 GB |
| benzene | 0.352 s / 93.1% / 20.1 GB | 0.334 s / 97.8% / 20.1 GB | 0.661 s / 97.0% / 40.1 GB |
| ethanol | 0.233 s / 89.8% / 12.1 GB | 0.216 s / 95.4% / 12.1 GB | 0.453 s / 95.1% / 23.8 GB |
| malonaldehyde | 0.232 s / 97.0% / 12.1 GB | 0.214 s / 97.0% / 12.1 GB | 0.430 s / 91.5% / 23.8 GB |
| naphthalene | 0.592 s / 100.0% / 37.7 GB | 0.571 s / 99.5% / 37.7 GB | 1.146 s / 97.3% / 75.2 GB |
| salicylic | 0.505 s / 94.0% / 31.2 GB | 0.486 s / 98.6% / 31.2 GB | 0.976 s / 95.9% / 62.2 GB |
| toluene | 0.470 s / 94.1% / 28.9 GB | 0.452 s / 92.2% / 28.9 GB | 0.907 s / 93.6% / 57.6 GB |

Selected pretraining setting for every molecule: batch 512, `num_workers 8`,
`pin_memory true`, cosine `CosineAnnealingLR` per optimizer step
(`T_max=5000`, `eta_min=1e-5`), 5000 steps, seed 100, evaluation every 400
steps, log every 100, validation batch 512 (reference uracil cosine recipe).
LR pilots (X=100, tau=1, v_scale=0.1, batch 512, 1500 steps, eval every 300,
T_max=5000, eta_min=1e-5) final validation loss at step 1500:

| molecule | lr=1e-3 | lr=1e-4 | selected |
|---|---|---|---|
| aspirin | 7.864 | 8.801 | 1e-3 |
| benzene | 5.854 | 7.499 | 1e-3 |
| ethanol | 3.624 | 4.038 | 1e-3 |
| malonaldehyde | 4.474 | 5.052 | 1e-3 |
| naphthalene | 7.491 | 8.282 | 1e-3 |
| salicylic | 7.130 | 8.113 | 1e-3 |
| toluene | 6.868 | 7.648 | 1e-3 |

lr=1e-3 has the lower final validation loss for every molecule, so starting
lr=1e-3 is used for all 18-arm pretraining sweeps (matching the reference
cosine choice). Summary JSON: `logs/trajcast_exp1/probe/probe_summary.json`.

## Pretraining

Per molecule `(X, tau, v_scale)` in
`{100,60,20} x {0,1,2} x {0.1,0.5}` = 18 cosine arms, exp names
`PT_cos_<mol>_X<X>_tau<tau>_vs<0p1|0p5>`. Validation on `<mol>_val` is logged
in `metrics.json`; the transferred weights are the **final-epoch model**
(`final_model.pt`, step 5000), and the selection score is the final-epoch
pretraining training loss (`metrics.json.eval_history[-1].train_loss`). No
best-backbone checkpoint is written for exp1 to save disk. Runs execute on the
five remote H200 machines (14 GPUs) via `remote_worker.py` /
`queue_jobs.py` / `launch_workers.sh` using shared repo, venv, and storage;
offline wandb is enabled.

## Finetuning

Arms per molecule: 18 cosine-pretrained arms + baseline `base` = 19 arms x
Y `{100,80,60,40,20}` x seeds `{100,101,102}` = 285 runs per molecule (1995
total). Recipe fixed to reference R2: `EfficientTrajCastModel`, batch 128,
lr 3e-3, Adam amsgrad, max_grad_norm 0.5, scheduler none, 100 epochs, MSE on
displacements + update velocities, validation on `<mol>_val` (val batch 1024)
each epoch, best validation-loss weights evaluated on 1000 test windows.
Pretrained arms load `final_model.pt` via `training.pretrained_ckpt`;
disk-light mode (`--no-save-checkpoints --no-save-final-model
--eval-after-train`) keeps the best state in memory, evaluates in process, and
writes only small logs/config/`eval.json`/`tb_log`/offline wandb files.
Exp names `ft_<mol>_<arm>_Y<Y>_s<seed>` under `logs/trajcast_md17/`.

## Target figures and selection

For each molecule the figure
`figs/finetune_metrics_vs_Y_cosine_with_baseline_log_selected_tau_vscale_<mol>.png`
has 3 rows (Test ADE, Test FDE, Best validation loss) x 3 columns
(X=100/60/20 vs Y=20..100), log y-axis, black baseline and blue "ours".
For each `(molecule, X, Y)` the arm among the six `(tau, v_scale)` cosine arms
with the smallest final-epoch pretraining training loss is selected (same arm
across Y at fixed X because pretraining is shared across Y; ties break on
smaller tau then v_scale). Curves show 3-seed means with error bars; seeds
with exploded/NaN rollouts are excluded from plot means (valid seeds first,
same convention as reference) and raw values are preserved in results JSON.

## Results

[PENDING]

## Figures and explanations

[PENDING]

</details>
