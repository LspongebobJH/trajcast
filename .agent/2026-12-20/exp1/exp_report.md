# Experiment report: other MD17 molecules (exp1)

This report records the preparation, probe, pretraining and finetuning
experiments for the seven non-uracil MD17 molecules (aspirin, benzene, ethanol,
malonaldehyde, naphthalene, salicylic, toluene), replicating the uracil
geometry-pretraining study in `.agent/2026-12-20/pretrain`. Each molecule has
its own target figure comparing test ADE, test FDE and best validation loss
against finetuning data fraction Y for a no-pretraining baseline and a
pretrained method whose tau and v_scale are selected by the final-epoch
pretraining training loss.

Latest status (2026-12-23 15:45 HKT): scope reduced by user email 14-00 to
**aspirin and salicylic only with v_scale=0.1** and **10 working GPUs**
(chem4b left free). All 18 desired pretraining runs are DONE with finite
final models; the 300-run finetuning queue is running with 2 workers/GPU on
10 GPUs (19 running, 281 pending at launch).

<details>
<summary>Details</summary>

## Scope update (2026-12-23 14-00 HKT email)

User email `emails/2026-12-23/task.md` reduced the experiment:

- molecules only `aspirin` and `salicylic`;
- `v_scale` only `0.1` (so per molecule: 3 X × 3 tau × 1 v_scale = 9
  pretraining arms + baseline = 10 finetuning arms; 18 pretraining runs and
  300 finetuning runs total);
- only 10 GPUs working (chem4a 4 GPUs + ai2a/ai2b/ai2c 2 GPUs each);
  `chem4b` (4 GPUs) stopped and left free:
  `ssh -CAXY -i ~/.ssh/id_pjlab_1 train-88118853-6w7vc.lijiahang.ailab-chemagent.pod@h.pjlab.org.cn`;
- out-of-scope pending jobs moved to
  `logs/trajcast_exp1/queues/pretrain/cancelled/` and running out-of-scope
  jobs killed (recorded in `deprecated.md`).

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

## Time estimation

Measured/estimated runtime budget (HKT; updated 2026-12-23 13:52 while
pretraining is running):

### Pretraining

Per-run duration = 5000 steps x measured bs512 + 8 workers + pinned-memory
step time from the per-molecule benchmark, plus ~3% for validation:

| molecule | step time (s) | per-run time | 18-run GPU-h |
|---|---|---|---|
| aspirin | 0.676 | 58.0 min | 17.4 |
| benzene | 0.334 | 28.6 min | 8.6 |
| ethanol | 0.216 | 18.6 min | 5.6 |
| malonaldehyde | 0.214 | 18.4 min | 5.5 |
| naphthalene | 0.571 | 49.0 min | 14.7 |
| salicylic | 0.486 | 41.7 min | 12.5 |
| toluene | 0.452 | 38.8 min | 11.6 |

Total 126 runs = 75.9 GPU-h. Perfect packing on 14 GPUs = 5.42 h; queue-order
list scheduling with 14 workers = 5.65 h. Pretraining started 13:16 HKT, so
estimated completion ~18:54 HKT if no failures/retries (first wave aspirin
X=100 arms ~0.67 s/step, running as expected).

### Finetuning

Estimate from 1995 runs (57 arm-seed pairs x 5 Y x 7 molecules): train
batches/epoch from `(N_Y-1)*interval+29` transitions / 128; validation batches
`ceil(val_transitions/1024)` every epoch; 100 epochs. Per-batch time assumed
0.16 s for training and 0.055 s for validation at uracil edge density, scaled
by molecule edges/atom relative to uracil (10.67); evaluation ~1 min/run.
Excludes model-init/dataloader startup (~5-10 s/run).

| molecule | Y=100 train batches | val batches | est. GPU-h | est. avg run |
|---|---|---|---|---|
| aspirin | 79 | 5 | 90.1 | 19.0 min |
| benzene | 274 | 12 | 225.1 | 47.4 min |
| ethanol | 235 | 11 | 142.4 | 30.0 min |
| malonaldehyde | 430 | 20 | 256.7 | 54.0 min |
| naphthalene | 118 | 7 | 131.6 | 27.7 min |
| salicylic | 118 | 7 | 120.2 | 25.3 min |
| toluene | 196 | 9 | 190.6 | 40.1 min |

Total estimated ~1157 GPU-h: ~3.44 days wall on 14 GPUs with one worker per
GPU, ~1.72 days ideal with 2 concurrent workers per GPU (to be calibrated on
the H200s after pretraining; memory per finetuning process is roughly
3-12 GB depending on molecule, so 2+ per GPU is feasible). Actual per-molecule
step timings will be measured from early runs and this table will be updated.

### Combined per-molecule time (pretrain + finetune)

Pretrain = 18 runs (per-run time above, including ~3% eval overhead);
finetune = 285 runs (estimate above). Wall-time columns assume the molecule is
the only one running on the 14 GPUs; share is its fraction of the total
~1232.7 GPU-h.

| molecule | pretrain GPU-h | finetune GPU-h | total GPU-h | share | wall 14 GPUs (1/GPU) | wall 14 GPUs (2/GPU ideal) |
|---|---:|---:|---:|---:|---:|---:|
| aspirin | 17.4 | 90.1 | 107.5 | 8.7% | 0.32 d | 0.16 d |
| benzene | 8.6 | 225.1 | 233.7 | 19.0% | 0.70 d | 0.35 d |
| ethanol | 5.6 | 142.4 | 148.0 | 12.0% | 0.44 d | 0.22 d |
| malonaldehyde | 5.5 | 256.7 | 262.2 | 21.3% | 0.78 d | 0.39 d |
| naphthalene | 14.7 | 131.6 | 146.3 | 11.9% | 0.44 d | 0.22 d |
| salicylic | 12.5 | 120.2 | 132.7 | 10.8% | 0.40 d | 0.20 d |
| toluene | 11.6 | 190.6 | 202.3 | 16.4% | 0.60 d | 0.30 d |
| **total** | **75.9** | **1156.7** | **1232.7** | 100% | **3.67 d** | **1.83 d** |

Per-molecule total time is dominated by finetuning (84–98% of each molecule's
GPU-h); malonaldehyde and benzene are the largest (262.2 and 233.7 GPU-h)
because of their large GeoTDM train/val transition counts.

### Reduced-scope wall time (aspirin + salicylic, v_scale=0.1, 10 GPUs)

Recomputed after the 14-00 HKT email (molecules aspirin/salicylic only,
v_scale=0.1 only; 9 pretraining arms + baseline per molecule):

| molecule | pretrain runs | pretrain GPU-h | finetune runs | finetune GPU-h | total GPU-h | wall 10 GPUs (1/GPU) | wall 10 GPUs (2/GPU ideal) |
|---|---:|---:|---:|---:|---:|---:|---:|
| aspirin | 9 | 8.70 | 150 | 47.40 | 56.10 | — | — |
| salicylic | 9 | 6.25 | 150 | 63.27 | 69.52 | — | — |
| **total** | **18** | **14.96** | **300** | **110.67** | **125.63** | **12.73 h (0.53 d)** | **6.52 h (0.27 d)** |

- Pretraining wall (list schedule on 10 GPUs): 1.66 h total (per-run 58.0 min
  aspirin, 41.7 min salicylic). Finetuning list schedule on 10 GPUs: 11.07 h
  with 1 worker/GPU (ideal 11.07 h; total 110.67 GPU-h / 10), or 5.56 h with
  2 workers/GPU (20 workers; ideal scaling).
- Per-run finetuning estimates (aspirin Y=100/80/60/40/20): 30.4/24.6/19.1/13.3/7.5
  min; salicylic: 40.9/32.9/25.3/17.7/9.7 min.
- **2-workers/GPU calibration (15:08 HKT, chem4a GPU0)**: aspirin Y20 bs128
  lr3e-3 2 epochs; single run wall 74.0 s / epoch [15.29, 12.09] s; pair run
  wall 86.1 s / epoch [[18.66, 16.90], [18.17, 16.91]] s; peak GPU memory
  96,495 MiB (< 143.8 GB); two-job throughput vs single = 1.37x. **Feasible;
  finetuning will use 2 workers/GPU.** Revised finetune wall = 110.67 GPU-h /
  (10 x 1.37) = 8.08 h (vs 11.07 h at 1/GPU); total reduced package = 1.66 h
  pretrain + 8.08 h finetune = 9.74 h; remaining after pretraining ~8.6 h.
  Calibration JSON: `logs/trajcast_exp1/probe/wpg_calibration.json`.
- Current progress at 15:12 HKT: 17/18 desired pretraining arms DONE with
  finite `final_model.pt`; only `PT_cos_salicylic_X20_tau2_vs0p1` running
  (step 1200/5000); ETA ~15:44 HKT. Anomaly: aspirin X20 v_scale=0.1 arms
  finished with exploded validation losses while train loss decreased (finite
  weights; see `emails/2026-12-23/aspirin-x20-val-explosion.md`).
- Free machine: `chem4b` = `train-88118853-6w7vc.lijiahang.ailab-chemagent.pod@h.pjlab.org.cn`
  (4 GPUs) with 0 workers / 0 exp processes verified.
- Persistent 5-minute heartbeat daemon: `heartbeat_daemon.py` (pid file
  `logs/trajcast_exp1/heartbeat_daemon.pid`, log
  `logs/trajcast_exp1/heartbeat.log`, latest
  `logs/trajcast_exp1/heartbeat_latest.txt`; stop with
  `touch logs/trajcast_exp1/heartbeat.stop`).
- Old full-scope time tables above are superseded for the current task but
  kept as historical estimates.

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
