# Experiment report: TrajCast conditional generation on MD17 uracil

This report lists every experiment, its settings and all of its results. It is updated
when an experiment starts or finishes.

## Target

| molecule | task | ADE ↓ | FDE ↓ |
|---|---|---|---|
| uracil | conditional generation (10 given frames, 20 predicted frames; GeoTDM paper Table 3) | 0.074 | 0.099 |

## Experiments

| ID | batch | lr | epochs | GPUs | started (HKT) | finished | status |
|---|---|---|---|---|---|---|---|
| P1 | 128 | 1e-3 | 20 | 1 | 2026-12-18 22:31 | 2026-12-18 22:33 | pilot done |
| P2 | 256 | 1.4e-3 | 20 | 1 | 2026-12-18 22:31 | 2026-12-18 22:33 | pilot done |
| P3 | 512 | 2e-3 | 20 | 1 | 2026-12-18 22:31 | 2026-12-18 22:33 | pilot done |
| P4 | 1024 | 2.8e-3 | 20 | 1 | 2026-12-18 22:31 | 2026-12-18 22:33 | pilot done |
| Q1 | 128 | 3e-3 | 40 | 1 | 2026-12-18 22:34 | 2026-12-18 22:38 | pilot done |
| Q2 | 256 | 4e-3 | 40 | 1 | 2026-12-18 22:34 | 2026-12-18 22:38 | pilot done |
| Q3 | 512 | 8e-3 | 40 | 1 | 2026-12-18 22:34 | 2026-12-18 22:37 | pilot done |
| Q4 | 1024 | 1.6e-2 | 40 | 1 | 2026-12-18 22:34 | 2026-12-18 22:37 | pilot done |
| R1_s100..s102 | 128 | 1e-3 | 100 | 1 each | | | queued |
| R2_s100..s102 | 128 | 3e-3 | 100 | 1 each | | | queued |
| R3_s100..s102 | 512 | 8e-3 | 100 | 1 each | | | queued |
| R4_s100..s102 | 1024 | 1.6e-2 | 100 | 1 each | | | queued |

## Results

| ID | seed | ADE ↓ | FDE ↓ | NaN windows | val loss (last) | note |
|---|---|---|---|---|---|---|
| GeoTDM paper (reference) | – | 0.074 | 0.099 | – | – | K=5 probabilistic samples |
| P1 | 100 | 0.3520 ± 0.0552 | 0.6588 ± 0.1290 | 0 / 1000 | 0.110 | 20 ep, bs128 lr1e-3 |
| P2 | 100 | 0.3981 ± 0.0495 | 0.7122 ± 0.1014 | 0 / 1000 | 0.170 | 20 ep, bs256 lr1.4e-3 |
| P3 | 100 | 0.4542 ± 0.0482 | 0.8204 ± 0.0984 | 0 / 1000 | 0.288 | 20 ep, bs512 lr2e-3 |
| P4 | 100 | 0.4785 ± 0.0355 | 0.8542 ± 0.0649 | 0 / 1000 | 0.537 | 20 ep, bs1024 lr2.8e-3 |
| Q1 | 100 | **0.0629 ± 0.0094** | **0.0962 ± 0.0219** | 0 / 1000 | 0.025 | 40 ep, bs128 lr3e-3 |
| Q2 | 100 | 0.0663 ± 0.0106 | 0.1006 ± 0.0241 | 0 / 1000 | 0.028 | 40 ep, bs256 lr4e-3 |
| Q3 | 100 | 0.0725 ± 0.0107 | 0.1075 ± 0.0255 | 0 / 1000 | 0.033 | 40 ep, bs512 lr8e-3 |
| Q4 | 100 | 0.0850 ± 0.0116 | 0.1268 ± 0.0274 | 0 / 1000 | 0.041 | 40 ep, bs1024 lr1.6e-2 |

<details>
<summary>Details</summary>

### Common setting

- Code: TrajCast repo (branch `jiahang`, commit includes wandb logging and torch 2.8 load fix), Python 3.13 `.venv` synced from `pyproject.toml` (torch 2.8.0+cu128, torch-geometric 2.8.1, e3nn 0.6.0, ase 3.30.0, wandb 0.31.3).
- Model: `EfficientTrajCastModel` with cutoff 5.0 Å, 8 edge RBF, 8 velocity RBF, `vel_max` 0.2, `max_rotation_order` 2, 64 hidden channels, 5 MP layers, 3×64 MLP SiLU, `conserve_ang_mom: true`, `o3_backend: e3nn`, precision 32 (3,087,528 parameters).
- Data: MD17 uracil (`data/md17/md17_uracil.npz`), hydrogens included, downsampled every 10 raw 0.5 fs frames (Δt = 5 fs), GeoTDM 60/20/20 time split. Windows match GeoTDM saved splits (`max_abs_diff_centered = 2.4e-7`): train 5000 windows (unique frames 0..5028 → 5028 transitions), val 256 windows (frames 0..2579 → 2579 transitions), test 1000 windows (30 frames each). Velocities: central difference of raw 0.5 fs frames at downsampled frame times (forward at chunk start); kinetic temperature ≈ 500 K. Frame 9 velocity uses only raw frames before downsampled frame 10.
- Training: Adam (amsgrad True), MSE on displacements and update velocities, max_grad_norm 0.5, constant LR (`scheduler: none`), seed 100/101/102, validation every epoch on full val set (batch 1024), `best_model_epoch-*.pt` by val loss; all runs log to wandb project `trajcast_md17`, entity `mr_spongebob`, online.
- Evaluation protocol (GeoTDM `experiments/md17_train.py:268-360`): for each of 1000 test windows, conditioning frames 0..9; start rollout from frame 9 (position + stored velocity), roll out 20 one-step predictions to frames 10..29 (K=1, deterministic); atom-wise L2 distance averaged over 20 frames = ADE, at final frame = FDE; averaged over 1000 windows. Reported ± is std over test windows (for sweep seeds, report mean±std over 3 seeds).
- Logs: `logs/trajcast_md17/<exp>/` contains `config.yaml`, `config_input.yaml`, `train.log`, `logs/log_*.txt`, `tb_log/`, `checkpoints/`, `model_params.pt`, `wandb/`, `eval.log`, `eval.json`, `status.txt`.

### GPU benchmark (H200, steady-state epoch times)

| batch | epoch time | max GPU mem | GPU util (mean / median) | steps/epoch |
|---|---|---|---|---|
| 128 | 5.7 s | 14.6 GB | 57 % / 81 % | 40 |
| 256 | 4.5 s | 21.1 GB | – | 20 |
| 512 | 4.0 s | 27.5 GB | – | 10 |
| 1024 | 3.8 s | 43.3 GB | 69 % / 98 % | 5 |

- Larger batches improve per-sample throughput only ~1.5× (e3nn compute dominates); validation with batch 1024 costs ~0.5 s/epoch.
- Linear LR scaling keeps all batch sizes stable (pilots P/Q). At 20 epochs bs128 lr1e-3 was best; higher LR (3e-3) and 40 epochs reached ADE ≈ 0.063, matching the GeoTDM paper reference. Constant-LR 40-epoch pilots show larger batch needs more epochs to catch up per wall clock, while using more GPU memory and higher utilization.
- First epoch of each run has ~4 s extra startup; epoch times above are after warmup.

### Notes on pilot runs

- P1–P4 used lr scaled sqrt (1e-3, 1.4e-3, 2e-3, 2.8e-3) and val batch 1024; all stable, no NaN.
- Q1–Q4 used lr scaled linearly with batch (3e-3, 4e-3, 8e-3, 1.6e-2); all stable, no NaN. Q1 best wall-clock/quality tradeoff in pilot.
- Evaluation of all pilot models: 0 NaN windows, 0 exploded trajectories (max |coordinate| ≤ 5.4 Å).
- `smoke1` (2 epochs, bs128 lr1e-3) verified end-to-end train→wandb→eval pipeline: ADE 0.408, FDE 0.723; wandb run `0qq20ipc`.
- Final sweep uses 100 epochs per setting × seeds 100,101,102 to report a rough performance range; all runs share constant-LR settings to isolate batch/LR effects.

</details>
