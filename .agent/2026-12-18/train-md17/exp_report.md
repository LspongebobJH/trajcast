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
| R1_s100 | 128 | 1e-3 | 100 | 1 | 2026-12-18 22:48 | 2026-12-18 22:58 | done |
| R2_s100 | 128 | 3e-3 | 100 | 1 | 2026-12-18 22:48 | 2026-12-18 22:58 | done |
| R3_s100 | 512 | 8e-3 | 100 | 1 | 2026-12-18 22:48 | 2026-12-18 22:55 | done |
| R4_s100 | 1024 | 1.6e-2 | 100 | 1 | 2026-12-18 22:48 | 2026-12-18 22:55 | done |
| R1_s101 | 128 | 1e-3 | 100 | 1 | 2026-12-18 22:55 | 2026-12-18 23:05 | done |
| R2_s101 | 128 | 3e-3 | 100 | 1 | 2026-12-18 22:55 | 2026-12-18 23:06 | done |
| R3_s101 | 512 | 8e-3 | 100 | 1 | 2026-12-18 22:58 | 2026-12-18 23:06 | done |
| R4_s101 | 1024 | 1.6e-2 | 100 | 1 | 2026-12-18 22:58 | 2026-12-18 23:05 | done |
| R1_s102 | 128 | 1e-3 | 100 | 1 | 2026-12-18 23:05 | 2026-12-18 23:16 | done |
| R2_s102 | 128 | 3e-3 | 100 | 1 | 2026-12-18 23:05 | 2026-12-18 23:16 | done |
| R3_s102 | 512 | 8e-3 | 100 | 1 | 2026-12-18 23:06 | 2026-12-18 23:13 | done |
| R4_s102 | 1024 | 1.6e-2 | 100 | 1 | 2026-12-18 23:06 | 2026-12-18 23:13 | done |

## Results

### Sweep summary (100 epochs, mean ± std over 3 seeds)

| ID | batch | lr | epoch time | ADE ↓ (mean ± std) | FDE ↓ (mean ± std) | mean val loss | NaN / exploded |
|---|---|---|---|---|---|---|---|
| GeoTDM paper (reference) | – | – | – | 0.074 | 0.099 | – | – |
| R1_bs128_lr1e-3 | 128 | 1e-3 | 5.7 s | 0.0699 ± 0.0015 | 0.1049 ± 0.0021 | 0.0309 | 0 / 0 |
| **R2_bs128_lr3e-3** | 128 | 3e-3 | 5.7 s | **0.0599 ± 0.0017** | **0.0904 ± 0.0021** | 0.0244 | 0 / 0 |
| R3_bs512_lr8e-3 | 512 | 8e-3 | 4.1 s | 0.0704 ± 0.0040 | 0.1046 ± 0.0059 | 0.0364 | 0 / 0 |
| R4_bs1024_lr1.6e-2 | 1024 | 1.6e-2 | 3.8 s | 0.0803 ± 0.0053 | 0.1190 ± 0.0080 | 0.0462 | 0 / 0 |

All sweep runs: 0 NaN windows and 0 exploded trajectories over the 1000 test windows.

### Per-seed sweep results

| ID | seed | ADE ↓ | FDE ↓ | last val loss | train end (HKT) | wandb run |
|---|---|---|---|---|---|---|
| R1_s100 | 100 | 0.0682 ± 0.0107 | 0.1025 ± 0.0252 | 0.0292 | 22:58 | `v9cwe01a` |
| R1_s101 | 101 | 0.0711 ± 0.0113 | 0.1062 ± 0.0245 | 0.0316 | 23:05 | `9bcqa2e8` |
| R1_s102 | 102 | 0.0703 ± 0.0104 | 0.1061 ± 0.0232 | 0.0320 | 23:16 | `6w09mciy` |
| R2_s100 | 100 | 0.0580 ± 0.0091 | 0.0880 ± 0.0207 | 0.0238 | 22:58 | `e9c0yl6h` |
| R2_s101 | 101 | 0.0614 ± 0.0089 | 0.0920 ± 0.0200 | 0.0239 | 23:06 | `ipwansbp` |
| R2_s102 | 102 | 0.0602 ± 0.0089 | 0.0912 ± 0.0208 | 0.0255 | 23:16 | `iuyd1lhm` |
| R3_s100 | 100 | 0.0725 ± 0.0107 | 0.1076 ± 0.0255 | 0.0352 | 22:55 | `l9ad0z4o` |
| R3_s101 | 101 | 0.0659 ± 0.0100 | 0.0978 ± 0.0223 | 0.0345 | 23:06 | `8ax16zcp` |
| R3_s102 | 102 | 0.0729 ± 0.0105 | 0.1083 ± 0.0236 | 0.0394 | 23:13 | `xyo6w0r0` |
| R4_s100 | 100 | 0.0794 ± 0.0105 | 0.1173 ± 0.0250 | 0.0434 | 22:55 | `fkxr5iu5` |
| R4_s101 | 101 | 0.0755 ± 0.0107 | 0.1121 ± 0.0250 | 0.0444 | 23:05 | `d6a3cxr5` |
| R4_s102 | 102 | 0.0859 ± 0.0116 | 0.1277 ± 0.0271 | 0.0507 | 23:13 | `v7rzphk4` |

(Per-seed ± is std over the 1000 test windows; summary ± is std across 3 seeds.)

### Pilot results (single seed 100)

| ID | batch | lr | epoch time | ADE ↓ | FDE ↓ | last val loss | note |
|---|---|---|---|---|---|---|---|
| P1 | 128 | 1e-3 | 5.7 s | 0.3520 ± 0.0552 | 0.6588 ± 0.1290 | 0.110 | 20 ep |
| P2 | 256 | 1.4e-3 | 4.5 s | 0.3981 ± 0.0495 | 0.7122 ± 0.1014 | 0.170 | 20 ep |
| P3 | 512 | 2e-3 | 4.0 s | 0.4542 ± 0.0482 | 0.8204 ± 0.0984 | 0.288 | 20 ep |
| P4 | 1024 | 2.8e-3 | 3.8 s | 0.4785 ± 0.0355 | 0.8542 ± 0.0649 | 0.537 | 20 ep |
| Q1 | 128 | 3e-3 | 5.7 s | 0.0629 ± 0.0094 | 0.0962 ± 0.0219 | 0.0254 | 40 ep |
| Q2 | 256 | 4e-3 | 4.5 s | 0.0663 ± 0.0106 | 0.1006 ± 0.0241 | 0.0276 | 40 ep |
| Q3 | 512 | 8e-3 | 4.0 s | 0.0725 ± 0.0107 | 0.1075 ± 0.0255 | 0.0332 | 40 ep |
| Q4 | 1024 | 1.6e-2 | 3.8 s | 0.0850 ± 0.0116 | 0.1268 ± 0.0274 | 0.0412 | 40 ep |

`smoke1` (2 epochs, bs128 lr1e-3) and `smoke2` (1 epoch, bs128 lr3e-3, full
`run_exp.sh` train→eval DONE) verified the end-to-end pipeline; ADE 0.408 / FDE 0.723
and ADE 0.674 / FDE 1.271 respectively (expected for undertrained models).

<details>
<summary>Details</summary>

### Common setting

- Code: TrajCast repo branch `jiahang`, commits `1986d50` (wandb logging, torch 2.8 load fix, pipeline scripts) and `76945c4` (docs); environment synced from `pyproject.toml` with `uv sync` (`UV_CACHE_DIR=/mnt/shared-storage-gpfs2/lijiahang1/.uv-cache`), Python 3.13.9, torch 2.8.0+cu128, torch-geometric 2.8.1, torch-scatter 2.1.2+pt28cu128, torch-cluster 1.6.3+pt28cu128, torch-nl 0.3, e3nn 0.6.0, ase 3.30.0, wandb 0.31.3.
- Model: `EfficientTrajCastModel` with cutoff 5.0 Å, 8 edge RBF, 6 edge poly cutoff, 8 velocity RBF, `vel_max` 0.2, `max_rotation_order` 2, 64 hidden channels, 5 MP layers, 3×64 MLP SiLU, `conserve_ang_mom: true`, `o3_backend: e3nn`, precision 32 (3,087,528 parameters).
- Data: MD17 uracil (`data/md17/md17_uracil.npz`), hydrogens included, downsampled every 10 raw 0.5 fs frames (Δt = 5 fs), GeoTDM 60/20/20 time split. Windows match GeoTDM saved splits (`max_abs_diff_centered = 2.4e-7`): train 5000 windows (unique frames 0..5028 → 5028 transitions), val 256 windows (frames 0..2579 → 2579 transitions), test 1000 windows (30 frames each). Velocities: central difference of raw 0.5 fs frames at downsampled frame times (forward at chunk start); kinetic temperature ≈ 500 K. Frame 9 velocity uses only raw frames before downsampled frame 10.
- Training: Adam (amsgrad True), MSE on displacements and update velocities, max_grad_norm 0.5, constant LR (`scheduler: none`), seeds 100/101/102, validation every epoch on full val set (batch 1024), `best_model_epoch-*.pt` by val loss; all training runs log to wandb project `trajcast_md17`, entity `mr_spongebob`, online. Run URLs: `https://forge.coreweave.com/wandb/mr_spongebob/trajcast_md17/runs/<id>`.
- Evaluation protocol (GeoTDM `experiments/md17_train.py:268-360`): for each of 1000 test windows, conditioning frames 0..9; start rollout from frame 9 (position + stored velocity), roll out 20 one-step predictions to frames 10..29 (K=1, deterministic); atom-wise L2 distance averaged over 20 frames = ADE, at final frame = FDE; averaged over 1000 windows.
- Logs: `logs/trajcast_md17/<exp>/` contains `config.yaml`, `config_input.yaml`, `train.log`, `logs/log_*.txt`, `tb_log/`, `checkpoints/`, `model_params.pt`, `wandb/`, `eval.log`, `eval.json`, `status.txt`. Data prep/verification logs in `logs/trajcast_md17/prep/`, smoke in `smoke1/`, `smoke2/`, pilots in `pilot/`, `pilot2/`, benchmarks in `bench/`, `bench2/`, `bench3/`, summary in `sweep_summary.json`.

### Findings / rough performance range

- 100-epoch sweep ADE range 0.0599–0.0803, FDE range 0.0904–0.1190 across settings; per-run test-window std ~0.009–0.012 (ADE) and ~0.020–0.027 (FDE); seed-to-seed std ~0.0015–0.0053.
- Best setting: R2 (batch 128, lr 3e-3): ADE 0.0599 / FDE 0.0904, slightly better than the GeoTDM paper reference (0.074 / 0.099), using 5.7 s/epoch and 14.6 GB. R1 (lr 1e-3) and R3 (batch 512, lr 8e-3) are close (~0.070 ADE); R4 (batch 1024, lr 1.6e-2) is worst (~0.080 ADE) despite fastest epochs (3.8 s) and highest memory (43.3 GB).
- LR calibration mattered more than batch size: raising lr from 1e-3 to 3e-3 at bs128 improved ADE by ~14% and cut val loss ~21%. Linear LR scaling with batch kept larger batches stable, but their shorter epoch time does not offset fewer updates at fixed 100-epoch budget; per-sample throughput gain from batching is only ~1.5× (e3nn compute dominates).
- No run produced NaN or exploded test rollouts; max |coordinate| ~3.0–3.1 Å across sweep, similar to data range.
- Pilot wave 1 (sqrt LR scaling, 20 epochs) was clearly undertrained (ADE 0.35–0.48); 40-epoch pilot Q1 already reached ADE 0.063, showing rapid convergence after ~40 epochs; 100 epochs gave stable multi-seed results.

### GPU benchmark (H200, steady-state epoch times)

| batch | epoch time | max GPU mem | GPU util (mean / median) | steps/epoch |
|---|---|---|---|---|
| 128 | 5.7 s | 14.6 GB | 57 % / 81 % | 40 |
| 256 | 4.5 s | 21.1 GB | – | 20 |
| 512 | 4.0 s | 27.5 GB | – | 10 |
| 1024 | 3.8 s | 43.3 GB | 69 % / 98 % | 5 |

- Validation with batch 1024 costs ~0.5 s/epoch (model forward only).
- First epoch of each run has ~4 s extra startup; epoch times above are after warmup.

</details>
